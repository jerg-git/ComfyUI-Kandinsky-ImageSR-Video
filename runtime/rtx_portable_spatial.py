"""Ampere/Ada-only experimental grouped GPU staging, separate from hashed native code.
Derived from alpha6 spatial.grouped; do not change tile geometry or neural operations.
"""
import contextlib, inspect, time
from collections import defaultdict
import torch
import torch.nn.functional as F
from .spatial import grouped_tile_plan, explicit_tile_plan

@torch.inference_mode()
def grouped_device(upstream, model, vae, image, factor, creativity, overlap, sync, interrupt, log, group_size=1, rectangular=False, capture=None, conditioning_factor=None, transformer_fn=None, vae_batch=1, vae_decode_batch=None, private_transformer=None, record_group_wall=False, tile_hw=None, placement=None, blend_window=None, progress=None, work=None, profile_gpu=False, async_download=False):
    """Device-resident variant of alpha6 spatial.grouped; bounded output storage."""
    import comfy.model_management as mm
    import comfy.utils
    mod=inspect.getmodule(type(upstream))
    K=getattr(mod,'K',None)
    if K is None or not all(hasattr(K,n) for n in ('plan_tiles','window','resolve_t','t_index','VAE_SCALE')): raise RuntimeError('Installed ImageSR helper API not recognized')
    if int(getattr(vae,'latent_channels',16))!=16: raise ValueError('FLUX.1 VAE required')
    patcher=model.patcher
    device=torch.device(patcher.load_device)
    work=torch.device(work or device)
    if work != device:raise RuntimeError("Staging must use model device")
    dynamic=getattr(patcher,'is_dynamic',None)
    streamed=bool(dynamic()) if callable(dynamic) else False
    tile=int(model.tile)
    t=K.resolve_t(factor if conditioning_factor is None else conditioning_factor,creativity,model.baked)
    ti=torch.tensor([K.t_index(t,model.baked)],dtype=torch.long,device=device)
    h,w=map(int,image.shape[1:3])
    th,tw,lh,lw,ph,pw,tops,lefts=(grouped_tile_plan(K,h,w,factor,tile,overlap,rectangular) if tile_hw is None else explicit_tile_plan(K,h,w,factor,tile_hw,overlap))
    if placement is not None:
        if factor != 1 or tile_hw is None: raise ValueError('Experimental placement requires explicit factor-1 tiles')
        tops,lefts=placement(ph,pw,lh,lw,tops,lefts)
        for axis,length,side in ((tops,ph,lh),(lefts,pw,lw)):
            if not axis or axis[0]!=0 or axis[-1]!=length-side or any(b<=a or b-a>side for a,b in zip(axis,axis[1:])):raise ValueError('Invalid experimental tile coverage')
    # Bound intermediate storage even for unusually large inputs. No decoded pixel tiles retained.
    n=len(tops)*len(lefts)
    if n>64: raise RuntimeError('Grouped diagnostic limited to 64 tiles per frame')
    sync(device)
    start=time.perf_counter()
    stages=defaultdict(float)
    outputs=[]
    loads=0
    events=[]
    profile_gpu=bool(profile_gpu and work.type=='cuda')
    if async_download and work.type!='cuda':raise RuntimeError('Async download requires CUDA staging')
    def measure(name,fn):
        tick=time.perf_counter()
        timed=profile_gpu and name not in ('encode_barrier','transformer_barrier','decode_barrier','model_manager')
        if timed:
            a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record(torch.cuda.current_stream(work))
        value=fn()
        if timed:
            b.record(torch.cuda.current_stream(work));events.append((name,a,b))
        stages[name]+=time.perf_counter()-tick
        return value
    def barrier(name): measure(name,lambda:sync(device))
    bar=comfy.utils.ProgressBar(len(image)*n) if progress is None else None
    if not 1 <= group_size <= 4: raise ValueError('Group size must be 1..4')
    if vae_decode_batch is None:vae_decode_batch=vae_batch
    if vae_batch not in (1,2) or vae_decode_batch not in (1,2):raise ValueError('VAE batch must be 1 or 2')
    # Cache window tensors on the staging device, preserve ordered FP32 additions.
    windows={}
    for r in range(len(tops)):
        for c in range(len(lefts)):
            windows[r,c]=(K.window(th,tw,top=r==0,bottom=r==len(tops)-1,left=c==0,right=c==len(lefts)-1) if blend_window is None else blend_window(th,tw,tops,lefts,r,c))[...,None].to(work)
    # Bound retained GPU latents to one group, never retain full output video on GPU.
    group_wall=[]
    for offset in range(0,len(image),group_size):
        group_start=time.perf_counter() if record_group_wall else None
        entries=[]
        pending=[]
        def flush_encode():
            px=pending[0][-1] if len(pending)==1 else torch.cat([p[-1] for p in pending],0)
            zs=measure('vae_encode',lambda:vae.encode(px))
            if zs.device!=work:raise RuntimeError('VAE encoder did not return on staging device')
            zs=zs.float()*K.VAE_SCALE
            if len(zs)!=len(pending):raise RuntimeError('VAE encode count mismatch')
            for i,p in enumerate(pending):entries.append((*p[:-1],zs[i:i+1]))
            pending.clear()
        group=image[offset:offset+group_size]
        for j,frame in enumerate(group):
            interrupt()
            x=frame[...,:3].detach().to(work,torch.float32).permute(2,0,1)[None]
            if (ph,pw)!=(h,w): x=F.pad(x,(0,pw-w,0,ph-h),mode='replicate')
            for r,top in enumerate(tops):
                for c,left in enumerate(lefts):
                    interrupt()
                    px=measure('bicubic',lambda:F.interpolate(x[:,:,top:top+lh,left:left+lw],size=(th,tw),mode='bicubic',align_corners=False).clamp(0,1).permute(0,2,3,1).contiguous())
                    pending.append((j,r,c,top,left,px))
                    if len(pending)==vae_batch:flush_encode()
        if pending:flush_encode()
        barrier('encode_barrier')
        if hasattr(vae,'close_acceleration'):vae.close_acceleration()
        if private_transformer is None:
            measure('model_manager',lambda:mm.load_models_gpu([patcher],memory_required=mod.STEP_MEMORY,force_full_load=True))
            loads+=1
        else:
            free=int(torch.cuda.mem_get_info(device)[0])+max(0,torch.cuda.memory_reserved(device)-torch.cuda.memory_allocated(device))
            required=int(mod.STEP_MEMORY)
            if tile_hw is not None:required=max(required,round(required*(th*tw)/(tile*tile)))
            if free<required:raise RuntimeError(f'Private transformer scratch-memory gate rejected phase (free={free}, required={required})')
        core=patcher.model if private_transformer is None else private_transformer
        # Optional benchmark-only scope: prepare packed weights after Comfy loads the
        # transformer, and release them before VAE decode/model offload.
        scope=transformer_fn.phase(core,device) if hasattr(transformer_fn,'phase') else contextlib.nullcontext()
        with scope:
            for i,(j,r,c,top,left,z) in enumerate(entries):
                interrupt()
                if i and streamed and private_transformer is None:
                    measure('model_manager',lambda:mm.load_models_gpu([patcher],memory_required=mod.STEP_MEMORY,force_full_load=True))
                    loads+=1
                if capture is not None and len(capture)<2:
                    capture.append((z.detach().cpu().clone(),ti.detach().cpu().clone()))
                vel=measure('transformer',lambda:(transformer_fn(core,z.to(device,torch.float32),ti) if transformer_fn is not None else core(z.to(device,torch.float32),ti)).float().to(work,torch.float32))
                entries[i]=(j,r,c,top,left,z-float(t)*vel)
            barrier('transformer_barrier')
        pending_downloads=[]
        for j in range(len(group)):
            acc=torch.zeros(ph*factor,pw*factor,3,device=work,dtype=torch.float32)
            weights=torch.zeros(ph*factor,pw*factor,1,device=work,dtype=torch.float32)
            frame_entries=entries[j*n:(j+1)*n]
            for offset2 in range(0,n,vae_decode_batch):
                interrupt()
                batch=frame_entries[offset2:offset2+vae_decode_batch]
                z=batch[0][-1] if len(batch)==1 else torch.cat([p[-1] for p in batch],0)
                decoded=measure('vae_decode',lambda:vae.decode(z/K.VAE_SCALE))
                if decoded.device!=work:raise RuntimeError('VAE decoder did not return on staging device')
                decoded=decoded.float().clamp(0,1)
                if len(decoded)!=len(batch):raise RuntimeError('VAE decode count mismatch')
                for out,(_,r,c,top,left,_) in zip(decoded,batch):
                    win=windows[r,c]
                    y0,x0=top*factor,left*factor
                    acc[y0:y0+th,x0:x0+tw]+=out*win
                    weights[y0:y0+th,x0:x0+tw]+=win
                    if bar is not None:bar.update(1)
            normalized=measure('normalize',lambda:(acc/weights.clamp_min(1e-6))[:h*factor,:w*factor])
            if async_download:
                dst=torch.empty(normalized.shape,dtype=torch.float32,device='cpu',pin_memory=True)
                measure('frame_download',lambda:dst.copy_(normalized,non_blocking=True))
                pending_downloads.append((dst,normalized)) # retain source until group barrier
            else:
                outputs.append(measure('frame_download',lambda:normalized.to('cpu',torch.float32)))
                if progress is not None:progress(len(outputs),len(image))
        barrier('decode_barrier')
        if async_download:
            for dst,_ in pending_downloads:
                outputs.append(dst.clone()) # ordinary CPU storage; bounded pinned staging
                if progress is not None:progress(len(outputs),len(image))
            pending_downloads.clear()
        if hasattr(vae,'close_acceleration'):vae.close_acceleration()
        if record_group_wall:group_wall.append({'frames':len(group),'wall_s':time.perf_counter()-group_start})
    dtype_fn=getattr(mm,'intermediate_dtype',None)
    out=torch.stack(outputs).to(dtype=dtype_fn() if callable(dtype_fn) else torch.float32)
    if image.shape[-1]==4:
        a=comfy.utils.common_upscale(image[...,3:4].movedim(-1,1).float(),out.shape[2],out.shape[1],'bilinear','disabled')
        out=torch.cat((out,a.movedim(1,-1).to(out)),dim=-1)
    sync(device)
    wall=time.perf_counter()-start
    gpu_ms=defaultdict(float)
    for name,a,b in events:gpu_ms[name]+=a.elapsed_time(b)
    return out,{'backend':'RTX device staging','tile_hw':[th,tw],'group_size':group_size,'wall_s':wall,'fps':len(image)/wall,'frames':len(image),'tiles_per_frame':n,'positions':[list(tops),list(lefts)],'stage_host_wall_s':dict(stages),**({'stage_cuda_event_ms':dict(gpu_ms),'event_timing_scope':'current-stream elapsed spans including dependent work; not isolated kernel busy time'} if profile_gpu else {}),'async_download':bool(async_download),'explicit_transformer_load_calls':loads,**({'group_wall':group_wall} if record_group_wall else {}),'work_device':str(work),'note':'GPU FP32 spatial arithmetic; VAE wrappers retain normal model management. Stage host times include enqueue/wait, not isolated kernel time.'}

