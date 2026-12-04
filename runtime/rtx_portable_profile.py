"""Experimental Ampere/Ada job profile. No new dependencies or native cache changes."""
import copy
import gc
import json
import os
import time
from pathlib import Path
import torch
from . import video as v, portable_pilot as pilot
from .rtx_portable_spatial import grouped_device

GIB=1024**3
BUDGET_S=90.0  # cooperative: a single compile/render can exceed this
MIN_GAIN=.05
CACHE_SCHEMA=1
CACHE_FILE='kandinsky_rtx_portable_profile_v1.json'
PROFILE_ID='ampere-ada-v2'


def eligible(hw):
    return hw.get('family')=='NVIDIA' and tuple(hw.get('compute_capability',())) in ((8,0),(8,6),(8,9))


def staging_reason(session, vae, geom, hw):
    if hw.get('vram_bytes',0)<12*GIB:return 'less than 12 GiB VRAM'
    if pilot.dynamic_patcher(session.model.patcher):return 'dynamic model residency'
    if not hasattr(vae,'output_device'):return 'VAE does not expose output_device'
    if getattr(vae,'close_acceleration',None):return 'custom accelerated VAE wrapper'
    free=int(torch.cuda.mem_get_info(session.device)[0])
    free+=max(0,torch.cuda.memory_reserved(session.device)-torch.cuda.memory_allocated(session.device))
    # Advisory, not a guarantee: include one group of latents, windows, FP32 blend
    # buffers, and model/allocator reserve. Actual peak is tested on real frames.
    h,w=geom['neural_hw'] if geom['size_mode']=='Direct target' else geom['output_hw']
    if free<3*GIB+int(h)*int(w)*64:return 'insufficient current VRAM headroom'
    return None


def staged_render(session,upstream,vae,image,geom,progress):
    tick=time.monotonic()
    local=copy.copy(vae)
    if local is vae:raise RuntimeError('VAE wrapper copy returned original')
    local.output_device=session.device
    adapter=session.adapter
    before=(adapter.blocks,adapter.attentions,adapter.attention.calls if adapter.attention else 0) if adapter else None
    direct=geom['size_mode']=='Direct target'
    data=v.resize(image,*geom['neural_hw']) if direct else image
    with v.quiet_loads():
        out,detail=grouped_device(upstream,session.model,local,data,1 if direct else geom['conditioning'],geom['creativity'],geom['overlap'],v.sync,v.interrupt,v.log,conditioning_factor=geom['conditioning'],transformer_fn=adapter,rectangular=session.rectangle,group_size=session.group,progress=progress)
    if adapter:
        expected=len(image)*detail['tiles_per_frame']*len(session.model.patcher.model.visual_transformer_blocks)
        if expected<=0 or adapter.blocks-before[0]!=expected or adapter.attentions-before[1]!=expected or (adapter.attention and adapter.attention.calls-before[2]!=expected):raise RuntimeError('Incomplete RTX portable transformer substitution')
        if adapter.attention:detail['attention_validation']=adapter.attention.validated
    out=v.resize(out,*geom['output_hw']).detach().cpu().float().contiguous()
    if tuple(out.shape)!=(len(image),*geom['output_hw'],3) or not bool(torch.isfinite(out).all()):raise RuntimeError('Invalid RTX staging output')
    wall=time.monotonic()-tick
    return out,dict(detail,portable_preview=dict(session.row,rectangular=session.rectangle,group=session.group,compiled=adapter is not None),parent_chunk_wall_s=wall,delivery_fps=len(out)/max(wall,1e-9))


def difference(ref,out):
    if ref.shape!=out.shape or not bool(torch.isfinite(out).all()):raise RuntimeError('Invalid candidate output')
    # Evaluate each frame, not a pooled score that could hide a bad frame.
    rows=[]
    for a,b in zip(ref,out):
        d=(a.float()-b.float()).abs()
        rows.append(dict(rmse=float(d.square().mean().sqrt()),max_abs=float(d.max()),p99=float(torch.quantile(d.reshape(-1)[::31],.99))))
    return rows


def quality_ok(rows):
    # Conservative numerical screening only; not perceptual/temporal validation.
    return bool(rows) and all(r['rmse']<=.008 and r['p99']<=.025 and r['max_abs']<=.15 for r in rows)


def _cache_path(root):
    if root is None:return None
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    return root/CACHE_FILE

def _signature(hw):
    return dict(family=hw.get('family'),name=hw.get('name'),compute_capability=list(hw.get('compute_capability',())),vram_bytes=int(hw.get('vram_bytes',0)))

def _compatible(entry,hw,geom):
    if not isinstance(entry,dict) or entry.get('schema')!=CACHE_SCHEMA or entry.get('profile')!=PROFILE_ID:return False,'schema/version mismatch'
    sig=entry.get('hardware') or {}
    now=_signature(hw)
    if sig.get('family')!=now['family'] or sig.get('name')!=now['name'] or tuple(sig.get('compute_capability',()))!=tuple(now['compute_capability']):return False,'different GPU/runtime target'
    g=entry.get('geometry') or {}
    if g.get('size_mode')!=geom.get('size_mode'):return False,'size mode changed'
    return True,None

def load_cached(root,hw,geom):
    path=_cache_path(root)
    if path is None or not path.exists():return None
    try:entry=json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):return None
    ok,reason=_compatible(entry,hw,geom)
    if not ok:return None
    return entry

def save_cached(root,hw,geom,session,selected=None,source='qualification'):
    path=_cache_path(root)
    if path is None:return None
    payload=dict(schema=CACHE_SCHEMA,profile=PROFILE_ID,hardware=_signature(hw),geometry=dict(size_mode=geom.get('size_mode')),choice=getattr(session,'choice',None),selected=selected or dict(gpu_staging=bool(getattr(session,'rtx_gpu_staging',False)),attention=session.row.get('attention','original SDPA'),group=getattr(session,'group',1),rectangular=bool(getattr(session,'rectangle',False))),source=source)
    persist(path,payload)
    return path

def apply_cached(session,vae,entry,geom,allow_attention=True):
    selected=(entry or {}).get('selected') or {}
    label=selected.get('attention',session.row.get('attention','original SDPA'))
    if selected.get('gpu_staging'):
        reason=staging_reason(session,vae,geom,(entry or {}).get('hardware') or {})
        session.rtx_gpu_staging=reason is None
        if reason is not None:v.log('RTX profile cache disabled GPU staging for this job: '+reason)
    else:session.rtx_gpu_staging=False
    adapter=getattr(session,'adapter',None)
    if allow_attention and adapter is not None:
        if label in ('SDPA','original SDPA'):
            adapter.attention=None
            session.row['attention']='SDPA' if label=='SDPA' else 'original SDPA'
        elif label not in ('original SDPA',None):
            kernel,origin=pilot.resolve_candidate(label,session.device)
            adapter.attention=pilot.AttentionAdapter(kernel,origin)
            session.row['attention']=label
    return dict(gpu_staging=bool(getattr(session,'rtx_gpu_staging',False)),attention=session.row.get('attention','original SDPA'),group=getattr(session,'group',1),rectangular=bool(getattr(session,'rectangle',False)))


def persist(path,row):
    if path is None:return
    tmp=path.with_suffix('.tmp')
    try:
        with tmp.open('w',encoding='utf-8') as f:
            json.dump(row,f,indent=2);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    except OSError as e:v.log('RTX profile checkpoint write failed: '+str(e))


def profile(session,upstream,vae,image,geom,hw,path,recoverable,auto_attention=True):
    """Compare actual matched frames; lock one route before the first delivered frame."""
    start=time.monotonic(); sample=image[:min(2,len(image))]
    def can_recover(e):
        return recoverable(e) and not any(x in str(e).lower() for x in ('launch timeout','misaligned address','context is destroyed','cublas_status_execution_failed','cudnn_status_execution_failed'))
    adapter=session.adapter
    original_attention=adapter.attention if adapter else None
    original_label=session.row.get('attention','original SDPA')
    best=(False,original_attention,original_label)
    row={'profile':PROFILE_ID,'hardware':hw,'geometry':geom,'status':'running','trials':[], 'sample_frames':len(sample),'min_speed_gain':MIN_GAIN,'cooperative_budget_s':BUDGET_S}
    persist(path,row)
    def configure(config):
        session.rtx_gpu_staging,att,label=config
        if adapter:adapter.attention=att
        session.row['attention']=label
    def trial(config,label):
        configure(config)
        r={'label':label,'phase':'warmup','status':'running'};row['trials'].append(r);persist(path,row)
        v.log('RTX profile: '+label+' (warmup)')
        # Warm actual group shape; time identical sample only after warmup.
        session.render(upstream,vae,sample,geom,None)
        r['phase']='measurement';persist(path,row)
        v.interrupt();t=time.monotonic()
        out,detail=session.render(upstream,vae,sample,geom,None)
        v.sync(session.device)
        r.update(wall_s=time.monotonic()-t,detail=detail,phase='measured');persist(path,row)
        return out,r
    try:
        ref,control=trial(best,'alpha6 control')
        control.update(status='complete');persist(path,row)
        best_time=control['wall_s']
        # Test transfer elimination first; preserve current attention and geometry.
        try:reason=staging_reason(session,vae,geom,hw)
        except Exception as e:
            if not can_recover(e):raise
            reason='VRAM/compatibility preflight failed: '+str(e)[:300]
        candidates=[]
        if reason:row['trials'].append({'label':'GPU staging','status':'skipped','reason':reason});persist(path,row)
        else:candidates.append(('GPU staging',True,original_label,original_attention))
        # Attention candidates reuse the compiled pure math; no dependency install.
        if adapter and auto_attention:
            for label in ('Sage2','Comfy Kitchen INT8','SDPA'):
                if label==original_label:continue
                candidates.append((label,None,label,None))
        for name,staging,label,att in candidates:
            if time.monotonic()-start>=BUDGET_S:
                row['trials'].append({'label':name,'status':'skipped','reason':'cooperative budget reached'});persist(path,row);continue
            v.interrupt()
            if staging is None:
                staging=best[0]
                if label!='SDPA':
                    try:
                        kernel,origin=pilot.resolve_candidate(label,session.device)
                        att=pilot.AttentionAdapter(kernel,origin)
                    except (ImportError,AttributeError,OSError,RuntimeError,ValueError) as e:
                        if not can_recover(e):raise
                        row['trials'].append({'label':name,'status':'unavailable','reason':str(e)[:500]});persist(path,row);continue
            config=(staging,att,label)
            rejected=False
            try:
                out,r=trial(config,name)
                r['difference']=difference(ref,out)
                r['quality_screen_pass']=quality_ok(r['difference'])
                r['status']='complete'
                r['selected']=r['quality_screen_pass'] and r['wall_s']<=best_time/(1+MIN_GAIN)
                if r['selected']:best=config;best_time=r['wall_s']
                del out
                persist(path,row)
            except Exception as e:
                if not can_recover(e):raise
                rejected=True
                row['trials'][-1].update(status='rejected',reason=f'{type(e).__name__}: {e}'[:500]);persist(path,row)
                v.log('RTX profile rejected '+name+': '+str(e)[:300])
            finally:configure(best)
            if rejected:
                # Do not assume a failed accelerator left the shared GPU/model usable.
                gc.collect()
                if session.device.type=='cuda':torch.cuda.empty_cache()
                row['trials'][-1]['phase']='recovery';persist(path,row)
                recovered,_=session.render(upstream,vae,sample[:1],geom,None)
                if not quality_ok(difference(ref[:1],recovered)):raise RuntimeError('RTX profile recovery did not reproduce accepted control')
                del recovered
                row['trials'][-1]['recovery']='passed';persist(path,row)
        row.update(status='complete',selected={'gpu_staging':best[0],'attention':best[2],'group':session.group,'rectangular':session.rectangle},control_wall_s=control['wall_s'],selected_wall_s=best_time,elapsed_s=time.monotonic()-start)
        persist(path,row)
        session.row['rtx_profile']=row['selected']
        v.log(f'RTX profile locked: {best[2]}, GPU staging={best[0]}, {len(sample)/best_time:.3f} FPS matched sample (not sustained)')
        return row
    except BaseException as e:
        row.update(status='failed',reason=f'{type(e).__name__}: {e}'[:500]);persist(path,row)
        configure((False,original_attention,original_label));raise
