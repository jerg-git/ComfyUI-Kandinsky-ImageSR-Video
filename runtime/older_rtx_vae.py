"""Independent, static FP16 TensorRT VAE engines for the isolated SM8.x worker."""
import copy, gc, json, os, time, tempfile
from pathlib import Path
import torch
from .execution import CoreMethod
from .engine import PhaseVAE
from . import video as v

class HalfBoundary(torch.nn.Module):
    """Keep internal reference dtype; immutable FP16 TensorRT I/O contract."""
    def __init__(self,inner,dtype):
        super().__init__();self.inner=inner;self.dtype=dtype
    def forward(self,x):return self.inner(x.to(self.dtype)).half()

class Samples:
    """Record real first tiles from the unmodified wrapper (not synthetic latents)."""
    def __init__(self,vae,indices=(0,1)):
        self.vae=vae;self.samples={'encode':[],'decode':[]};self.indices=set(indices);self.counts={'encode':0,'decode':0}
    def record(self,phase,x):
        i=self.counts[phase];self.counts[phase]+=1
        if i in self.indices:self.samples[phase].append(x.detach().cpu().contiguous().clone())
    def __getattr__(self,k):return getattr(self.vae,k)
    def encode(self,x):
        self.record('encode',x)
        return self.vae.encode(x)
    def decode(self,z):
        self.record('decode',z)
        return self.vae.decode(z)

class VAEProxy:
    def __init__(self,vae,device,engines=None,output_device=None):
        self.vae=vae;self.device=device;self.engines=dict(engines or {});self.output_device=output_device or vae.output_device
        self.calls={'encode':0,'decode':0}
        self.outdtype=vae.vae_output_dtype() if hasattr(vae,'vae_output_dtype') else torch.float32
    def __getattr__(self,k):return getattr(self.vae,k)
    def encode(self,px):
        e=self.engines.get('encode')
        if e is None:return self.vae.encode(px).to(self.output_device)
        x=self.vae.process_input(self.vae.vae_encode_crop_pixels(px).movedim(-1,1)).to(self.device,self.vae.vae_dtype)
        y=e(x);self.calls['encode']+=1
        return y.to(self.output_device,self.outdtype)
    def decode(self,z):
        e=self.engines.get('decode')
        if e is None:return self.vae.decode(z).to(self.output_device)
        y=e(z.to(self.device,self.vae.vae_dtype));self.calls['decode']+=1
        p=y.to(device=self.output_device,dtype=self.outdtype,copy=True)
        self.vae.process_output(p)
        return p.movedim(1,-1)
    def close_acceleration(self):
        # Engines own private immutable weights and remain resident across groups.
        pass

def shape_for(phase,tile):
    h,w=map(int,tile)
    pix=(1,3,h,w);z=(1,16,h//8,w//8)
    return (pix,z) if phase=='encode' else (z,pix)


def verify_export_tensors(wrapper, example):
    """Exporter-visible parameters/buffers and input must track versions.
    Check the actual final wrapper, including the no-op FP16 cast case."""
    tensors=list(wrapper.named_parameters())+list(wrapper.named_buffers())+[('input',example)]
    invalid=[name for name,t in tensors if t.is_inference()]
    if invalid:raise RuntimeError('Inference tensors in export wrapper: '+', '.join(invalid[:8]))
    for name,t in tensors:
        _=t._version
    return dict(tensors_checked=len(tensors),inference_tensors=0)


@torch.inference_mode(False)
@torch.no_grad()
def build(trt,logger,vae,device,phase,tile,sample,engine_path,ident,variant='full',extra_samples=(),diagnostics=None):
    """Build only the selected phase; caller is already isolated and owns deadline."""
    import comfy.model_management as mm
    # Reject unfamiliar wrappers before bypassing their processing semantics.
    gate=PhaseVAE(vae,device,mm,v.sync)
    diagnostics=diagnostics if diagnostics is not None else {}
    diagnostics.update(variant=variant,phase=phase,reference_dtype=str(vae.vae_dtype),eager_samples=[],build_stage='prepare')
    if not isinstance(sample,torch.Tensor):raise RuntimeError('Real tile sample required')
    x=vae.process_input(vae.vae_encode_crop_pixels(sample).movedim(-1,1)) if phase=='encode' else sample
    inp,out=shape_for(phase,tile)
    if tuple(x.shape)!=inp:raise RuntimeError('Unexpected VAE tile shape')
    # Reuse the already-proven strict standalone FLUX loader. This avoids
    # exporting partially materialized dynamic Comfy VAE patcher weights.
    from .standalone import build_core
    mm.unload_all_models();torch.cuda.empty_cache();v.sync(device)
    if torch.cuda.mem_get_info(device)[0]<5*1024**3:raise RuntimeError('Insufficient 5 GiB free for independent VAE build')
    core,_=build_core(ident['vae']['path'],vae.vae_dtype,device)
    with gate.context():
        local_pca=variant in ('pca-local','pca-local-light','pca-fp8-local','pca-light-fp8-local')
        local_fp8=variant in ('fp8-local','pca-fp8-local','pca-light-fp8-local')
        if local_pca or local_fp8:
            if phase!='decode':raise ValueError('Local compression is decoder-only')
            from .sm8_decoder import fit_pca
            if local_pca:
                # Fit on first/last reference-route restored tiles. Gradient and
                # remaining real tiles are independent of this fit.
                diagnostics['build_stage']='pca-fit'
                diagnostics['local_pca']=fit_pca(core,(sample,*extra_samples),device,light='light' in variant)
            if local_fp8 and torch.cuda.get_device_capability(device)!=(8,9):raise RuntimeError('Native FP8 candidate requires Ada SM8.9')
        diagnostics['build_stage']='construct-export-wrapper'
        if variant=='pca':
            from . import universal_decoder as ud
            from .deep_vae import materialize
            data=ud.load(ident)
            for name,mod in materialize(core,'decode',data['assignments'],data['bases']).items():
                prefix,leaf=name.rsplit('.',1);setattr(core.get_submodule(prefix),leaf,mod)
            # Reuse the accepted selective precision policy, not blind half casting.
            from .decoder_rtx import export_variant
            from .parallel_benchmark import phase_policy,OPTIMIZED
            wrapper,_=export_variant(core,'original',phase_policy(OPTIMIZED)['decode'],{})
            del core
        elif variant=='reference-dtype':
            wrapper=HalfBoundary(CoreMethod(core,phase).eval(),vae.vae_dtype);del core
        elif variant in ('safe-attention','safe-fp32-attention','safe-block-norm','pca-local','pca-local-light','fp8-local','pca-fp8-local','pca-light-fp8-local'):
            from .decoder_rtx import NarrowAttention, FloatIsland, replace
            from .standalone import PlainAttention
            part=getattr(core,'encoder' if phase=='encode' else 'decoder')
            saved={name:copy.deepcopy(m) for name,m in part.named_modules() if name and isinstance(m,PlainAttention)}
            norms={name:copy.deepcopy(m) for name,m in part.named_modules() if name and isinstance(m,torch.nn.GroupNorm) and not any(name.startswith(a+'.') for a in saved)} if variant=='safe-block-norm' else {}
            if not saved:raise RuntimeError('No recognized attention for selective precision')
            wrapper=CoreMethod(core,phase).half().eval()
            for name,m in saved.items():
                replace(part,name,FloatIsland(m) if variant=='safe-block-norm' else NarrowAttention(part.get_submodule(name),torch.bfloat16 if variant in ('safe-attention','pca-local','pca-local-light','fp8-local','pca-fp8-local','pca-light-fp8-local') else torch.float32,'math'))
            for name,m in norms.items():replace(part,name,FloatIsland(m))
            diagnostics['protected_modules']=list(saved)+list(norms)
            del core,saved,norms,part
        elif variant=='full':wrapper=CoreMethod(core,phase).half().eval();del core
        else:raise ValueError('Unknown VAE engine variant '+variant)
        example=x.to(device=device,dtype=torch.float16).contiguous()
        if example.is_inference():example=example.clone()
        diagnostics['build_stage']='export-tensor-preflight'
        diagnostics['export_tensor_preflight']=verify_export_tensors(wrapper,example)
        diagnostics['build_stage']='eager-validation' 
        with tempfile.TemporaryDirectory(prefix='ampere-export-',dir=engine_path.parent) as td:
            onnx_path=Path(td)/'phase.onnx'
            with torch.no_grad():
                from .decoder_rtx import tensor_status
                for i,raw in enumerate((sample,*extra_samples)):
                    xx=example if i==0 else (vae.process_input(vae.vae_encode_crop_pixels(raw).movedim(-1,1)) if phase=='encode' else raw).to(device=device,dtype=torch.float16).contiguous()
                    test=wrapper(xx);status=tensor_status(test);diagnostics['eager_samples'].append(status)
                    if tuple(test.shape)!=out or status['finite']!=status['elements']:
                        if status['finite']!=status['elements']:
                            hooks=[];bad=[]
                            def observe(name):
                                def hook(module,inputs,y):
                                    if isinstance(y,torch.Tensor) and len(bad)<8 and not bool(torch.isfinite(y).all()):bad.append(dict(module=name,**tensor_status(y)))
                                return hook
                            try:
                                for name,m in wrapper.named_modules():
                                    if name and not list(m.children()):hooks.append(m.register_forward_hook(observe(name)))
                                wrapper(xx)
                            except Exception as e:diagnostics['trace_error']=str(e)[:500]
                            finally:
                                for hook in hooks:hook.remove()
                            diagnostics['first_nonfinite_modules']=bad
                        raise RuntimeError('VAE export reference invalid: '+str(status))
                    del test,xx
                if local_fp8:
                    from .fp8_vae import calibration,qdq_convs
                    diagnostics['build_stage']='fp8-calibration'
                    cal=calibration(wrapper,[r.to(device=device,dtype=torch.float16) for r in (sample,*extra_samples)])
                    diagnostics['fp8_calibration_samples']=1+len(extra_samples)
                diagnostics['build_stage']='onnx-export'
                torch.onnx.export(wrapper,(example,),str(onnx_path),input_names=['input'],output_names=['output'],opset_version=19 if local_fp8 else 18,dynamo=False,do_constant_folding=False)
                if local_fp8:
                    diagnostics['build_stage']='fp8-qdq'
                    diagnostics['fp8_qdq']=qdq_convs(onnx_path,cal,margin=1.25,policy='spatial',representation='packed-channel')
            del wrapper,example
            gc.collect();torch.cuda.empty_cache()
            # Release normal model weights while TensorRT chooses tactics. Engines
            # can consume substantial workspace; restore through Comfy on demand.
            mm.unload_all_models();torch.cuda.empty_cache();v.sync(device)
            from .rtx_worker import make_engine
            # rtx_worker imports sibling via absolute path in its script context.
            diagnostics['build_stage']='tensorrt-build'
            blob=make_engine(trt,logger,onnx_path,2*1024**3)
            tmp=engine_path.with_suffix('.tmp');tmp.write_bytes(blob);os.replace(tmp,engine_path)
    diagnostics['build_stage']='complete'
    diagnostics['engine_bytes']=engine_path.stat().st_size
    return engine_path


def load_engine(trt,runtime,path,device,phase,tile,vae):
    from .native_video import Engine
    inp,out=shape_for(phase,tile)
    return Engine(trt,runtime,path,device,inp,out,vae.vae_dtype,current_stream=True)
