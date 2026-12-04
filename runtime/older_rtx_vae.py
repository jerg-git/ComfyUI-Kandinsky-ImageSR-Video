"""Independent, static FP16 TensorRT VAE engines for the isolated SM8.x worker."""
import copy, gc, json, os, time, tempfile
from pathlib import Path
import torch
from .execution import CoreMethod
from .engine import PhaseVAE
from . import video as v

class Samples:
    """Record real first tiles from the unmodified wrapper (not synthetic latents)."""
    def __init__(self,vae):self.vae=vae;self.samples={'encode':[],'decode':[]}
    def __getattr__(self,k):return getattr(self.vae,k)
    def encode(self,x):
        if len(self.samples['encode'])<2:self.samples['encode'].append(x.detach().cpu().contiguous())
        return self.vae.encode(x)
    def decode(self,z):
        if len(self.samples['decode'])<2:self.samples['decode'].append(z.detach().cpu().contiguous())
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


def build(trt,logger,vae,device,phase,tile,sample,engine_path,ident,variant='full'):
    """Build only the selected phase; caller is already isolated and owns deadline."""
    import comfy.model_management as mm
    # Reject unfamiliar wrappers before bypassing their processing semantics.
    gate=PhaseVAE(vae,device,mm,v.sync)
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
        else:wrapper=CoreMethod(core,phase).half().eval();del core
        example=x.to(device=device,dtype=torch.float16).contiguous()
        with tempfile.TemporaryDirectory(prefix='ampere-export-',dir=engine_path.parent) as td:
            onnx_path=Path(td)/'phase.onnx'
            with torch.no_grad():
                test=wrapper(example)
                if tuple(test.shape)!=out or not bool(torch.isfinite(test).all()):raise RuntimeError('FP16 export reference invalid')
                del test
                torch.onnx.export(wrapper,(example,),str(onnx_path),input_names=['input'],output_names=['output'],opset_version=18,dynamo=False,do_constant_folding=False)
            del wrapper,example
            gc.collect();torch.cuda.empty_cache()
            # Release normal model weights while TensorRT chooses tactics. Engines
            # can consume substantial workspace; restore through Comfy on demand.
            mm.unload_all_models();torch.cuda.empty_cache();v.sync(device)
            from .rtx_worker import make_engine
            # rtx_worker imports sibling via absolute path in its script context.
            blob=make_engine(trt,logger,onnx_path,2*1024**3)
            tmp=engine_path.with_suffix('.tmp');tmp.write_bytes(blob);os.replace(tmp,engine_path)
    return engine_path


def load_engine(trt,runtime,path,device,phase,tile,vae):
    from .native_video import Engine
    inp,out=shape_for(phase,tile)
    return Engine(trt,runtime,path,device,inp,out,vae.vae_dtype,current_stream=True)
