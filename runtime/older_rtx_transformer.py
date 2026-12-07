"""Speculative native INT8 FFN and whole-tile CUDA graph candidates.
Only used in isolated SM8.x process; no patches survive a transformer phase.
"""
import contextlib
import torch
from .execution import GraphReplay
from . import portable_pilot as pilot

class INT8FFN:
    def __init__(self):self.packed={};self.calls=0;self.modules=0
    @contextlib.contextmanager
    def phase(self,core,device):
        if not hasattr(torch,'_int_mm'):raise RuntimeError('torch._int_mm unavailable')
        saved=[]
        try:
            for block in core.visual_transformer_blocks:
                for m in block.feed_forward.modules():
                    # Only ordinary dense Linear (no custom cast or quantized kernels).
                    if type(m) is not torch.nn.Linear:continue
                    w=m.weight
                    if w.device!=device or w.dtype not in (torch.float16,torch.bfloat16) or min(w.shape)<512 or any(n%32 for n in w.shape):continue
                    if id(m) not in self.packed:
                        wf=w.detach().float();scale=wf.abs().amax(dim=1).clamp_min(1e-8)/127
                        q=(wf/scale[:,None]).round().clamp(-127,127).to(torch.int8).t().contiguous()
                        self.packed[id(m)]=(q,scale)
                        del wf
                    q,scale=self.packed[id(m)]
                    if 'forward' in m.__dict__:raise RuntimeError('Unexpected already-patched FFN linear')
                    def forward(x,*,m=m,q=q,scale=scale):
                        shape=x.shape; a=x.reshape(-1,shape[-1]).float()
                        if a.shape[0]<32 or a.shape[0]%8:raise RuntimeError('INT8 FFN token count unsupported')
                        s=a.abs().amax(dim=1).clamp_min(1e-8)/127
                        z=(a/s[:,None]).round().clamp(-127,127).to(torch.int8).contiguous()
                        y=torch._int_mm(z,q).float()*(s[:,None]*scale[None,:])
                        if m.bias is not None:y=y+m.bias.float()
                        self.calls+=1
                        return y.to(x.dtype).reshape(*shape[:-1],q.shape[1])
                    m.forward=forward;saved.append(m)
            self.modules=len(saved)
            if not saved:raise RuntimeError('No ordinary FFN Linear eligible for native INT8')
            yield
        finally:
            for m in reversed(saved):del m.forward
    def close(self):self.packed.clear()

def resident_pointers(core,device):
    """Track wrapper-subclass storage as well as ordinary registered tensors.
    Unknown opaque quantized storage fails closed rather than capturing stale pointers.
    """
    result=[]
    def walk(t,depth=0):
        if depth>5 or not isinstance(t,torch.Tensor) or t.device!=device:raise RuntimeError('CUDA graph requires fully resident transformer storage')
        flatten=getattr(t,'__tensor_flatten__',None)
        if callable(flatten):
            names,_=flatten()
            if not names:raise RuntimeError('Opaque quantized graph storage')
            for name in names:walk(getattr(t,name),depth+1)
        else:
            ptr=t.data_ptr()
            if not ptr and t.numel():raise RuntimeError('Opaque quantized graph pointer')
            result.append((ptr,t.device,t.dtype,tuple(t.shape),tuple(t.stride())))
    for p in (*core.parameters(),*core.buffers()):walk(p)
    if not result:raise RuntimeError('No verifiable transformer storage')
    return tuple(result)

class Adapter:
    def __init__(self,base,device,int8=False,graph=False):
        self.base=base;self.device=device;self.quant=INT8FFN() if int8 else None
        self.graph=GraphReplay(device) if graph else None;self.graph_ptrs=None;self.tiles=0
    @contextlib.contextmanager
    def phase(self,core,device):
        with contextlib.ExitStack() as stack:
            if self.base is not None:stack.enter_context(self.base.phase(core,device))
            if self.quant is not None:stack.enter_context(self.quant.phase(core,device))
            if self.graph is not None:
                ptrs=resident_pointers(core,device)
                if self.graph_ptrs is not None and ptrs!=self.graph_ptrs:raise RuntimeError('Transformer residency changed; graph invalid')
                self.graph_ptrs=ptrs
            yield
    def __call__(self,core,z,t):
        def fn(x,ti):return self.base(core,x,ti) if self.base is not None else core(x,ti)
        y=self.graph(fn,z,t) if self.graph is not None else fn(z,t)
        self.tiles+=1
        return y
    def stats(self):
        return {'tiles':self.tiles,'eager_blocks':getattr(self.base,'blocks',0),'eager_attentions':getattr(self.base,'attentions',0),'attention_calls':getattr(getattr(self.base,'attention',None),'calls',0),'int8_linear_calls':self.quant.calls if self.quant else 0,'int8_modules':self.quant.modules if self.quant else 0,'graph_replays':self.graph.replays if self.graph else 0}
    def close(self):
        if self.graph is not None:self.graph.close()
        if self.quant is not None:self.quant.close()
