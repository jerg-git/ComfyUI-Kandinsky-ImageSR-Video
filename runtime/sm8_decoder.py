"""Bounded, inference-only decoder calibration on the exact local VAE/latent route.
No frozen transformer-checkpoint assumptions and no training. Full-frame and
strict smooth-gradient qualification are owned by the isolated worker.
"""
import json, math
from pathlib import Path
import torch


def decoder_assignments():
    rows=json.loads((Path(__file__).parent/'runtime_data/strong_vae_assignments.json').read_text())['decode']
    if not rows or any(r['family']!='pca' for r in rows):raise RuntimeError('Unrecognized PCA architecture')
    return rows


# The replacement convolutions survive calibration and enter the ONNX exporter.
# They must own normal version-tracked tensors even when called under inference_mode.
@torch.inference_mode(False)
@torch.no_grad()
def fit_pca(core,samples,device,rows=None,light=False):
    from .consolidation import ActivationRank
    rows=[dict(r) for r in (decoder_assignments() if rows is None else rows)]
    cov={}; handles=[]; stats={}; modules={}
    if not samples:raise ValueError('Real restored latents required')
    for row in rows:
        name=row['name'];m=core.decoder.get_submodule(name);rank=row['rank']
        if light and isinstance(m,torch.nn.Conv2d):
            max_rank=((m.in_channels*9*m.out_channels-1)//(m.in_channels*9+m.out_channels)//16)*16
            rank=row['rank']=max(rank,min(max_rank,math.ceil(rank*1.5/16)*16))
        if not isinstance(m,torch.nn.Conv2d) or m.kernel_size!=(3,3) or m.stride!=(1,1) or m.groups!=1 or m.dilation!=(1,1) or not 0<rank<m.out_channels:
            raise RuntimeError('Unsupported local PCA convolution: '+name)
        if rank*(m.in_channels*9+m.out_channels)>=m.in_channels*m.out_channels*9:raise RuntimeError('PCA would not reduce convolution work: '+name)
        modules[name]=m
    def hook(name):
        def observe(m,args,y):
            h,w=y.shape[-2:];step=max(1,math.ceil(math.sqrt(h*w/2048)))
            q=y[0,:,::step,::step].float().reshape(m.out_channels,-1)
            if m.bias is not None:q=q-m.bias.float()[:,None]
            c=(q@q.T)/max(1,q.shape[1]);cov[name]=cov[name]+c if name in cov else c
        return observe
    try:
        for n,m in modules.items():handles.append(m.register_forward_hook(hook(n)))
        for x in samples:core.decode(x.to(device=device,dtype=next(core.parameters()).dtype))
    finally:
        for h in handles:h.remove()
    threads=torch.get_num_threads()
    try:
        if threads>4:torch.set_num_threads(4)
        for row in rows:
            name=row['name'];rank=row['rank'];c=cov.pop(name)
            # CPU eigensolve avoids cuSOLVER allocations and CUDA-specific failures.
            val,u=torch.linalg.eigh(c.cpu().double());u=u[:,-rank:].flip(1).float().contiguous().to(device)
            if not bool(torch.isfinite(u).all()):raise RuntimeError('Nonfinite local PCA basis')
            retained=float(val[-rank:].clamp_min(0).sum()/val.clamp_min(0).sum().clamp_min(1e-20))
            stats[name]=dict(rank=rank,output_channels=modules[name].out_channels,retained_variance=retained)
            prefix,_,leaf=name.rpartition('.');setattr(core.decoder.get_submodule(prefix) if prefix else core.decoder,leaf,ActivationRank(modules[name],u))
    finally:
        if threads>4:torch.set_num_threads(threads)
    return dict(sample_count=len(samples),layers=stats,method='local restored-latent output covariance; '+('lighter rank allocation' if light else 'existing rank allocation'))


def fp8_eligible(hw):
    return tuple(hw.get('compute_capability',()))==(8,9)


def fp8_variant(incumbent):
    return {'pca-local':'pca-fp8-local','pca-local-light':'pca-light-fp8-local'}.get(incumbent,'fp8-local')


def inspect_fp8(trt,engine):
    """Engine inspector is best effort. QDQ precision does not prove actual kernel selection."""
    try:
        inspector=engine.engine.create_engine_inspector()
        raw=inspector.get_engine_information(trt.LayerInformationFormat.JSON)
        info=json.loads(raw)
        layers=info.get('Layers',[]) if isinstance(info,dict) else info
        if not isinstance(layers,list):raise ValueError('Unexpected inspector schema')
        matches=[r for r in layers if 'fp8' in json.dumps(r).lower() or 'e4m3' in json.dumps(r).lower()]
        return dict(status='available',layers=len(layers),fp8_mentions=len(matches),examples=[str(r)[:1200] for r in matches[:12]],note='Inspector text mentions, not proof of native execution')
    except Exception as e:return dict(status='unavailable',reason=str(e)[:400])
