"""Experimental phase-selective subtraction; no training or production routing changes."""
import math
import torch
import torch.nn.functional as F

class GridCancel:
    # 16 includes the nested 8/4/2 harmonics. Work in tile-local coordinates
    # before tile blending or final downsampling, not in delivered coordinates.
    P=16
    C=16
    def __init__(self,device,production=False):
        self.strength=.85*1.15 if production else .85
        self.amplitude_floor=.00035*.90 if production else .00035
        p=self.P
        f=torch.arange(p,device=device,dtype=torch.float32)* (2*math.pi/p)
        e=4-2*f.cos()[:,None]-2*f[:p//2+1].cos()[None,:]
        self.inverse=e.clamp_min(1e-6).reciprocal();self.inverse[0,0]=0
        c=self.C
        j=torch.arange(c,device=device)
        self.parity=((j[:,None]+j[None,:])%2==0).float()[None,None,:,:,None,None,None]
    def __call__(self,image,guide):
        # image and guide HWC float32 [0,1]; source is exactly the prepared tile.
        h,w,_=image.shape;p=self.P;c=self.C;b=p*c
        if image.shape!=guide.shape or h%b or w%b:raise ValueError('Grid correction requires matching 256-aligned tile')
        by,bx=h//b,w//b
        def cells(x):
            return x.reshape(by,c,p,bx,c,p,3).permute(0,3,1,4,2,5,6)
        def lap(x):
            q=F.pad(x.permute(2,0,1)[None],(1,1,1,1),mode='replicate')[0].permute(1,2,0)
            return 4*x-q[:-2,1:-1]-q[2:,1:-1]-q[1:-1,:-2]-q[1:-1,2:]
        # Guide activity: protect source edges and textures; only use quiet
        # cells to fit the phase pattern. High-pass residual removes ramps.
        g=guide
        gx=(g[:,1:]-g[:,:-1]).abs().mean(-1); gy=(g[1:]-g[:-1]).abs().mean(-1)
        activity=F.avg_pool2d((F.pad(gx[None,None],(0,1,0,0))+F.pad(gy[None,None],(0,0,0,1))),p,p)[0,0]
        quiet=(1-activity/.035).clamp(0,1).square()
        weights=quiet.reshape(by,c,bx,c).permute(0,2,1,3)[...,None,None,None]
        # Remove tile border cells from the fit, not from delivery.
        valid=torch.ones((h//p,w//p),device=image.device);valid[[0,-1],:]=0;valid[:,[0,-1]]=0
        weights=weights*valid.reshape(by,c,bx,c).permute(0,2,1,3)[...,None,None,None]
        # Fit disjoint interleaved sets of cells. A true repetitive lattice
        # must predict held-out phases, not simply have energy at that period.
        r=cells(lap(image-guide)); s=cells(lap(guide))
        wa=weights*self.parity; wb=weights*(1-self.parity)
        def fold(x,wt):
            q=(x*wt).sum((2,3))/wt.sum((2,3)).clamp_min(1e-6)
            q=q.permute(0,1,4,2,3).contiguous()
            return torch.fft.irfft2(torch.fft.rfft2(q)*self.inverse,s=(p,p))
        a=fold(r,wa); d=fold(r,wb); src=fold(s,weights)
        dims=(-3,-2,-1)
        norm=lambda t:t.square().mean(dims).sqrt()
        na,nd=norm(a),norm(d); mean=(a+d)*.5; amp=norm(mean)
        agree=(a*d).mean(dims)/(na*nd).clamp_min(1e-12)
        consistency=(1-norm(a-d)/(na+nd).clamp_min(1e-6)).clamp(0,1)
        # A small amplitude floor and independent-split agreement, plus
        # protection against a pattern already present in the source.
        gate=((agree-.40)/.45).clamp(0,1)*((consistency-.35)/.40).clamp(0,1)
        gate*=((amp-self.amplitude_floor)/.00115).clamp(0,1)
        gate*=(1-norm(src)/(amp+.00035)).clamp(0,1)
        gate*=((torch.minimum(wa.sum((2,3,4,5,6)),wb.sum((2,3,4,5,6)))-5)/10).clamp(0,1)
        # Smooth template variation at cell resolution, not image pixels.
        # No RGB filtering, no frame-level scalar synchronization.
        template=(mean*gate[...,None,None,None]*self.strength).clamp(-.009,.009)
        # each phase has its own smoothly interpolated amplitude/shape
        grid=template.permute(2,3,4,0,1).reshape(1,3*p*p,by,bx)
        grid=F.interpolate(grid,size=(h//p,w//p),mode='bilinear',align_corners=False)
        delta=F.pixel_shuffle(grid,p)[0].permute(1,2,0)
        protect=F.interpolate(quiet[None,None],size=(h,w),mode='bilinear',align_corners=False)[0,0]
        delta=delta*protect[...,None]
        out=(image-delta).clamp(0,1)
        stats=torch.stack((gate.mean(),(gate>.10).float().mean(),amp.mean(),delta.square().mean().sqrt(),delta.abs().amax(),agree.mean()))
        return out,stats
