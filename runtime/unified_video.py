"""Unified production routing; native qualified implementation remains byte-identical."""
import torch
from . import production as prod, hardware, video as v
from .production_controls import KandinskyImageSRUniversal as StableUniversal, AUTO, COMPAT
from .portable_preview import PortableSession, CHOICES
from .spatial import grouped_tile_plan
import inspect
import time

ATTENTION=('Auto (Kitchen preferred)', 'Comfy Kitchen', 'Sage2', 'PyTorch SDPA', 'Safe (original PyTorch)')
MAP=dict(zip(ATTENTION[1:4],CHOICES[1:4]))

def recoverable(e):
    # Never swallow cancellation, invalid CUDA context, or failed restoration.
    return not (v.cancellation(e) or isinstance(e,prod.RestoreFailure) or any(s in str(e).lower() for s in ('device-side assert','illegal memory access','unspecified launch failure','did not unload','cuda error: unknown error')))

class UnifiedSession(PortableSession):
    def __init__(self, upstream, model, vae, device, geom, choice):
        super().__init__(upstream,model,vae,device,geom,choice)
        # Factor-based jobs retain original source tile interpolation semantics.
        if geom['size_mode']=='Native scale':
            try:
                grouped_tile_plan(inspect.getmodule(type(upstream)).K,*geom['source_hw'],geom['conditioning'],int(model.tile),geom['overlap'],True)
                self.rectangle=True
            except ValueError:self.rectangle=False
            except BaseException:
                self.close();raise
    def render(self,upstream,vae,image,geom,progress):
        if geom['size_mode']!='Native scale':return super().render(upstream,vae,image,geom,progress)
        tick=time.monotonic(); adapter=self.adapter
        before=(adapter.blocks,adapter.attentions,adapter.attention.calls if adapter.attention else 0) if adapter else None
        with v.quiet_loads():
            out,detail=v.grouped_candidate(upstream,self.model,vae,image,geom['conditioning'],geom['creativity'],geom['overlap'],v.sync,v.interrupt,v.log,transformer_fn=adapter,rectangular=self.rectangle,group_size=self.group,progress=progress)
        if adapter:
            expected=len(image)*detail['tiles_per_frame']*len(self.model.patcher.model.visual_transformer_blocks)
            if expected<=0 or adapter.blocks-before[0]!=expected or adapter.attentions-before[1]!=expected or (adapter.attention and adapter.attention.calls-before[2]!=expected):raise RuntimeError('Incomplete portable transformer substitution')
            if adapter.attention:detail['attention_validation']=adapter.attention.validated
        out=v.resize(out,*geom['output_hw']).detach().cpu().float().contiguous()
        if tuple(out.shape)!=(len(image),*geom['output_hw'],3) or not bool(torch.isfinite(out).all()):raise RuntimeError('Invalid portable output')
        wall=time.monotonic()-tick
        return out,dict(detail,portable_preview=dict(self.row,rectangular=self.rectangle,group=self.group,compiled=adapter is not None),parent_chunk_wall_s=wall,delivery_fps=len(out)/max(wall,1e-9))

class UnifiedVideo(StableUniversal):
    DESCRIPTION='One workflow: Automatic uses the qualified Blackwell renderer or optimized portable inference. Portable Auto prefers installed Comfy Kitchen, then Sage2, SDPA, rectangular/original math, then conservative PyTorch. First-frame qualification before output; no mid-video backend changes. Attention preference applies to portable inference; the qualified native profile retains Sage3. Safe mode forces original portable processing.'
    @classmethod
    def INPUT_TYPES(cls):
        schema=super().INPUT_TYPES()
        schema['required']['acceleration']=( [AUTO,COMPAT,'Safe mode'],{'tooltip':'Automatic: qualified Blackwell native, otherwise optimized portable. Compatibility: optimized portable. Safe mode: original conservative portable.'})
        schema['optional']['attention_backend']=(list(ATTENTION),{'default':ATTENTION[0],'tooltip':'Portable attention only. Auto prefers installed Kitchen, then Sage2, then PyTorch SDPA. The qualified native path retains Sage3. Explicit attention choices fail visibly if unavailable.'})
        return schema
    def upscale(self,*args,attention_backend=ATTENTION[0],acceleration=AUTO,**kwargs):
        if attention_backend not in ATTENTION:raise ValueError('Unknown attention backend')
        self.preference=attention_backend
        self.safe=acceleration=='Safe mode' or attention_backend==ATTENTION[-1]
        self.allow_native=acceleration==AUTO and not self.safe
        return super().upscale(*args,acceleration=COMPAT if self.safe else acceleration,**kwargs)
    def _upscale(self,*args,**kwargs):
        # Base production upscale calls positionally; preserve strict native geometry
        # and use a persistent job marker if native preparation rejects the runtime.
        a=list(args); idx=16 # acceleration position in bound _upscale call
        if len(a)<17:raise RuntimeError('Unexpected production call signature')
        owner=(id(a[6]),str(a[9]))
        active=prod.ACTIVE
        if active is not None and active.get('owner')==owner and active.get('unified_forced_portable'):
            # Only a true continuation can inherit the fallback decision.
            try:requeue=int(a[8][str(a[6].unique_id)]['inputs'].get('requeue',0))
            except (AttributeError,KeyError,TypeError,ValueError):requeue=0
            if requeue:a[idx]=hardware.STANDARD
        try:return super()._upscale(*a,**kwargs)
        except RuntimeError as e:
            state=prod.ACTIVE
            if not (self.allow_native and a[idx]!=hardware.STANDARD and str(e).startswith('Native preparation unavailable:') and state and state['frames']==0 and recoverable(e)):raise
            v.log('Automatic: native preparation rejected; qualifying optimized portable instead: '+str(e)[:600])
            prod.close_active('native_preparation_fallback')
            a[idx]=hardware.STANDARD
            result=super()._upscale(*a,**kwargs)
            if prod.ACTIVE is not None:prod.ACTIVE['unified_forced_portable']=True
            return result
    def _render_chunk(self,state,image,model,vae,geom,acceleration,requeue,strict_native,progress):
        requested=(self.preference,self.safe,self.allow_native)
        if requeue==0:state['unified_requested']=requested
        elif state.get('unified_requested')!=requested:raise RuntimeError('Acceleration settings changed mid-video; restart video')
        if state['backend']=='native':
            try:return super()._render_chunk(state,image,model,vae,geom,acceleration,requeue,strict_native,progress)
            except Exception as e:
                if not(self.allow_native and requeue==0 and state['frames']==0 and not progress.done and recoverable(e)):raise
                state['worker'].close();state['worker']=None;state['backend']='portable'
                state['reason']='Native first chunk failed before output: '+str(e)[:600]
                v.log('Automatic: '+state['reason']+'; qualifying portable for entire video')
        if self.safe or torch.device(model.patcher.load_device).type!='cuda' or geom['output_hw']==geom['source_hw'] or geom['size_mode'] not in ('Direct target','Native scale'):
            return super()._render_chunk(state,image,model,vae,geom,hardware.STANDARD,requeue,strict_native,progress)
        if requeue==0:
            state['unified_preference']=self.preference
            choices=(CHOICES[1],CHOICES[2],CHOICES[3],CHOICES[-1]) if self.preference==ATTENTION[0] else (MAP[self.preference],)
            for choice in choices:
                session=None
                try:
                    session=UnifiedSession(state['upstream'],model,vae,torch.device(model.patcher.load_device),geom,choice)
                    # Use actual activations and compilation, not merely import checks.
                    # Do not emit progress or frames before committing to a candidate.
                    session.render(state['upstream'],vae,image[:1],geom,None)
                    state['worker']=session
                    v.log('Portable qualification passed: '+choice)
                    break
                except Exception as e:
                    if session is not None:session.close()
                    if self.preference!=ATTENTION[0] or not recoverable(e):raise
                    v.log('Portable qualification rejected '+choice+': '+str(e)[:450])
            else:
                state['unified_conservative']=True
                v.log('Portable qualification exhausted; original PyTorch for entire video')
        elif state.get('unified_preference')!=self.preference:raise RuntimeError('Attention changed mid-video; restart video')
        if state.get('unified_conservative'):
            return super()._render_chunk(state,image,model,vae,geom,hardware.STANDARD,requeue,strict_native,progress)
        session=state.get('worker')
        if not isinstance(session,UnifiedSession):raise RuntimeError('Missing portable session; restart video')
        state['portable_geometry']=geom
        out,detail=session.render(state['upstream'],vae,image,geom,progress)
        progress(len(out),len(image))
        return out,detail,None
