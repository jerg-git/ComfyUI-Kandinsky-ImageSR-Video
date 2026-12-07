"""Unified production routing; native qualified implementation remains byte-identical."""
import torch
from . import production as prod, hardware, video as v
from .production_controls import KandinskyImageSRUniversal as StableUniversal, AUTO, COMPAT
from .portable_preview import PortableSession, CHOICES
from .spatial import grouped_tile_plan
import inspect
import time
from . import rtx_portable_profile as rtx_profile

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
        if getattr(self,"rtx_gpu_staging",False):return rtx_profile.staged_render(self,upstream,vae,image,geom,progress)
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
    DESCRIPTION='One workflow: Automatic uses the qualified Blackwell renderer or optimized portable inference. Portable Auto prefers installed Comfy Kitchen, then Sage2, SDPA, rectangular/original math, then conservative PyTorch. Ampere/Ada Automatic uses an isolated, persistent hardware profile when qualified; other paths use portable qualification. No mid-video backend changes. Attention preference applies to portable inference; the qualified native profile retains Sage3. Safe mode forces original portable processing.'
    @classmethod
    def INPUT_TYPES(cls):
        schema=super().INPUT_TYPES()
        schema['required']['acceleration']=( [AUTO,COMPAT,'Safe mode'],{'tooltip':'Automatic: qualified Blackwell native, otherwise optimized portable. Compatibility: optimized portable. Safe mode: original conservative portable.'})
        schema['optional']['attention_backend']=(list(ATTENTION),{'default':ATTENTION[0],'tooltip':'Portable attention only. Auto initially prefers installed Kitchen, then Sage2, then PyTorch SDPA. Ampere/Ada compares qualified alternatives before output. The qualified native path retains Sage3. Explicit attention choices fail visibly if unavailable.'})
        schema['optional']['generate_report']=('BOOLEAN', {'default':False,'label_on':'On','label_off':'Off','tooltip':'Save a local diagnostic ZIP for troubleshooting (all acceleration modes). Off by default; no automatic upload. Includes timings, hardware, backend decisions and logs. Review before sharing.'})
        schema['optional']['advanced_benchmark']=('BOOLEAN', {'default':False,'label_on':'On','label_off':'Off','tooltip':'Detailed benchmark diagnostics and GPU timings; includes Basic report. Automatic Ampere/Ada acceleration qualifies independently of this option. A completed matching profile is reused; an incomplete qualification can be retried. No footage included or uploaded.'})
        schema['optional']['unrestricted_rtx_speedups']=('BOOLEAN', {'default':False,'label_on':'On','label_off':'Off','tooltip':'Unrestricted RTX 30/40-Series Speedups (Experimental): bypass numerical image-quality gates on eligible Automatic Ampere/Ada routes. May introduce visual artifacts or alter reconstructed detail. Test a short sample first. No minimum percentage gain, but only a faster matched route can replace the guarded winner. Hardware, execution and output sanity checks still apply.'})
        if 'decoder_precision' in schema['optional']:
            schema['optional']['decoder_precision'][1]['tooltip']='Blackwell decoder precision; on eligible Ada, High precision also excludes FP8 decoder challengers.'
        return schema
    def upscale(self,*args,attention_backend=ATTENTION[0],acceleration=AUTO,generate_report=False,advanced_benchmark=False,unrestricted_rtx_speedups=False,**kwargs):
        if attention_backend not in ATTENTION:raise ValueError('Unknown attention backend')
        self.preference=attention_backend
        self.safe=acceleration=='Safe mode' or attention_backend==ATTENTION[-1]
        self.allow_native=acceleration==AUTO and not self.safe
        self.advanced_benchmark=bool(advanced_benchmark)
        self.unrestricted_rtx_speedups=bool(unrestricted_rtx_speedups)
        token=prod.REPORT_REQUEST.set(bool(generate_report or advanced_benchmark))
        try:return super().upscale(*args,acceleration=COMPAT if self.safe else acceleration,**kwargs)
        finally:prod.REPORT_REQUEST.reset(token)
    def _upscale(self,*args,**kwargs):
        # Base production upscale calls positionally; preserve strict native geometry
        # and use a persistent job marker if native preparation rejects the runtime.
        a=list(args); idx=16 # acceleration position in bound _upscale call
        if len(a)<17:raise RuntimeError('Unexpected production call signature')
        self._portable_checkpoint=a[3];self._portable_prompt=a[8];self._portable_uid=a[9]
        from .universal_decoder import FP16
        self._sm8_allow_fp8=(a[20] if len(a)>20 else kwargs.get('decoder_precision'))!=FP16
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
        from .production_diagnostics import decision
        def route(message):
            v.log(message);decision(state,message)
        advanced=bool(getattr(self,'advanced_benchmark',False))
        unrestricted=bool(getattr(self,'unrestricted_rtx_speedups',False) and self.allow_native and rtx_profile.eligible(state.get('hardware',{})))
        requested=(self.preference,self.safe,self.allow_native,advanced,unrestricted)
        if requeue==0 and advanced and state.get('report_root') is not None:
            eligible=bool(self.allow_native and rtx_profile.eligible(state.get('hardware',{})) and geom['output_hw']!=geom['source_hw'] and geom['size_mode'] in ('Direct target','Native scale'))
            state['advanced_benchmark']=eligible
            prod.atomic_json(state['report_root']/f'production-{state["run_id"]}-advanced-request.json',dict(requested=True,eligible=eligible,scope='Detailed SM8.x Automatic qualification diagnostics' if eligible else 'Basic report only: advanced probes require Ampere/Ada Automatic upscaling',soft_budget_seconds=1500,hard_worker_timeout_seconds=1800,includes_basic=True))
        if requeue==0:decision(state,f'Unified request: attention={self.preference}, safe={self.safe}, automatic={self.allow_native}')
        if requeue==0:
            state['unified_requested']=requested
            state['sm8_allow_fp8']=getattr(self,'_sm8_allow_fp8',True)
            state['sm8_unrestricted']=unrestricted
        elif state.get('unified_requested')!=requested:raise RuntimeError('Acceleration settings changed mid-video; restart video')
        if state['backend']=='native':
            try:return super()._render_chunk(state,image,model,vae,geom,acceleration,requeue,strict_native,progress)
            except Exception as e:
                if not(self.allow_native and requeue==0 and state['frames']==0 and not progress.done and recoverable(e)):raise
                state['worker'].close();state['worker']=None;state['backend']='portable'
                state['reason']='Native first chunk failed before output: '+str(e)[:600]
                route('Automatic: '+state['reason']+'; qualifying portable for entire video')
        if self.safe or torch.device(model.patcher.load_device).type!='cuda' or geom['output_hw']==geom['source_hw'] or geom['size_mode'] not in ('Direct target','Native scale'):
            if requeue==0:decision(state,'Optimized portable/SM8 bypass: Safe mode, non-CUDA, same resolution or unsupported geometry')
            return super()._render_chunk(state,image,model,vae,geom,hardware.STANDARD,requeue,strict_native,progress)
        # Isolate speculative native kernels and dependency imports from ComfyUI.
        if state.get('backend')=='sm8-accelerated' or (requeue==0 and self.allow_native and rtx_profile.eligible(state.get('hardware',{}))):
            from . import older_rtx
            if state.get('backend')!='sm8-accelerated':
                try:
                    worker=older_rtx.prepare(state,model,vae,image,geom,acceleration,self.preference,getattr(self,'_portable_checkpoint',None),getattr(self,'_portable_prompt',None),getattr(self,'_portable_uid',None),progress)
                except Exception as e:
                    if not recoverable(e):raise
                    message='SM8.x eligibility/setup rejected: '+str(e)[:700]
                    route(message)
                    if state.get('report_root') is not None:state.setdefault('setup_log',[]).append(message)
                    worker=None
                if worker is not None:
                    state['worker']=worker;state['backend']='sm8-accelerated';state['reason']='Locally qualified SM8.x isolated profile: '+str(worker.ready['selected'])
                    state['portable_geometry']=geom
                    decision(state,state['reason']+'; reused='+str(worker.ready.get('reused')))
            if state.get('backend')=='sm8-accelerated':
                worker=state['worker']
                try:
                    out,detail=worker.render(image,v.interrupt,progress)
                    return out,detail,worker.proc.pid
                except Exception as e:
                    # CUDA failures occurred in the private worker, never the parent.
                    # If any frames were delivered, stop rather than change the route.
                    if v.cancellation(e):raise
                    older_rtx.record_failure(state,e)
                    if requeue!=0 or state['frames']!=0 or progress.done:raise
                    worker.close();state['worker']=None;state['backend']='portable'
                    state['reason']='SM8.x first chunk rejected before delivery; portable fallback'
                    route(state['reason']+': '+str(e)[-700:])
        if requeue==0:
            state['unified_preference']=self.preference
            from . import portable_choice_cache as choice_cache
            cache=choice_cache.path(state,model,vae,geom,self.preference,getattr(self,'_portable_checkpoint',None),getattr(self,'_portable_prompt',None),getattr(self,'_portable_uid',None))
            state['portable_choice_path']=cache
            cached=choice_cache.load(cache)
            choices=(CHOICES[1],CHOICES[2],CHOICES[3],CHOICES[-1]) if self.preference==ATTENTION[0] else (MAP[self.preference],)
            if cached in choices:
                try:
                    state['worker']=UnifiedSession(state['upstream'],model,vae,torch.device(model.patcher.load_device),geom,cached)
                    state['portable_cache_reused']=True
                    route('Portable choice cache reused: '+cached)
                except Exception as e:
                    if not recoverable(e):raise
                    choice_cache.invalidate(cache);state['worker']=None
                    route('Portable cached choice unavailable: '+str(e)[:450])
            if state.get('worker') is None:
                for choice in choices:
                    session=None
                    try:
                        session=UnifiedSession(state['upstream'],model,vae,torch.device(model.patcher.load_device),geom,choice)
                        trial_out,_=session.render(state['upstream'],vae,image[:1],geom,None)
                        if choice!=CHOICES[-1] and prod.is_upstream_quantized(model,model.patcher):
                            # Compare with the original arithmetic using the same tiles and quantized weights.
                            original=UnifiedSession(state['upstream'],model,vae,torch.device(model.patcher.load_device),geom,CHOICES[-1])
                            try:
                                ref,_=original.render(state['upstream'],vae,image[:1],geom,None)
                                if not rtx_profile.quality_ok(rtx_profile.difference(ref,trial_out)):raise RuntimeError('Compiled quantized route failed original-math quality screen')
                            finally:original.close()
                        state['worker']=session
                        choice_cache.save(cache,choice)
                        route('Portable qualification passed: '+choice)
                        break
                    except Exception as e:
                        if session is not None:session.close()
                        if self.preference!=ATTENTION[0] or not recoverable(e):raise
                        route('Portable qualification rejected '+choice+': '+str(e)[:450])
                else:
                    state['unified_conservative']=True
                    route('Portable qualification exhausted; original PyTorch for entire video')
        elif state.get('unified_preference')!=self.preference:raise RuntimeError('Attention changed mid-video; restart video')
        if state.get('unified_conservative'):
            return super()._render_chunk(state,image,model,vae,geom,hardware.STANDARD,requeue,strict_native,progress)
        session=state.get('worker')
        if not isinstance(session,UnifiedSession):raise RuntimeError('Missing portable session; restart video')
        state['portable_geometry']=geom
        try:out,detail=session.render(state['upstream'],vae,image,geom,progress)
        except Exception as e:
            if not state.get('portable_cache_reused'):raise
            from . import portable_choice_cache as choice_cache
            if not v.cancellation(e):choice_cache.invalidate(state.get('portable_choice_path'))
            if not (requeue==0 and not state['frames'] and not progress.done and recoverable(e)):raise
            state.pop('portable_cache_reused',None);session.close();state['worker']=None
            route('Cached portable execution rejected before delivery; requalifying once')
            # Bypass a repeated isolated worker attempt during this retry.
            allowed=self.allow_native;self.allow_native=False
            try:result=self._render_chunk(state,image,model,vae,geom,acceleration,requeue,strict_native,progress)
            finally:self.allow_native=allowed;state['unified_requested']=requested
            return result
        progress(len(out),len(image))
        return out,detail,None
