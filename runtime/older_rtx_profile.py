"""One-time independent SM8.x qualification. Executed only in isolated worker."""
import copy, gc, json, math, time, inspect, contextlib
from pathlib import Path
import torch
from . import video as v, portable_pilot as pilot
from .portable_preview import CHOICES
from .unified_video import UnifiedSession, ATTENTION, MAP, recoverable
from .rtx_portable_profile import difference,quality_ok,staging_reason
from .rtx_portable_spatial import grouped_device
from .spatial import grouped_tile_plan
from .older_rtx_vae import Samples,VAEProxy,build,load_engine
from .older_rtx_transformer import Adapter
from .older_rtx_runtime import runtime_choices,open_runtime,onnx_ready
from .production import atomic_json,stamp,is_upstream_quantized

MIN_GAIN=.05
FINAL_GAIN=.10

class Session:
    def __init__(self,upstream,model,vae,geom,choice,device):
        self.base=UnifiedSession(upstream,model,vae,device,geom,choice)
        self.upstream=upstream;self.vae=vae;self.geom=geom;self.device=device
        self.engines={};self.variants={};self.staging=False;self.int8=False;self.graph=False
        self.adapter=None;self.configure_transformer(False,False)
        self.label=self.base.row.get('attention','original SDPA')
    def configure_transformer(self,int8,graph):
        if self.adapter is not None:self.adapter.close()
        self.int8=int8;self.graph=graph
        self.adapter=Adapter(self.base.adapter,self.device,int8,graph)
    def set_attention(self,label):
        if self.base.adapter is None:raise RuntimeError('Compiled transformer unavailable')
        if label=='SDPA':att=None
        else:
            kernel,origin=pilot.resolve_candidate(label,self.device);att=pilot.AttentionAdapter(kernel,origin)
        self.base.adapter.attention=att;self.base.row['attention']=label;self.label=label
    def tile(self):
        g=self.geom;direct=g['size_mode']=='Direct target';shape=g['neural_hw'] if direct else g['source_hw'];factor=1 if direct else g['conditioning']
        K=inspect.getmodule(type(self.upstream)).K
        return grouped_tile_plan(K,*shape,factor,int(self.base.model.tile),g['overlap'],self.base.rectangle)[:2]
    @torch.inference_mode()
    def render(self,image,capture=None):
        g=self.geom;direct=g['size_mode']=='Direct target';start=time.perf_counter()
        data=v.resize(image,*g['neural_hw']) if direct else image
        factor=1 if direct else g['conditioning']
        vae=self.vae
        if self.staging:
            vae=copy.copy(vae)
            if vae is self.vae:raise RuntimeError('VAE wrapper copy returned original')
            vae.output_device=self.device
        proxy=VAEProxy(vae,self.device,self.engines,self.device if self.staging else vae.output_device)
        if capture is not None:
            if self.engines or self.staging:raise RuntimeError('Capture requires reference route')
            proxy=capture
        a=self.adapter;before=a.stats();calls=dict(getattr(proxy,'calls',{}))
        with v.quiet_loads():
            out,d=(grouped_device if self.staging else v.grouped_candidate)(self.upstream,self.base.model,proxy,data,factor,g['creativity'],g['overlap'],v.sync,v.interrupt,v.log,conditioning_factor=g['conditioning'],transformer_fn=a,rectangular=self.base.rectangle,group_size=self.base.group,progress=lambda *_:None)
        out=v.resize(out,*g['output_hw']).detach().cpu().float().contiguous()
        v.sync(self.device)
        if tuple(out.shape)!=(len(image),*g['output_hw'],3) or not bool(torch.isfinite(out).all()):raise RuntimeError('Invalid output')
        expected=len(image)*d['tiles_per_frame'];after=a.stats();delta={k:after[k]-before[k] for k in after if k!='int8_modules'};delta['int8_modules']=after['int8_modules']
        if delta['tiles']!=expected:raise RuntimeError('Transformer tile execution mismatch')
        if self.graph:
            if delta['graph_replays']!=expected:raise RuntimeError('Missing CUDA graph replay')
        else:
            if self.base.adapter is not None:
                n=expected*len(self.base.model.patcher.model.visual_transformer_blocks)
                if delta['eager_blocks']!=n or delta['eager_attentions']!=n:raise RuntimeError('Incomplete compiled transformer execution')
                if self.base.adapter.attention and delta['attention_calls']!=n:raise RuntimeError('Missing custom attention execution')
            if self.int8 and delta['int8_linear_calls']!=expected*after['int8_modules']:raise RuntimeError('Missing native INT8 GEMMs')
        actual={k:getattr(proxy,'calls',{}).get(k,0)-calls.get(k,0) for k in self.engines}
        if any(n!=expected for n in actual.values()):raise RuntimeError('Missing TensorRT VAE execution')
        wall=time.perf_counter()-start
        return out,dict(d,parent_chunk_wall_s=wall,delivery_fps=len(out)/wall,accelerated_vae_calls=actual,transformer_execution=delta,attention=self.label,gpu_staging=self.staging,vae_variants=dict(self.variants),int8=self.int8,graph=self.graph)
    def close(self):
        if self.adapter:self.adapter.close()
        for e in self.engines.values():e.close()
        self.engines.clear();self.base.close()
        if hasattr(self,'runtime_stack'):self.runtime_stack.close()
    def config(self):
        return dict(choice=self.base.choice,attention=self.label,staging=self.staging,variants=dict(self.variants),int8=self.int8,graph=self.graph,rectangle=self.base.rectangle,group=self.base.group)


def qualify(job,upstream,model,vae,frames,root,stage):
    device=torch.device(job['device']);geom=job['geometry'];user=Path(job['user']);cache=Path(job['cache']);cache.mkdir(parents=True,exist_ok=True)
    report_path=root/'qualification.json';profile_path=cache/'profile.json'
    quantized=is_upstream_quantized(model,model.patcher)
    if quantized!=job.get('upstream_quantized',quantized):raise RuntimeError('Upstream quantization identity differs from parent')
    row=dict(status='running',identity=job['key'],trials=[],hardware=job['hardware'],geometry=geom,upstream_quantized=quantized,precision=str(model.precision),fingerprint_policy='canonical AST, original approved hashes')
    def mark(label):
        row['stage']=label;atomic_json(report_path,row);stage(label)
    def record(r):row['trials'].append(r);atomic_json(report_path,row)
    def publish(status,**extra):
        row.update(status=status,**extra);atomic_json(report_path,row);atomic_json(profile_path,row)
    runtime=None;trt=None;logger=None;runtime_spec=None
    runtime_stack=contextlib.ExitStack()
    def get_runtime(spec=None):
        nonlocal runtime,trt,logger,runtime_spec
        if runtime is not None:return
        choices=[spec] if spec is not None else runtime_choices(user,torch.version.cuda,job['allow_downloads'],v.interrupt,stage)
        errors=[]
        for site,name in choices:
            try:
                scope=contextlib.ExitStack()
                from .rtx_runtime import runtime_scope
                if name!='tensorrt':scope.enter_context(runtime_scope(site))
                candidate=open_runtime(site,name)
                lg=candidate.Logger(candidate.Logger.WARNING)
                rt=candidate.Runtime(lg)
                if spec is not None:
                    runtime_stack.enter_context(scope.pop_all())
                    trt,logger,runtime=candidate,lg,rt;runtime_spec=[str(site),name];return
                from .rtx_worker import make_engine
                blob=make_engine(candidate,lg)
                eng=rt.deserialize_cuda_engine(blob);ctx=eng.create_execution_context()
                x=torch.arange(4,device=device,dtype=torch.float32).reshape(1,4);y=torch.empty_like(x)
                if not ctx.set_tensor_address('input',x.data_ptr()) or not ctx.set_tensor_address('output',y.data_ptr()) or not ctx.execute_async_v3(torch.cuda.current_stream(device).cuda_stream):raise RuntimeError('TensorRT probe execution failed')
                v.sync(device)
                if not torch.equal(x,y):raise RuntimeError('TensorRT probe result invalid')
                del ctx,eng,blob,x,y
                runtime_stack.enter_context(scope.pop_all())
                trt,logger,runtime=candidate,lg,rt;runtime_spec=[str(site),name];return
            except Exception as e:
                scope.close()
                if not recoverable(e):raise
                errors.append(str(e)[:300]);stage('TensorRT runtime unavailable: '+errors[-1])
        raise RuntimeError('No compatible TensorRT runtime: '+str(errors)[-900:])
    def path_for(phase,variant):return cache/f'{phase}-{variant}.engine'
    def install_engine(s,phase,variant):
        path=path_for(phase,variant)
        e=load_engine(trt,runtime,path,device,phase,s.tile(),vae)
        s.engines[phase]=e;s.variants[phase]=variant;return e
    def cleanup():gc.collect();torch.cuda.empty_cache();v.sync(device)
    cached=None
    try:
        cached=json.loads(profile_path.read_text())
        if cached.get('identity')!=job['key'] or cached.get('status')!='accepted':cached=None
    except (OSError,ValueError):pass
    if cached:
        mark('Reusing qualified SM8.x profile (no repeated benchmark)')
        s=Session(upstream,model,vae,geom,cached['selected']['choice'],device)
        try:
            c=cached['selected']
            if c['rectangle']!=s.base.rectangle or c['group']!=s.base.group:raise RuntimeError('Model residency or tile geometry changed')
            if c['attention']!=s.label:s.set_attention(c['attention'])
            if c['variants']:
                get_runtime(cached['runtime'])
                if str(trt.__version__)!=cached['runtime_version']:raise RuntimeError('TensorRT version changed')
                for phase,variant in c['variants'].items():
                    if stamp(path_for(phase,variant))!=cached['engines'][phase]:raise RuntimeError('Cached engine changed')
                    install_engine(s,phase,variant)
            s.staging=c['staging']
            if s.staging:
                reason=staging_reason(s.base,vae,geom,job['hardware'])
                if reason:raise RuntimeError('Cached staging memory gate: '+reason)
            s.configure_transformer(c['int8'],c['graph'])
            s.runtime_stack=runtime_stack
            row.update(status='accepted',reused=True,selected=c,baseline_wall_s=cached['baseline_wall_s'],selected_wall_s=cached['selected_wall_s'],runtime=cached.get('runtime'),qualification_trials=cached['trials'])
            atomic_json(report_path,row)
            return s,row
        except Exception:
            s.close();raise
    choices=(CHOICES[1],CHOICES[2],CHOICES[3],CHOICES[-1]) if job['preference']==ATTENTION[0] else (MAP[job['preference']],)
    s=None;ref=None;sample=frames[:min(2,len(frames))]
    # Quantized checkpoints retain their custom Linear kernels. Screen compiled
    # math against the same checkpoint with original transformer arithmetic.
    original_ref=None;original_wall=None
    if quantized:
        mark('Reference upstream quantized transformer (rectangular, original math)')
        control=Session(upstream,model,vae,geom,CHOICES[-1],device)
        try:
            control.render(sample)
            tick=time.perf_counter();original_ref,detail=control.render(sample);original_wall=time.perf_counter()-tick
            record(dict(label='upstream quantized reference',status='complete',wall_s=original_wall,detail=detail))
        finally:control.close()
    for choice in choices:
        try:
            mark('Reference portable: '+choice)
            s=Session(upstream,model,vae,geom,choice,device)
            s.render(sample)
            cap=Samples(vae)
            tick=time.perf_counter();ref,detail=s.render(sample,capture=cap);base=time.perf_counter()-tick
            # Capture incurs two tile copies; measure a normal control separately.
            tick=time.perf_counter();ref,detail=s.render(sample);base=time.perf_counter()-tick
            if original_ref is not None and choice!=CHOICES[-1]:
                metrics=difference(original_ref,ref)
                if not quality_ok(metrics) or base>original_wall/(1+MIN_GAIN):
                    raise RuntimeError('Compiled quantized route did not clear reference speed/quality gate: '+str(metrics))
            record(dict(label='reference',status='complete',wall_s=base,detail=detail));break
        except Exception as e:
            if s:s.close();s=None
            if not recoverable(e) or job['preference']!=ATTENTION[0]:raise
            record(dict(label=choice,status='unavailable',reason=str(e)[:600]));cleanup()
    if s is None:publish('rejected',reason='No optimized reference route');runtime_stack.close();return None,row
    best=base
    if original_ref is not None:ref=original_ref
    def trial(label,enable,rollback):
        nonlocal best
        mark('Qualifying '+label)
        try:
            enable()
            s.render(sample)
            tick=time.perf_counter();out,detail=s.render(sample);wall=time.perf_counter()-tick
            metrics=difference(ref,out);accepted=quality_ok(metrics) and wall<=best/(1+MIN_GAIN)
            record(dict(label=label,status='complete',accepted=accepted,wall_s=wall,quality=metrics,detail=detail))
            if accepted:best=wall;return True
        except Exception as e:
            if not recoverable(e):raise
            record(dict(label=label,status='rejected',reason=f'{type(e).__name__}: {e}'[:1000]))
        rollback();cleanup()
        # Recovery before testing another route. Do not pretend failed GPU kernels left state sound.
        recovered,_=s.render(sample[:1]);
        if not quality_ok(difference(ref[:1],recovered)):raise RuntimeError('Recovery failed against reference')
        return False
    # Prioritize 52% VAE critical path before attention or transfer work.
    try:
        mark('Preparing independent TensorRT VAE runtime')
        get_runtime();onnx_ready(user,job['allow_downloads'],v.interrupt,stage)
    except Exception as e:
        if not recoverable(e):raise
        record(dict(label='TensorRT runtime/ONNX',status='unavailable',reason=str(e)[:1000]));trt=None
    if trt is not None:
        for phase in ('encode','decode'):
            # Full FP16 first; decoder PCA separately tested, not blindly accepted.
            for variant in (('full','pca') if phase=='decode' else ('full',)):
                if variant=='pca':
                    # Frozen calibration is tied to the ordinary BF16 checkpoint.
                    # Full FP16 VAE engines are independent of transformer precision.
                    if quantized:
                        record(dict(label='decode pca',status='skipped',reason='Frozen calibration not qualified for upstream quantized checkpoint'));continue
                    try:
                        from . import universal_decoder as ud
                        ud.load(job['identity'])
                    except Exception as e:record(dict(label=phase+' '+variant,status='unavailable',reason=str(e)[:400]));continue
                prev=s.engines.get(phase);prev_variant=s.variants.get(phase)
                # Existing accepted engine may be kept while building the alternate.
                def enable(phase=phase,variant=variant):
                    path=path_for(phase,variant)
                    if not path.exists():
                        mark('Building FP16 TensorRT '+phase+' '+variant)
                        build(trt,logger,vae,device,phase,s.tile(),cap.samples[phase][0],path,job['identity'],variant)
                    install_engine(s,phase,variant)
                def rollback(phase=phase,prev=prev,prev_variant=prev_variant):
                    cur=s.engines.pop(phase,None)
                    if cur is not None and cur is not prev:cur.close()
                    if prev is not None:s.engines[phase]=prev;s.variants[phase]=prev_variant
                    else:s.variants.pop(phase,None)
                if trial('TensorRT '+phase+' '+variant,enable,rollback) and prev is not None:prev.close()
    try:reason=staging_reason(s.base,vae,geom,job['hardware'])
    except Exception as e:reason=str(e)
    if reason:record(dict(label='GPU staging',status='skipped',reason=reason))
    else:trial('GPU staging',lambda:setattr(s,'staging',True),lambda:setattr(s,'staging',False))
    if s.base.adapter is not None and job['preference']==ATTENTION[0]:
        for label in ('Sage2','Comfy Kitchen INT8','SDPA'):
            if label==s.label:continue
            old=s.label
            trial('Attention '+label,lambda label=label:s.set_attention(label),lambda old=old:s.set_attention(old))
    if quantized:
        record(dict(label='Native INT8 FFN / CUDA graph transformer',status='skipped',reason='Preserve upstream quantized kernels; no secondary quantization or unverified graph capture'))
    if not quantized and not pilot.dynamic_patcher(s.base.model.patcher):
        trial('Native INT8 FFN',lambda:s.configure_transformer(True,False),lambda:s.configure_transformer(False,False))
        # Graph pointers may not outlive VAE model-manager loads. Require both
        # standalone engines and static transformer; never graph a dynamic model.
        if set(s.engines)=={'encode','decode'}:
            q=s.int8
            trial('CUDA graph transformer',lambda:s.configure_transformer(q,True),lambda:s.configure_transformer(q,False))
    # Final matched, warmed end-to-end comparison after all selected components.
    mark('Final compounded speed and output check')
    s.render(sample)
    tick=time.perf_counter();out,detail=s.render(sample);final=time.perf_counter()-tick
    metrics=difference(ref,out);baseline=original_wall if original_wall is not None else base;good=quality_ok(metrics) and final<=baseline/(1+FINAL_GAIN)
    record(dict(label='final combined',status='complete',accepted=good,wall_s=final,quality=metrics,detail=detail))
    if not good:
        publish('rejected',baseline_wall_s=baseline,selected_wall_s=final,reason='Combined profile did not clear 10% speed and numerical gate');s.close();runtime_stack.close();return None,row
    s.runtime_stack=runtime_stack
    config=s.config();engines={phase:stamp(path_for(phase,variant)) for phase,variant in s.variants.items()}
    publish('accepted',selected=config,baseline_wall_s=baseline,selected_wall_s=final,runtime=runtime_spec,runtime_version=str(trt.__version__) if trt else None,engines=engines)
    stage(f'SM8.x qualified {baseline/final:.2f}x matched renderer speed: {config}')
    return s,row
