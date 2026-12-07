"""One-time independent SM8.x qualification. Executed only in isolated worker."""
import copy, gc, json, math, time, inspect, contextlib, shutil
from pathlib import Path
import torch
from . import video as v, portable_pilot as pilot
from .portable_preview import CHOICES
from .unified_video import UnifiedSession, ATTENTION, MAP, recoverable
from .rtx_portable_profile import staging_reason
from .sm8_quality import difference,quality_ok as quality_gate,policy
from .rtx_portable_spatial import grouped_device
from .spatial import grouped_tile_plan
from .older_rtx_vae import Samples,VAEProxy,build,load_engine
from .older_rtx_transformer import Adapter
from .sm8_decoder import fp8_eligible,fp8_variant
from .older_rtx_runtime import runtime_choices,open_runtime,onnx_ready,runtime_environment
from .production import atomic_json,stamp,is_upstream_quantized

MIN_GAIN=.05
FINAL_GAIN=.10

class Session:
    def __init__(self,upstream,model,vae,geom,choice,device):
        self.base=UnifiedSession(upstream,model,vae,device,geom,choice)
        self.upstream=upstream;self.vae=vae;self.geom=geom;self.device=device
        self.engines={};self.variants={};self.staging=False;self.int8=False;self.graph=False;self.async_download=False;self.profile_gpu=False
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
            out,d=(grouped_device if self.staging else v.grouped_candidate)(self.upstream,self.base.model,proxy,data,factor,g['creativity'],g['overlap'],v.sync,v.interrupt,v.log,conditioning_factor=g['conditioning'],transformer_fn=a,rectangular=self.base.rectangle,group_size=self.base.group,progress=lambda *_:None,**({'profile_gpu':self.profile_gpu,'async_download':self.async_download} if self.staging else {}))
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
        return out,dict(d,parent_chunk_wall_s=wall,delivery_fps=len(out)/wall,accelerated_vae_calls=actual,transformer_execution=delta,attention=self.label,gpu_staging=self.staging,vae_variants=dict(self.variants),int8=self.int8,graph=self.graph,graph_telemetry=a.graph.telemetry() if a.graph else None)
    def close(self):
        if self.adapter:self.adapter.close()
        for e in self.engines.values():e.close()
        self.engines.clear();self.base.close()
        if hasattr(self,'runtime_stack'):self.runtime_stack.close()
    def config(self):
        return dict(choice=self.base.choice,attention=self.label,staging=self.staging,variants=dict(self.variants),int8=self.int8,graph=self.graph,rectangle=self.base.rectangle,group=self.base.group,async_download=self.async_download)


def qualify(job,upstream,model,vae,frames,root,stage):
    device=torch.device(job['device']);geom=job['geometry'];user=Path(job['user']);cache=Path(job['cache']);cache.mkdir(parents=True,exist_ok=True)
    report_path=root/'qualification.json';profile_path=cache/'profile.json'
    quantized=is_upstream_quantized(model,model.patcher)
    if quantized!=job.get('upstream_quantized',quantized):raise RuntimeError('Upstream quantization identity differs from parent')
    advanced=bool(job.get('advanced',False));unrestricted=bool(job.get('unrestricted',False))
    def quality_ok(rows,*,gradient=False):return quality_gate(rows,gradient=gradient,unrestricted=unrestricted)
    active_policy=policy(unrestricted)
    started=time.monotonic();deadline=started+1500
    def time_left():return deadline-time.monotonic()
    row=dict(advanced_requested=advanced,advanced_complete=False,soft_budget_s=1500,status='running',identity=job['key'],trials=[],hardware=job['hardware'],geometry=geom,upstream_quantized=quantized,precision=str(model.precision),fingerprint_policy='canonical AST, original approved hashes',quality_policy=active_policy,legacy_engine_reuse=[],qualification_indices=job.get('qualification_indices'),first_batch_frames=job.get('first_batch_frames'))
    def mark(label):
        row['stage']=label;atomic_json(report_path,row);stage(label)
    def record(r):row['trials'].append(r);atomic_json(report_path,row)
    previous_accepted=None
    def publish(status,**extra):
        row.update(status=status,**extra);atomic_json(report_path,row)
        if status=='accepted' or previous_accepted is None:atomic_json(profile_path,row)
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
        raise RuntimeError('No compatible TensorRT runtime: '+runtime_environment(torch.version.cuda)+'; private downloads='+str(job['allow_downloads'])+'; '+(' | '.join(errors)[-650:] if errors else 'No local or pinned runtime candidates available'))
    def path_for(phase,variant):return cache/f'{phase}-{variant}.engine'
    def seed_engine(phase,variant,path):
        if path.exists():return False
        for cache_field,key_field in (('legacy_cache','legacy_key'),('engine_donor_cache','engine_donor_key')):
            if not job.get(cache_field):continue
            old=Path(job[cache_field])
            try:
                prior=json.loads((old/'profile.json').read_text())
                if prior.get('identity')!=job.get(key_field) or prior.get('status')!='accepted':continue
                if prior.get('runtime')!=runtime_spec or prior.get('runtime_version')!=str(trt.__version__):continue
                src=old/path.name
                if not src.is_file():continue
                if prior.get('selected',{}).get('variants',{}).get(phase)==variant and stamp(src)!=prior.get('engines',{}).get(phase):continue
                tmp=path.with_suffix('.reuse-tmp')
                try:
                    shutil.copy2(src,tmp);tmp.replace(path)
                finally:tmp.unlink(missing_ok=True)
                row['legacy_engine_reuse'].append(dict(phase=phase,variant=variant,status='copied for fresh qualification',source=cache_field));atomic_json(report_path,row)
                return True
            except (OSError,ValueError,KeyError,TypeError) as e:
                row['legacy_engine_reuse'].append(dict(phase=phase,variant=variant,status='not reused',reason=str(e)[:200]));continue
        return False
    def install_engine(s,phase,variant):
        path=path_for(phase,variant)
        e=load_engine(trt,runtime,path,device,phase,s.tile(),vae)
        s.engines[phase]=e;s.variants[phase]=variant;return e
    def cleanup():gc.collect();torch.cuda.empty_cache();v.sync(device)
    cached=None
    try:
        cached=json.loads(profile_path.read_text())
        if cached.get('identity')!=job['key'] or cached.get('status')!='accepted' or cached.get('quality_policy')!=active_policy:cached=None
    except (OSError,ValueError):pass
    if cached:previous_accepted=cached
    if cached and (job.get('reuse_only') or (cached.get('qualification_finished') and (not advanced or cached.get('frontier_complete')))):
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
            s.staging=c['staging'];s.async_download=bool(c.get('async_download',False));s.profile_gpu=advanced
            if s.staging:
                reason=staging_reason(s.base,vae,geom,job['hardware'])
                if reason:raise RuntimeError('Cached staging memory gate: '+reason)
            s.configure_transformer(c['int8'],c['graph'])
            s.runtime_stack=runtime_stack
            row.update(status='accepted',reused=True,advanced_complete=cached.get('advanced_complete',False),qualification_finished=cached.get('qualification_finished',False),frontier_complete=cached.get('frontier_complete',False),selected=c,baseline_wall_s=cached['baseline_wall_s'],selected_wall_s=cached['selected_wall_s'],runtime=cached.get('runtime'),qualification_trials=cached['trials'])
            atomic_json(report_path,row)
            return s,row
        except Exception:
            s.close();raise
    if job.get('reuse_only'):
        publish('rejected',reason='No accepted incumbent available for recovery');runtime_stack.close();return None,row
    choices=(CHOICES[1],CHOICES[2],CHOICES[3],CHOICES[-1]) if job['preference']==ATTENTION[0] else (MAP[job['preference']],)
    s=None;ref=None;sample=frames[:min(4,len(frames))]
    row['qualification_frames']=len(sample)
    gradient_ref=None
    # Strict gradient screen also required for normal first qualification.
    h,w=sample.shape[1:3];x=torch.linspace(.12,.78,w)[None,:].expand(h,w);y=torch.linspace(.12,.78,h)[:,None].expand(h,w)
    gradient=torch.stack((x,y,(x+y)*.5),-1)[None].contiguous()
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
            if gradient is not None:gradient_ref,_=control.render(gradient)
        finally:control.close()
    for choice in choices:
        try:
            mark('Reference portable: '+choice)
            s=Session(upstream,model,vae,geom,choice,device)
            _,warm_detail=s.render(sample)
            cap=Samples(vae,(0,len(sample)*warm_detail['tiles_per_frame']-1))
            tick=time.perf_counter();ref,detail=s.render(sample,capture=cap);base=time.perf_counter()-tick
            # Capture incurs two tile copies; measure a normal control separately.
            tick=time.perf_counter();ref,detail=s.render(sample);base=time.perf_counter()-tick
            if original_ref is not None and choice!=CHOICES[-1]:
                metrics=difference(original_ref,ref,advanced=advanced)
                real_ok=quality_ok(metrics); speed_ok=base<=original_wall/(1+MIN_GAIN)
                trial_row=dict(label='reference candidate '+choice,status='real frames measured',wall_s=base,quality=metrics,real_quality_pass=real_ok,speed_pass=speed_ok,detail=detail)
                record(trial_row)
                gradient_metrics=None
                if real_ok and speed_ok:
                    g,_=s.render(gradient);gradient_metrics=difference(gradient_ref,g,advanced=advanced,gradient=True)
                gradient_ok=gradient_metrics is not None and quality_ok(gradient_metrics,gradient=True)
                trial_row.update(status='complete',accepted=real_ok and speed_ok and gradient_ok,gradient_quality=gradient_metrics,gradient_pass=gradient_ok);atomic_json(report_path,row)
                if not (real_ok and speed_ok and gradient_ok):raise RuntimeError('Compiled quantized route did not clear reference speed/quality gate')
            if gradient is not None and (original_ref is None or choice==CHOICES[-1]):
                g,_=s.render(gradient)
                if gradient_ref is None:gradient_ref=g
                elif not quality_ok(difference(gradient_ref,g,advanced=advanced,gradient=True),gradient=True):raise RuntimeError('Compiled route failed smooth-gradient quality screen')
            record(dict(label='reference',status='complete',wall_s=base,detail=detail));break
        except Exception as e:
            if s:s.close();s=None
            if not recoverable(e) or job['preference']!=ATTENTION[0]:raise
            record(dict(label=choice,status='unavailable',reason=str(e)[:600]));cleanup()
    if s is None:publish('rejected',reason='No optimized reference route');runtime_stack.close();return None,row
    best=base
    if original_ref is not None:ref=original_ref
    baseline=original_wall if original_wall is not None else base
    prior_checkpoints=[]
    def checkpoint_incumbent(wall):
        # Persist a fully screened cumulative route before attempting another risky build.
        # Never replace an earlier complete profile with an incomplete benchmark.
        if wall>baseline/(1+FINAL_GAIN):return
        if previous_accepted is not None and wall>=previous_accepted.get('selected_wall_s',float('inf')):return
        config=s.config();engines={phase:stamp(path_for(phase,variant)) for phase,variant in s.variants.items()}
        candidate=dict(row,status='accepted',advanced_complete=False,qualification_finished=False,checkpoint=True,selected=config,baseline_wall_s=baseline,selected_wall_s=wall,runtime=runtime_spec,runtime_version=str(trt.__version__) if trt else None,engines=engines)
        prior_checkpoints.append(copy.deepcopy(candidate))
        atomic_json(profile_path,candidate)
    checkpoint_incumbent(best)
    def trial(label,enable,rollback,optional=False):
        nonlocal best
        if optional and time_left()<90:
            record(dict(label=label,status='skipped',reason='qualification time budget reserve'));return False
        mark('Qualifying '+label)
        try:
            enable()
            s.render(sample)
            tick=time.perf_counter();out,detail=s.render(sample);wall=time.perf_counter()-tick
            metrics=difference(ref,out,advanced=advanced);real_ok=quality_ok(metrics);speed_ok=wall<=best/(1+MIN_GAIN)
            trial_row=dict(label=label,status='real frames measured',wall_s=wall,quality=metrics,real_quality_pass=real_ok,speed_pass=speed_ok,incumbent_wall_s=best,incremental_speedup=best/max(wall,1e-9),candidate_config=s.config(),detail=detail)
            record(trial_row)
            gradient_metrics=None
            if real_ok and speed_ok and gradient_ref is not None:
                g,_=s.render(gradient);gradient_metrics=difference(gradient_ref,g,advanced=advanced,gradient=True)
            gradient_ok=gradient_metrics is not None and quality_ok(gradient_metrics,gradient=True)
            accepted=real_ok and speed_ok and gradient_ok
            trial_row.update(status='complete',accepted=accepted,gradient_quality=gradient_metrics,gradient_pass=gradient_ok);atomic_json(report_path,row)
            if accepted:
                best=wall;checkpoint_incumbent(best);return True
        except Exception as e:
            if not recoverable(e):raise
            record(dict(label=label,status='rejected',reason=f'{type(e).__name__}: {e}'[:1000]))
        rollback();cleanup()
        # Recovery before testing another route. Do not pretend failed GPU kernels left state sound.
        recovered,_=s.render(sample[:1]);
        if not quality_ok(difference(ref[:1],recovered)):raise RuntimeError('Recovery failed against reference')
        return False
    # Prefer the exact previously qualified runtime; fall back to runtime probe.
    migrated=False
    prior=None
    if job.get('legacy_cache'):
        try:
            old=Path(job['legacy_cache']);prior=json.loads((old/'profile.json').read_text())
            if prior.get('identity')!=job.get('legacy_key') or prior.get('status')!='accepted' or not isinstance(prior.get('selected'),dict):prior=None
        except (OSError,ValueError,TypeError):prior=None
    try:
        row['runtime_environment']=runtime_environment(torch.version.cuda)
        mark('Preparing independent TensorRT VAE runtime')
        if prior is not None and prior.get('runtime'):
            try:get_runtime(prior['runtime'])
            except Exception as e:
                if not recoverable(e):raise
                record(dict(label='Prior TensorRT runtime',status='unavailable',reason=str(e)[:600]))
        get_runtime();row['onnx_version']=str(onnx_ready(user,job['allow_downloads'],v.interrupt,stage));record(dict(label='TensorRT runtime/ONNX',status='ready',runtime=runtime_spec,runtime_version=str(trt.__version__),onnx_version=row['onnx_version'],environment=row['runtime_environment']))
    except Exception as e:
        if not recoverable(e):raise
        record(dict(label='TensorRT runtime/ONNX',status='unavailable',reason=str(e)[:1000]));trt=None
    if prior is not None and trt is not None and prior.get('runtime')==runtime_spec and prior.get('runtime_version')==str(trt.__version__):
        c=prior['selected'];oldlabel=s.label
        if c.get('choice')==s.base.choice and c.get('rectangle')==s.base.rectangle and c.get('group')==s.base.group and not c.get('graph') and not c.get('int8'):
            def restore_prior():
                if c['staging']:
                    reason=staging_reason(s.base,vae,geom,job['hardware'])
                    if reason:raise RuntimeError(reason)
                if c['attention']!=s.label:s.set_attention(c['attention'])
                for phase,variant in c['variants'].items():
                    path=path_for(phase,variant)
                    if not path.exists() and not seed_engine(phase,variant,path):raise RuntimeError('Prior engine unavailable: '+phase)
                    install_engine(s,phase,variant)
                s.staging=c['staging'];s.async_download=bool(c.get('async_download',False))
            def undo_prior():
                for e in s.engines.values():e.close()
                s.engines.clear();s.variants.clear();s.staging=False;s.async_download=False
                if s.label!=oldlabel:s.set_attention(oldlabel)
            migrated=trial('Requalify exact prior incumbent',restore_prior,undo_prior)
    row['legacy_incumbent_requalified']=migrated
    if not migrated:
        try:reason=staging_reason(s.base,vae,geom,job['hardware'])
        except Exception as e:reason=str(e)
        if reason:record(dict(label='GPU staging',status='skipped',reason=reason))
        else:trial('GPU staging',lambda:setattr(s,'staging',True),lambda:setattr(s,'staging',False))
    def vae_candidate(phase,variant):
        if time_left()<120:
            record(dict(label=phase+' '+variant,status='skipped',reason='qualification time budget reserve'));return False
        prev=s.engines.get(phase);prev_variant=s.variants.get(phase)
        def enable():
            path=path_for(phase,variant)
            seeded=seed_engine(phase,variant,path)
            if seeded:
                try:install_engine(s,phase,variant);return
                except Exception as e:
                    if not recoverable(e):raise
                    path.unlink(missing_ok=True)
                    record(dict(label='Legacy engine '+phase+' '+variant,status='unavailable',reason=str(e)[:400]))
            if not path.exists():
                mark('Building TensorRT '+phase+' '+variant)
                details={}
                try:build(trt,logger,vae,device,phase,s.tile(),cap.samples[phase][0],path,job['identity'],variant,extra_samples=cap.samples[phase][1:],diagnostics=details)
                except Exception as exc:
                    import traceback
                    details['build_error']=f'{type(exc).__name__}: {exc}'[:600]
                    details['build_traceback']=traceback.format_exc()[-6000:]
                    raise
                finally:record(dict(label='VAE export '+phase+' '+variant,status='diagnostic',details=details))
            e=install_engine(s,phase,variant)
            if 'fp8-local' in variant:
                from .sm8_decoder import inspect_fp8
                record(dict(label='FP8 engine inspection '+variant,status='diagnostic',details=inspect_fp8(trt,e)))
        def rollback():
            cur=s.engines.pop(phase,None)
            if cur is not None and cur is not prev:cur.close()
            if prev is not None:s.engines[phase]=prev;s.variants[phase]=prev_variant
            else:s.variants.pop(phase,None)
        accepted=trial('TensorRT '+phase+' '+variant,enable,rollback,optional=True)
        if accepted and prev is not None:prev.close()
        return accepted
    if trt is not None:
        candidates=[('decode','safe-attention'),('encode','full')]
        candidates.append(('decode','safe-fp32-attention'))
        candidates += [('decode','reference-dtype'),('encode','reference-dtype')]
        candidates += [('decode','safe-block-norm'),('encode','safe-block-norm')]
        for phase,variant in candidates:
            if phase in s.engines:
                record(dict(label=phase+' '+variant,status='skipped',reason='Qualified incumbent phase retained'));continue
            if variant=='reference-dtype' and getattr(vae,'vae_dtype',None)==torch.float16:
                record(dict(label=phase+' '+variant,status='skipped',reason='Reference VAE already FP16; redundant with full half route'));continue
            vae_candidate(phase,variant)
    if not migrated and s.base.adapter is not None and job['preference']==ATTENTION[0]:
        for label in ('Sage2','Comfy Kitchen INT8','SDPA'):
            if label==s.label:continue
            old=s.label
            trial('Attention '+label,lambda label=label:s.set_attention(label),lambda old=old:s.set_attention(old),optional=True)
    if quantized:
        record(dict(label='Native INT8 FFN',status='skipped',reason='Preserve upstream quantized kernels; no secondary quantization'))
    elif not pilot.dynamic_patcher(s.base.model.patcher):
        trial('Native INT8 FFN',lambda:s.configure_transformer(True,False),lambda:s.configure_transformer(False,False),optional=True)
    # Advanced frontier only on a genuine eligible device, after the working route
    # is checkpointed. No broad attention or download sweep on a migrated incumbent.
    cc=tuple(job['hardware'].get('compute_capability',()))
    if trt is not None and cc in ((8,0),(8,6),(8,7),(8,9)):
        if 'decode' in s.engines:
            pca_ok=vae_candidate('decode','pca-local')
            if not pca_ok:
                result=next((t for t in reversed(row['trials']) if t.get('label')=='TensorRT decode pca-local' and t.get('status')=='complete'),{})
                if result.get('speed_pass') and (not result.get('real_quality_pass') or not result.get('gradient_pass')):
                    if time_left()>360:vae_candidate('decode','pca-local-light')
                    else:record(dict(label='decode pca-local-light',status='skipped',reason='Reserve remaining time for FP8/graph'))
            if fp8_eligible(job['hardware']) and job.get('allow_fp8',True):
                vae_candidate('decode',fp8_variant(s.variants.get('decode')))
            else:record(dict(label='FP8 decoder',status='skipped',reason='High precision requested' if not job.get('allow_fp8',True) else 'No native FP8 compute on this SM8.x architecture'))
        else:record(dict(label='Local PCA / FP8 decoder',status='skipped',reason='No qualified full-rank decoder incumbent'))
    elif trt is not None and not quantized and not migrated:
        try:
            from . import universal_decoder as ud
            ud.load(job['identity'])
        except Exception as e:record(dict(label='decode pca',status='unavailable',reason=str(e)[:400]))
        else:vae_candidate('decode','pca')
    if cc in ((8,0),(8,6),(8,7),(8,9)):
        if set(s.engines)!={'encode','decode'}:record(dict(label='CUDA graph transformer',status='skipped',reason='Both independent VAE engines required'))
        elif pilot.dynamic_patcher(s.base.model.patcher):record(dict(label='CUDA graph transformer',status='skipped',reason='Managed dynamic residency cannot safely retain graph pointers'))
        else:
            q=s.int8
            trial('CUDA graph transformer (preserve upstream kernels)',lambda:s.configure_transformer(q,True),lambda:s.configure_transformer(q,False),optional=True)
    elif not quantized and not pilot.dynamic_patcher(s.base.model.patcher) and set(s.engines)=={'encode','decode'}:
        q=s.int8
        trial('CUDA graph transformer',lambda:s.configure_transformer(q,True),lambda:s.configure_transformer(q,False),optional=True)
    # Final matched, warmed end-to-end comparison after all selected components.
    mark('Final compounded speed and output check')
    s.render(sample)
    tick=time.perf_counter();out,detail=s.render(sample);final=time.perf_counter()-tick
    metrics=difference(ref,out,advanced=advanced);baseline=original_wall if original_wall is not None else base
    real_ok=quality_ok(metrics);speed_ok=final<=baseline/(1+FINAL_GAIN)
    final_row=dict(label='final combined',status='real frames measured',wall_s=final,quality=metrics,real_quality_pass=real_ok,speed_pass=speed_ok,candidate_config=s.config(),detail=detail)
    record(final_row)
    gradient_metrics=None
    if gradient_ref is not None:
        g,_=s.render(gradient);gradient_metrics=difference(gradient_ref,g,advanced=advanced,gradient=True)
    gradient_ok=gradient_metrics is not None and quality_ok(gradient_metrics,gradient=True)
    good=real_ok and speed_ok and gradient_ok
    final_row.update(status='complete',accepted=good,gradient_quality=gradient_metrics,gradient_pass=gradient_ok);atomic_json(report_path,row)
    if not good:
        # Do not retry the exact configuration that failed final numerical validation.
        if not quality_ok(metrics) or (gradient_metrics is not None and not quality_ok(gradient_metrics,gradient=True)):
            candidates=[c for c in prior_checkpoints if c['selected']!=s.config()]
            if previous_accepted is not None and previous_accepted.get('selected')!=s.config():candidates.insert(0,previous_accepted)
            previous_accepted=candidates[-1] if candidates else None
            if previous_accepted is None:profile_path.unlink(missing_ok=True)
            else:atomic_json(profile_path,previous_accepted)
        # A failed final combined check must not overwrite an earlier qualified checkpoint.
        try:
            incumbent=json.loads(profile_path.read_text());
            if incumbent.get('identity')==job['key'] and incumbent.get('status')=='accepted':previous_accepted=incumbent
        except (OSError,ValueError):pass
        publish('rejected',baseline_wall_s=baseline,selected_wall_s=final,reason='Combined profile did not clear 10% speed and active quality/sanity gate');s.close();runtime_stack.close();return None,row
    if advanced and s.staging and time_left()>30:
        s.profile_gpu=True
        try:
            _,profiled=s.render(sample)
            record(dict(label='Selected route CUDA event breakdown',status='complete',detail=profiled))
        except Exception as e:
            if not recoverable(e):raise
            record(dict(label='Selected route CUDA event breakdown',status='unavailable',reason=str(e)[:600]));s.profile_gpu=False
    row['qualification_finished']=True
    row['frontier_complete']=not any(t.get('reason') in ('qualification time budget reserve','Reserve remaining time for FP8/graph') or (t.get('label')=='TensorRT runtime/ONNX' and t.get('status')=='unavailable') for t in row['trials'])
    row['advanced_complete']=advanced and row['frontier_complete']
    row['qualification_elapsed_s']=time.monotonic()-started
    s.runtime_stack=runtime_stack
    config=s.config();engines={phase:stamp(path_for(phase,variant)) for phase,variant in s.variants.items()}
    publish('accepted',selected=config,baseline_wall_s=baseline,selected_wall_s=final,runtime=runtime_spec,runtime_version=str(trt.__version__) if trt else None,engines=engines)
    stage(f'SM8.x qualified {baseline/final:.2f}x matched renderer speed: {config}')
    return s,row
