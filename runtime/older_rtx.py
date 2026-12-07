"""Parent-side SM8.x routing, exact cache identity and isolated worker lifecycle."""
import hashlib, inspect, json, os, platform, sys, tempfile, time, shutil, subprocess, importlib.metadata
from pathlib import Path
import torch
from . import production as prod, video as v, hardware
from .rtx_portable_profile import eligible

CODE=('older_rtx.py','older_rtx_worker.py','older_rtx_profile.py','sm8_quality.py','older_rtx_runtime.py','older_rtx_vae.py','older_rtx_transformer.py','rtx_portable_spatial.py','rtx_portable_profile.py','portable_preview.py','portable_pilot.py','unified_video.py','portable_choice_cache.py','transformer_accel.py','decoder_rtx.py','standalone.py','execution.py','engine.py','rtx_worker.py','sm8_decoder.py','fp8_vae.py','consolidation.py','runtime_data/strong_vae_assignments.json')

def make_key(ident,geom,hw,preference,allowed,extra=None):
    here=Path(__file__).parent
    package_versions={}
    for n in ('comfy-kitchen','sageattention','torch','triton','onnx','tensorrt','tensorrt-rtx','tensorrt-rtx-cu12-bindings','tensorrt-rtx-cu13-bindings'):
        try:package_versions[n]=importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:package_versions[n]=None
    inputs=dict(schema=4,identity=ident,geometry=geom,hardware=hw,preference=preference,allow_downloads=allowed,packages=package_versions,platform=platform.platform(),extra=extra or {},code=prod.report_only_identity(here,{n:hashlib.sha256((here/n).read_bytes()).hexdigest() for n in CODE},"sm8"))
    return hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest(),inputs

def legacy_key(inputs):
    # Exact alpha11a key only; no fuzzy geometry or model matching.
    try:
        code=json.loads((Path(__file__).parent/'runtime_data/alpha11a_sm8_legacy_code.json').read_text())
        old=dict(inputs,schema=3,code=code,extra={k:v for k,v in inputs.get('extra',{}).items() if k not in ('__sm8_fp16_only__','__sm8_unrestricted__')})
        return hashlib.sha256(json.dumps(old,sort_keys=True).encode()).hexdigest()
    except (OSError,ValueError,TypeError):return None


def alpha12_key(inputs):
    try:
        code=json.loads((Path(__file__).parent/'runtime_data/alpha12_sm8_legacy_code.json').read_text())
        return hashlib.sha256(json.dumps(dict(inputs,code=code,extra={k:v for k,v in inputs.get('extra',{}).items() if k!='__sm8_unrestricted__'}),sort_keys=True).encode()).hexdigest()
    except (OSError,ValueError,TypeError):return None


def alpha12c_key(inputs):
    try:
        code=json.loads((Path(__file__).parent/'runtime_data/alpha12c_sm8_legacy_code.json').read_text())
        return hashlib.sha256(json.dumps(dict(inputs,code=code,extra={k:v for k,v in inputs.get('extra',{}).items() if k!='__sm8_unrestricted__'}),sort_keys=True).encode()).hexdigest()
    except (OSError,ValueError,TypeError):return None


def alpha12f_key(inputs):
    try:
        code=json.loads((Path(__file__).parent/'runtime_data/alpha12f_sm8_legacy_code.json').read_text())
        old=dict(inputs,code=code,extra={k:v for k,v in inputs.get('extra',{}).items() if k!='__sm8_unrestricted__'})
        return hashlib.sha256(json.dumps(old,sort_keys=True).encode()).hexdigest()
    except (OSError,ValueError,TypeError):return None


def v021_key(inputs):
    try:
        code=json.loads((Path(__file__).parent/'runtime_data/v021_sm8_legacy_code.json').read_text())
        return hashlib.sha256(json.dumps(dict(inputs,code=code),sort_keys=True).encode()).hexdigest()
    except (OSError,ValueError,TypeError):return None


def prior_key(inputs,cache):
    for previous in (v021_key(inputs),alpha12f_key(inputs),alpha12c_key(inputs),alpha12_key(inputs),legacy_key(inputs)):
        if not previous:continue
        try:
            prior=json.loads((cache.parent/previous/'profile.json').read_text())
            from .sm8_quality import POLICY,PREVIOUS_POLICY,policy
            allowed=(POLICY,PREVIOUS_POLICY,policy(True)) if inputs.get('extra',{}).get('__sm8_unrestricted__') else (POLICY,PREVIOUS_POLICY)
            if prior.get('identity')==previous and prior.get('status')=='accepted' and prior.get('quality_policy') in allowed:return previous
        except (OSError,ValueError,TypeError):pass
    return None


def recover_legacy(cache,old_key,key,unrestricted=False):
    """Exact prior incumbent migration after early worker failure.
    Original cache remains immutable. No unqualified engine or graph is promoted.
    """
    if not old_key:return None
    old=cache.parent/old_key
    try:
        prior=json.loads((old/'profile.json').read_text())
        c=prior['selected']
        if prior.get('identity')!=old_key or prior.get('status')!='accepted':return None
        from .sm8_quality import POLICY,PREVIOUS_POLICY,policy
        if prior.get('quality_policy') not in (POLICY,PREVIOUS_POLICY):return None
        engines={}
        for phase,variant in c['variants'].items():
            if phase not in ('encode','decode') or variant not in ('safe-attention','full','safe-fp32-attention','reference-dtype','safe-block-norm','pca','pca-local','pca-local-light','fp8-local','pca-fp8-local','pca-light-fp8-local'):return None
            src=old/f'{phase}-{variant}.engine';dest=cache/src.name
            if prod.stamp(src)!=prior['engines'][phase]:return None
            tmp=dest.with_suffix('.legacy-recovery-tmp')
            try:
                shutil.copy2(src,tmp);tmp.replace(dest)
            finally:tmp.unlink(missing_ok=True)
            engines[phase]=prod.stamp(dest)
        row=dict(prior,identity=key,engines=engines,quality_policy=policy(unrestricted),advanced_complete=False,qualification_finished=False,frontier_complete=False,checkpoint=True,legacy_recovery_from=old_key)
        prod.atomic_json(cache/'profile.json',row)
        return row
    except (OSError,ValueError,TypeError,KeyError):return None


def direct_loaders(prompt,uid,model,vae_checkpoint):
    try:
        p=prompt[str(uid)]['inputs'];ml=p['model'];vl=p['vae'];m=prompt[str(ml[0])];vv=prompt[str(vl[0])]
        return ml[1]==vl[1]==0 and m['class_type']=='LVKandinskySRModel' and vv['class_type']=='VAELoader' and m['inputs']['transformer']==model.name and m['inputs']['precision']==str(model.precision) and vv['inputs']['vae_name']==vae_checkpoint
    except (KeyError,TypeError,IndexError,AttributeError):return False

class Worker(prod.Worker):
    def __init__(self,user,job,frames,progress,report_path):
        self.output_hw=tuple(job['geometry']['output_hw']);self.tile_count=64
        parent=Path(user)/'kandinsky_production_jobs';parent.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(prefix='sm8-',dir=parent);self.root=Path(self.temp.name)
        self.proc=None;self.index=0;self.mapped=True;self.bounded_transport=True;self.report_path=report_path
        try:
            if self.report_path is None:
                scratch=self.root/'output';scratch.mkdir()
                job=dict(job,output=str(scratch.resolve()))
            # Same representative qualification sample with or without diagnostics.
            n=min(len(frames),4)
            idx=[round(i*(len(frames)-1)/max(n-1,1)) for i in range(n)]
            job=dict(job,qualification_indices=idx,first_batch_frames=len(frames))
            prod.atomic_json(self.root/'job.json',job)
            torch.save(frames[idx].detach().cpu().contiguous(),self.root/'qualification.pt')
            env=prod._isolated_env()
            self.log=(self.root/'worker.log').open('wb')
            self.proc=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).with_name('older_rtx_worker.py')),str(self.root),str(prod.IDLE)],stdin=subprocess.PIPE,stdout=self.log,stderr=subprocess.STDOUT,env=env)
            start=time.monotonic();next_status=0
            while not (self.root/'ready.json').is_file():
                v.interrupt();now=time.monotonic()
                if self.proc.poll() is not None:raise RuntimeError('SM8.x worker failed: '+self.tail())
                if now-start>(180 if job.get('reuse_only') else 1800):raise TimeoutError('SM8.x qualification exceeded 30 minutes; falling back before video delivery')
                if now>=next_status:
                    next_status=now+15;msg=self.startup_stage()
                    v.log(f'SM8.x setup {now-start:.0f}s: {msg}')
                    if hasattr(progress,'startup_status'):progress.startup_status(msg,now-start)
                time.sleep(.2)
            self.ready=json.loads((self.root/'ready.json').read_text());self.save_report()
            if self.ready.get('status')!='accepted':raise RuntimeError('SM8.x profile rejected: '+str(self.ready.get('reason')))
            v.log('SM8.x selected '+str(self.ready['selected'])+'; reused='+str(self.ready['reused']))
        except BaseException:
            self.close();raise
    def tail(self):
        try:
            with (self.root/'worker.log').open('rb') as f:
                f.seek(max(0,(self.root/'worker.log').stat().st_size-5000));return f.read().decode(errors='replace')
        except OSError:return 'No worker log'
    def save_report(self):
        if self.report_path is None:return
        try:
            if (self.root/'qualification.json').is_file():shutil.copyfile(self.root/'qualification.json',self.report_path)
        except OSError as e:v.log('SM8.x qualification report copy failed: '+str(e))
    def close(self,log_path=None):
        # Kill on timeout rather than let a hung engine build hold GPU memory.
        self.save_report()
        if log_path is None and self.report_path is not None:
            # Same path used by production.close_active, including rejected worker attempts.
            run=self.report_path.name.removesuffix('-sm8-profile.json')
            log_path=self.report_path.parent/('.'+run+'-worker.log')
        super().close(log_path)


def prepare(state,model,vae,image,geom,acceleration,preference,checkpoint,prompt,uid,progress):
    def note(message):
        v.log(message)
        if state.get('report_root') is not None:
            state.setdefault('setup_log',[]).append(message)
            from .production_diagnostics import decision
            decision(state,message)
    if not eligible(state.get('hardware',{})):return None
    if state['hardware'].get('vram_bytes',0)<8*1024**3:
        note('SM8.x isolated profile needs at least 8 GiB VRAM; using portable');return None
    if len(image)<2:
        note('SM8.x qualification requires at least two frames; using portable');return None
    if not direct_loaders(prompt,uid,model,checkpoint):
        note('SM8.x isolated route needs direct LVNodes model and built-in VAE loaders; using portable');return None
    quantized=prod.is_upstream_quantized(model,model.patcher)
    note(f'SM8.x eligible: checkpoint={model.name}, precision={model.precision}, upstream_quantized={quantized}, Python={platform.python_version()}, PyTorch={torch.__version__}, CUDA={torch.version.cuda}')
    if quantized:note('SM8.x preserving upstream quantized linear kernels; independent VAE qualification enabled')
    import folder_paths,comfy.model_management as mm
    user=prod.user_dir(folder_paths);device=torch.device(model.patcher.load_device)
    ident=prod.identity(model,vae,checkpoint,state['upstream'],folder_paths)
    # Exact installed sibling implementation, rather than model name alone.
    source_root=Path(ident['upstream_node']['path']).parent
    extras={p.name:prod.stamp(p) for p in source_root.glob('*.py')}
    allowed=acceleration in (hardware.DOWNLOAD,hardware.LEGACY_DOWNLOAD)
    allow_fp8=bool(state.get('sm8_allow_fp8',True))
    if not allow_fp8:extras['__sm8_fp16_only__']=True
    unrestricted=bool(state.get('sm8_unrestricted',False))
    if unrestricted:extras['__sm8_unrestricted__']=True
    key,inputs=make_key(ident,geom,state['hardware'],preference,allowed,extras)
    note('SM8.x cache identity schema=4 key='+key+'; trusted downloads='+str(allowed))
    cache=user/'kandinsky_sm8_profiles'/key;cache.mkdir(parents=True,exist_ok=True)
    profile=cache/'profile.json';failure=cache/'worker_failure.json'
    advanced=bool(state.get('advanced_benchmark',False))
    other_extras=dict(extras)
    if unrestricted:other_extras.pop('__sm8_unrestricted__',None)
    else:other_extras['__sm8_unrestricted__']=True
    donor_key,_=make_key(ident,geom,state['hardware'],preference,allowed,other_extras)
    for path in (failure,profile):
        try:row=json.loads(path.read_text())
        except (OSError,ValueError):continue
        if row.get('identity')!=key:continue
        if row.get('status') in ('rejected','worker_failed'):
            if advanced or unrestricted:continue
            note('SM8.x cached rejection: '+str(row.get('reason'))[:600]+'; using portable');return None
        if path==profile and row.get('status')=='accepted':
            try:
                for phase,variant in row['selected']['variants'].items():
                    engine=cache/f'{phase}-{variant}.engine'
                    if engine.parent!=cache or prod.stamp(engine)!=row['engines'][phase]:raise RuntimeError('Engine stamp mismatch')
            except (OSError,RuntimeError,KeyError,ValueError):
                v.log('SM8.x cached engine changed; requalifying')
                profile.unlink(missing_ok=True)
                for engine in cache.glob('*.engine'):engine.unlink(missing_ok=True)
    root=state.get('report_root')
    report=root/f'production-{state["run_id"]}-sm8-profile.json' if root is not None else None
    old_key=prior_key(inputs,cache)
    if old_key and not profile.exists() and not unrestricted:
        migrated=recover_legacy(cache,old_key,key,False)
        if migrated:note('SM8.x migrated exact prior guarded engines; requalifying new speed policy')
    job=dict(key=key,unrestricted=unrestricted,engine_donor_cache=str(cache.parent/donor_key),engine_donor_key=donor_key,allow_fp8=allow_fp8,legacy_cache=str(cache.parent/old_key) if old_key else None,legacy_key=old_key,identity=ident,advanced=advanced,upstream_quantized=quantized,geometry=geom,hardware=state['hardware'],preference=preference,allow_downloads=allowed,cache=str(cache.resolve()),user=str(user.resolve()),output=str(Path(folder_paths.get_output_directory()).resolve()),models_dir=str(Path(folder_paths.models_dir).resolve()),device=str(device),model_name=model.name,precision=str(model.precision),vae_name=checkpoint,python_paths=[str(Path(inspect.getfile(folder_paths)).resolve().parent)])
    if unrestricted:
        gkey,ginputs=make_key(ident,geom,state['hardware'],preference,allowed,other_extras)
        gcache=cache.parent/gkey;gcache.mkdir(parents=True,exist_ok=True)
        gold=prior_key(ginputs,gcache)
        if gold and not (gcache/'profile.json').exists():recover_legacy(gcache,gold,gkey,False)
        guard=dict(job,key=gkey,cache=str(gcache.resolve()),unrestricted=False,legacy_cache=str(cache.parent/gold) if gold else None,legacy_key=gold,engine_donor_cache=None,engine_donor_key=None)
        job['guard_job']=guard
    state['sm8_failure_path']=failure;state['sm8_key']=key
    try:
        prod.unload_managed(mm,model,vae,device,v.sync,require_clear=True)
        worker=Worker(user,job,image,progress,report)
        failure.unlink(missing_ok=True)
        return worker
    except Exception as e:
        if v.cancellation(e) or isinstance(e,prod.RestoreFailure):raise
        if unrestricted:
            guard=job['guard_job'];gprofile=Path(guard['cache'])/'profile.json'
            try:
                incumbent=json.loads(gprofile.read_text())
                if incumbent.get('identity')!=guard['key'] or incumbent.get('status')!='accepted':raise RuntimeError('No validated guarded fallback')
                note('Unrestricted qualification failed; recovering guarded route: '+str(e)[-400:])
                if report is not None and report.is_file():
                    shutil.copyfile(report,report.with_name(report.name.replace('-sm8-profile','-unrestricted-attempt')))
                worker=Worker(user,dict(guard,advanced=False,reuse_only=True),image,progress,report)
                # Save a completed safe fallback for ordinary future ON runs;
                # Advanced may explicitly retry the interrupted frontier.
                try:
                    incumbent.update(qualification_finished=True,frontier_complete=False,advanced_complete=False)
                    prod.atomic_json(gprofile,incumbent)
                    migrated=recover_legacy(cache,guard['key'],key,True)
                    if migrated:
                        token=hashlib.sha256(json.dumps({k:incumbent.get(k) for k in ('identity','selected','engines','runtime','runtime_version','quality_policy')},sort_keys=True).encode()).hexdigest()
                        migrated.update(guard_token=token,guarded_floor=True,guarded_fallback=True,qualification_finished=True,frontier_complete=False,advanced_complete=False,minimum_incremental_gain=0.,minimum_final_gain=0.,unrestricted_failure=str(e)[-1000:])
                        prod.atomic_json(profile,migrated)
                    (gprofile.parent/'worker_failure.json').unlink(missing_ok=True)
                except (OSError,ValueError,TypeError,KeyError):pass
                failure.unlink(missing_ok=True);return worker
            except Exception as retry:
                if v.cancellation(retry) or isinstance(retry,prod.RestoreFailure):raise
                note('Guarded recovery unavailable: '+str(retry)[-500:]);return None
        # A disposable benchmark worker can time out or crash after screening a useful route.
        # Restart exactly once from its accepted checkpoint; do not rerun experimental trials.
        try:incumbent=json.loads(profile.read_text())
        except (OSError,ValueError):incumbent={}
        if incumbent.get('identity')!=key or incumbent.get('status')!='accepted':
            incumbent=recover_legacy(cache,old_key,key,unrestricted) or {}
        if incumbent.get('identity')==key and incumbent.get('status')=='accepted':
            note('SM8.x qualification interrupted; trying saved validated incumbent once: '+str(e)[-400:])
            if report is not None and report.is_file():
                try:
                    interrupted=json.loads(report.read_text());interrupted['parent_failure']=str(e)[-2000:]
                    prod.atomic_json(report.with_name(report.name.replace('-sm8-profile','-advanced-attempt')),interrupted)
                except (OSError,ValueError):pass
            try:
                worker=Worker(user,dict(job,advanced=False,reuse_only=True),image,progress,report)
                # A failed frontier should not repeat a 30-minute setup every normal job.
                saved=json.loads(profile.read_text());saved.update(qualification_finished=True,frontier_complete=False,advanced_complete=False);prod.atomic_json(profile,saved)
                failure.unlink(missing_ok=True)
                return worker
            except Exception as retry:
                if v.cancellation(retry) or isinstance(retry,prod.RestoreFailure):raise
                note('Saved incumbent unavailable: '+str(retry)[-500:])
        record_failure(state,e)
        note('SM8.x isolated setup unavailable; portable fallback: '+str(e)[-1000:]);return None


def record_failure(state,exc):
    path=state.get('sm8_failure_path')
    # Low free memory and transient external GPU usage are not permanent evidence.
    if state.get('advanced_benchmark'):return # an optional benchmark failure must not poison the normal profile
    if any(s in str(exc).lower() for s in ('out of memory','insufficient','headroom','weights not verified clear','memory allocation')):return
    if path is not None:
        try:prod.atomic_json(path,dict(identity=state['sm8_key'],status='worker_failed',reason=str(exc)[-2000:]))
        except OSError:pass
