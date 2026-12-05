"""Parent-side SM8.x routing, exact cache identity and isolated worker lifecycle."""
import hashlib, inspect, json, os, platform, sys, tempfile, time, shutil, subprocess, importlib.metadata
from pathlib import Path
import torch
from . import production as prod, video as v, hardware
from .rtx_portable_profile import eligible

CODE=('older_rtx.py','older_rtx_worker.py','older_rtx_profile.py','older_rtx_runtime.py','older_rtx_vae.py','older_rtx_transformer.py','rtx_portable_spatial.py','rtx_portable_profile.py','portable_preview.py','portable_pilot.py','unified_video.py','portable_choice_cache.py','transformer_accel.py')

def make_key(ident,geom,hw,preference,allowed,extra=None):
    here=Path(__file__).parent
    package_versions={}
    for n in ('comfy-kitchen','sageattention','torch','triton','onnx','tensorrt','tensorrt-rtx','tensorrt-rtx-cu12-bindings','tensorrt-rtx-cu13-bindings'):
        try:package_versions[n]=importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:package_versions[n]=None
    inputs=dict(schema=2,identity=ident,geometry=geom,hardware=hw,preference=preference,allow_downloads=allowed,packages=package_versions,platform=platform.platform(),extra=extra or {},code=prod.report_only_identity(here,{n:hashlib.sha256((here/n).read_bytes()).hexdigest() for n in CODE},"sm8"))
    return hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest(),inputs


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
            prod.atomic_json(self.root/'job.json',job)
            torch.save(frames[:2].detach().cpu().contiguous(),self.root/'qualification.pt')
            env=prod._isolated_env()
            self.log=(self.root/'worker.log').open('wb')
            self.proc=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).with_name('older_rtx_worker.py')),str(self.root),str(prod.IDLE)],stdin=subprocess.PIPE,stdout=self.log,stderr=subprocess.STDOUT,env=env)
            start=time.monotonic();next_status=0
            while not (self.root/'ready.json').is_file():
                v.interrupt();now=time.monotonic()
                if self.proc.poll() is not None:raise RuntimeError('SM8.x worker failed: '+self.tail())
                if now-start>1800:raise TimeoutError('SM8.x qualification exceeded 30 minutes')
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
    key,inputs=make_key(ident,geom,state['hardware'],preference,allowed,extras)
    note('SM8.x cache identity schema=2 key='+key+'; trusted downloads='+str(allowed))
    cache=user/'kandinsky_sm8_profiles'/key;cache.mkdir(parents=True,exist_ok=True)
    profile=cache/'profile.json';failure=cache/'worker_failure.json'
    for path in (failure,profile):
        try:row=json.loads(path.read_text())
        except (OSError,ValueError):continue
        if row.get('identity')!=key:continue
        if row.get('status') in ('rejected','worker_failed'):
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
    job=dict(key=key,identity=ident,upstream_quantized=quantized,geometry=geom,hardware=state['hardware'],preference=preference,allow_downloads=allowed,cache=str(cache.resolve()),user=str(user.resolve()),output=str(Path(folder_paths.get_output_directory()).resolve()),models_dir=str(Path(folder_paths.models_dir).resolve()),device=str(device),model_name=model.name,precision=str(model.precision),vae_name=checkpoint,python_paths=[str(Path(inspect.getfile(folder_paths)).resolve().parent)])
    state['sm8_failure_path']=failure;state['sm8_key']=key
    try:
        prod.unload_managed(mm,model,vae,device,v.sync,require_clear=True)
        return Worker(user,job,image,progress,report)
    except Exception as e:
        if v.cancellation(e) or isinstance(e,prod.RestoreFailure):raise
        record_failure(state,e)
        note('SM8.x isolated setup unavailable; portable fallback: '+str(e)[-1000:]);return None


def record_failure(state,exc):
    path=state.get('sm8_failure_path')
    # Low free memory and transient external GPU usage are not permanent evidence.
    if any(s in str(exc).lower() for s in ('out of memory','insufficient','headroom','weights not verified clear','memory allocation')):return
    if path is not None:
        try:prod.atomic_json(path,dict(identity=state['sm8_key'],status='worker_failed',reason=str(exc)[-2000:]))
        except OSError:pass
