"""Best-effort passive telemetry; never holds a tensor or mapping alive."""
import os, time, weakref, json, zipfile, platform, sys, importlib.metadata, subprocess, shutil
from pathlib import Path

_MAPPINGS={}

def runtime_info():
    """Collect once, only for opted-in reports. No dependency imports or installs."""
    import torch
    row={'python':platform.python_version(),'python_implementation':platform.python_implementation(),
         'platform':platform.platform(),'torch':str(torch.__version__),
         'torch_cuda':torch.version.cuda,'torch_hip':getattr(torch.version,'hip',None),
         'packages':{},'nvidia_driver':None,'fingerprint_policy':'canonical-ast-v1 (Python 3.13 compatible)'}
    for name in ('comfyui','comfy-kitchen','sageattention','triton','triton-windows','onnx','tensorrt','tensorrt-rtx','tensorrt-rtx-cu12-bindings','tensorrt-rtx-cu13-bindings'):
        try:row['packages'][name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:row['packages'][name]=None
        except Exception:pass
    try:
        exe=shutil.which('nvidia-smi')
        if exe:
            r=subprocess.run([exe,'--query-gpu=driver_version','--format=csv,noheader'],capture_output=True,text=True,timeout=2,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            row['nvidia_driver']=sorted(set(x.strip() for x in r.stdout.splitlines() if x.strip()))
    except (OSError,subprocess.SubprocessError):pass
    return row

def fingerprint_info(model):
    """Record exact observed source hashes, even if acceleration is bypassed."""
    from .transformer_accel import fingerprint,BLOCK_HASH,ATTN_HASH
    helpers={'_rope':'e8bcd490a5b9a961a4665fcfa481b1ff5ec6895f888770d4fa8a70367a91b17a',
             '_ln32':'340299a366c0e72b2c64f710ca5cf21a6361d486025a8c11e06d659d48c5c659',
             '_rms32':'ad61609772a75af549bd16f2b989819442a02727109c40da14c830bcdbaa0c91'}
    blocks=getattr(model.patcher.model,'visual_transformer_blocks',())
    seen=set();rows=[]
    def add(label,fn,wanted,patched=False):
        key=(label,id(fn),patched)
        if key in seen:return
        seen.add(key)
        try:
            actual=fingerprint(fn)
            rows.append(dict(function=label,actual=actual,expected=wanted,match=actual==wanted,instance_patched=patched))
        except Exception as e:rows.append(dict(function=label,expected=wanted,error=str(e)[:300],instance_patched=patched))
    for block in blocks:
        for obj,wanted in ((block,BLOCK_HASH),(getattr(block,'self_attention',None),ATTN_HASH)):
            if obj is None:continue
            fn=type(obj).forward
            add(fn.__qualname__,fn,wanted,'forward' in vars(obj))
            for name,h in helpers.items():
                if name in fn.__globals__:add(name,fn.__globals__[name],h)
    return dict(block_count=len(blocks),functions=rows,policy='canonical-ast-v1')

def decision(state,message):
    if state is not None and 'report_root' in state:
        state.setdefault('routing_log',[]).append(str(message))

def decoder_effective(backend,detail,requested):
    if backend=='native':return requested
    variant=detail.get('selected',{}).get('variants',{}).get('decode')
    if backend=='sm8-accelerated' and variant and detail.get('accelerated_vae_calls',{}).get('decode',0)>0:
        return 'FP16 TensorRT ('+variant+')'
    return 'portable VAE'

def track_mapping(mapping, name, size):
    def released(_):_MAPPINGS.pop(name,None)
    _MAPPINGS[name]=(weakref.ref(mapping,released),size)

def mapping_stats():
    live=[n for ref,n in list(_MAPPINGS.values()) if ref() is not None]
    return {'count':len(live),'bytes':sum(live),'scope':'live parent mmap owners, including downstream tensor views; not necessarily resident bytes'}

def snapshot(stage,worker_pid=None):
    row={'stage':stage,'time':time.time(),'parent_pid':os.getpid(),'worker_pid':worker_pid,'output_mappings':mapping_stats()}
    try:
        import psutil
        parent=psutil.Process()
        m=psutil.virtual_memory()
        row['system']={'total_bytes':m.total,'available_bytes':m.available,'used_percent':m.percent}
        def process(p):
            try:
                m=p.memory_info()
                return {'pid':p.pid,'name':p.name(),'rss_bytes':m.rss,'private_bytes':getattr(m,'private',None),'vms_bytes':m.vms}
            except (psutil.Error,OSError):return {'pid':p.pid,'unavailable':True}
        row['parent']=process(parent)
        row['children']=[process(p) for p in parent.children(recursive=True)]
        if worker_pid is not None:
            try:row['worker']=process(psutil.Process(worker_pid))
            except psutil.Error:row['worker']={'pid':worker_pid,'exited_or_unavailable':True}
    except (ImportError,OSError,RuntimeError) as e:row['telemetry_unavailable']=str(e)
    except Exception as e:row['telemetry_unavailable']=type(e).__name__+': '+str(e)
    return row

def batch_memory_warning(frames,input_bytes,output_hw,memory):
    """Advisory estimate only; actual peak depends on backend, VHS and OS."""
    available=memory.get('system',{}).get('available_bytes')
    if available is None:return None
    output_bytes=frames*int(output_hw[0])*int(output_hw[1])*3*4
    reserve=4*1024**3
    estimate=output_bytes+input_bytes+reserve
    if estimate<=available:return None
    return (f'WARNING: {frames} frames/chunk: estimated additional RAM plus reserve '
            f'{estimate/1024**3:.1f} GiB vs {available/1024**3:.1f} GiB available. '
            'Consider lowering VHS Meta Batch frames. Advisory only; actual peak may be higher.')

def capture(state,stage):
    worker=state.get('worker')
    proc=getattr(worker,'proc',None)
    row=snapshot(stage,getattr(proc,'pid',None))
    state.setdefault('memory',[]).append(row)
    return row

def record_setup(state,line):
    if state is None:return
    state.setdefault('setup_log',[]).append(str(line))
    # Only archive exact report paths emitted by this job, within the report directory.
    if 'Report (share this,' in line or 'Crash checkpoint (send if process terminates):' in line:
        try:
            path=Path(line.split('): ',1)[1]).resolve()
            root=state['report_root'].resolve()
            if path.parent==root and path.suffix=='.zip':state.setdefault('setup_reports',set()).add(path)
        except (KeyError,IndexError,OSError,ValueError):pass

def pack(state,status,worker_log=None):
    root=state['report_root']
    run=state['run_id']
    root.mkdir(parents=True,exist_ok=True)
    dest=root/f'production-{run}-report.zip'
    tmp=dest.with_suffix('.tmp')
    try:
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            for path in sorted(root.glob(f'production-{run}-*.json')):z.write(path,path.name)
            z.writestr('job-summary.json',json.dumps({'status':status,'run_id':run,'backend':state.get('backend'),'frames':state.get('frames',0),'reason':state.get('reason'),'error':state.get('error'),'cleanup_error':state.get('cleanup_error'),'memory':state.get('memory',[]),'hardware':state.get('hardware'),'runtime':state.get('runtime_info'),'source_fingerprints':state.get('source_fingerprints'),'configuration':state.get('report_config'),'routing_decisions':state.get('routing_log',[]),'setup_report_paths':[p.name for p in sorted(state.get('setup_reports',[]))]},indent=2))
            z.writestr('setup-log.txt','\n'.join(state.get('setup_log',[])))
            z.writestr('production-log.txt','\n'.join(state.get('production_log',[])))
            if worker_log is not None and worker_log.is_file():z.write(worker_log,'worker-log.txt')
            for path in sorted(state.get('setup_reports',[])):
                if path.is_file():z.write(path,'setup/'+path.name)
        os.replace(tmp,dest)
        return dest
    finally:tmp.unlink(missing_ok=True)
