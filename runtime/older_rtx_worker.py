"""Isolated SM8.x production worker. No shared package changes or server startup."""
import json, os, sys, time, queue, threading, types, traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))

def stage(msg):print('KANDINSKY_WORKER_STAGE '+str(msg),flush=True)

def main():
    root=Path(sys.argv[1]);idle=float(sys.argv[2]);job=json.loads((root/'job.json').read_text(encoding='utf-8'));sys.argv=[sys.argv[0]]
    for p in job['python_paths']:
        if p not in sys.path:sys.path.append(p)
    import torch
    torch.cuda.set_device(job['device'])
    import folder_paths
    folder_paths.set_user_directory(job['user']);folder_paths.set_output_directory(job['output']);folder_paths.models_dir=job['models_dir']
    original=folder_paths.get_full_path
    def exact(kind,name):
        if kind=='diffusion_models' and name==job['model_name']:return job['identity']['checkpoint']['path']
        if kind=='vae' and name==job['vae_name']:return job['identity']['vae']['path']
        return original(kind,name)
    folder_paths.get_full_path=exact
    import nodes
    from full_graph_probe import load_local
    src=Path(job['identity']['upstream_node']['path']);pkg=types.ModuleType('_ksr_sm8_upstream');pkg.__path__=[str(src.parent)];sys.modules[pkg.__name__]=pkg
    up=load_local(pkg.__name__+'.'+src.stem,src)
    nodes.NODE_CLASS_MAPPINGS['LVKandinskySRUpscale']=up.LVKandinskySRUpscale
    lab=load_local('_ksr_sm8_worker',Path(__file__).with_name('__init__.py'),True)
    from _ksr_sm8_worker import video as v,production as prod
    from _ksr_sm8_worker.older_rtx_profile import qualify
    v.interrupt=lambda:None # Parent owns cancellation and kills this private process.
    stage('Loading exact upstream checkpoint and VAE in isolated worker')
    model=up.LVKandinskySRModel().load(job['model_name'],job['precision'])[0];vae=nodes.VAELoader().load_vae(job['vae_name'])[0];upstream=up.LVKandinskySRUpscale()
    ident=prod.identity(model,vae,job['vae_name'],upstream,folder_paths)
    if ident!=job['identity']:raise RuntimeError('Isolated model/VAE/runtime identity differs from parent')
    frames=torch.load(root/'qualification.pt',map_location='cpu',weights_only=True)
    if job.get('unrestricted') and not job.get('guard_job'):raise RuntimeError('Unrestricted setup requires exact guarded counterpart')
    s,row=qualify(job,upstream,model,vae,frames,root,stage);del frames
    prod.atomic_json(root/'ready.json',{'status':'accepted' if s is not None else 'rejected','reason':row.get('reason'),'selected':row.get('selected'),'reused':row.get('reused',False)})
    if s is None:return
    commands=queue.Queue()
    def receive():
        for line in sys.stdin:commands.put(line.strip())
        commands.put(None)
    threading.Thread(target=receive,daemon=True).start()
    from production_transport import make_sink,sink_report
    n=0
    try:
        while True:
            try:cmd=commands.get(timeout=idle)
            except queue.Empty:break
            if cmd is None:break
            if cmd!=str(n):raise RuntimeError('Out-of-order SM8.x command')
            tick=time.perf_counter();frames=torch.load(root/f'{n}.pt',map_location='cpu',weights_only=True)
            expected=(len(frames),*job['geometry']['output_hw'],3)
            mapping=root/f'{n}.mapping.json'
            if not mapping.is_file():raise RuntimeError('Bounded mapped transport required')
            sink=make_sink(root,json.loads(mapping.read_text()),expected,n)
            load_wall=time.perf_counter()-tick;start=time.perf_counter();stages={};gpu_stages={};counts={};tc={};render_wall=0.;tiles=None;groups=0
            for offset in range(0,len(frames),s.base.group):
                chunk=frames[offset:offset+s.base.group]
                out,detail=s.render(chunk);render_wall+=detail['parent_chunk_wall_s'];groups+=1
                tiles=detail['tiles_per_frame']
                for k,x in detail['stage_host_wall_s'].items():stages[k]=stages.get(k,0.)+x
                for k,x in detail.get('stage_cuda_event_ms',{}).items():gpu_stages[k]=gpu_stages.get(k,0.)+x
                for k,x in detail['accelerated_vae_calls'].items():counts[k]=counts.get(k,0)+x
                for k,x in detail['transformer_execution'].items():tc[k]=x if k=='int8_modules' else tc.get(k,0)+x
                for i,y in enumerate(out):
                    index=offset+i;sink(index,y[None]);
                    with (root/f'{n}.progress').open('a',encoding='ascii') as f:f.write(f'{index+1} {time.perf_counter():.9f}\n')
                del out
            result=dict(backend='SM8.x isolated',frames=len(frames),tiles_per_frame=tiles,groups=groups,stage_host_wall_s=stages,stage_cuda_event_ms=gpu_stages,accelerated_vae_calls=counts,transformer_execution=tc,selected=s.config(),decoder_compute_policy=('selective FP8 QDQ with FP16 boundary; native tactic not independently verified' if 'fp8-local' in s.variants.get('decode','') else 'FP16-boundary TensorRT' if 'decode' in s.engines else 'portable VAE'),qualification_reused=row.get('reused',False),matched_baseline_wall_s=row['baseline_wall_s'],matched_selected_wall_s=row['selected_wall_s'],child_input_load_s=load_wall,renderer_wall_s=render_wall,renderer_fps=len(frames)/render_wall,child_session_call_s=time.perf_counter()-start,transport=sink_report(sink,expected))
            if sink.count!=len(frames):raise RuntimeError('Incomplete SM8.x output transport')
            del sink,frames
            prod.atomic_json(root/f'{n}.json',result);n+=1
    finally:s.close()

if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc();raise
