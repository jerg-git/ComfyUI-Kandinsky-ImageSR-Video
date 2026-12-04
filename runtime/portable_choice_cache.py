"""Exact-config portable choice cache; no media, executable state or engine data."""
import json
from pathlib import Path
from . import production as prod,video as v

def path(state,model,vae,geom,preference,checkpoint,prompt,uid):
    if not checkpoint or not state.get('hardware',{}).get('family')=='NVIDIA':return None
    try:
        import folder_paths
        from .older_rtx import direct_loaders,make_key
        if not direct_loaders(prompt,uid,model,checkpoint):return None
        ident=prod.identity(model,vae,checkpoint,state['upstream'],folder_paths)
        extra={p.name:prod.stamp(p) for p in Path(ident['upstream_node']['path']).parent.glob('*.py')}
        extra['portable_choice']=True
        key,_=make_key(ident,geom,state['hardware'],preference,False,extra)
        root=prod.user_dir(folder_paths)/'kandinsky_portable_choices';root.mkdir(parents=True,exist_ok=True)
        return root/(key+'.json')
    except Exception as e:
        if v.cancellation(e):raise
        v.log('Portable choice cache unavailable: '+str(e)[:300]);return None

def load(p):
    if p is not None:
        try:return json.loads(p.read_text())['choice']
        except (OSError,ValueError,KeyError,TypeError):pass
    return None

def save(p,choice):
    if p is not None:
        try:prod.atomic_json(p,{'choice':choice})
        except OSError as e:v.log('Portable choice cache write failed: '+str(e))

def invalidate(p):
    if p is not None:
        try:p.unlink(missing_ok=True)
        except OSError:pass
