"""Run with ComfyUI stopped. Move only Kandinsky-owned setup/cache paths to a backup."""
import argparse, datetime, shutil
from pathlib import Path

PROFILES=('kandinsky_production_profile_v1.json','kandinsky_production_pending_v1.json','kandinsky_production_universal_fp8_v1.json','kandinsky_production_universal_fp16_v1.json','kandinsky_sm8_profiles','kandinsky_portable_choices','kandinsky_portable_profiles')
ENGINES=('kandinsky_rtx_cache','kandinsky_compile_cache')
DEPENDENCIES=('kandinsky_private_runtime','kandinsky_sage_wheels')

def reset(user,level):
    user=Path(user).resolve(strict=True)
    names=PROFILES+(ENGINES if level in ('engines','full') else ())+(DEPENDENCIES if level=='full' else ())
    sources=[]
    for name in names:
        p=user/name
        if p.exists() or p.is_symlink():
            if p.is_symlink() or p.resolve()!=p:raise RuntimeError('Refusing linked cache path: '+str(p))
            sources.append(p)
    if not sources:return None
    import tempfile
    backup=Path(tempfile.mkdtemp(prefix='kandinsky-reset-',dir=user))
    for p in sources:p.rename(backup/p.name)
    return backup

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--user',type=Path,default=Path(__file__).resolve().parents[2]/'user')
    p.add_argument('--level',choices=('setup','engines','full'),default='setup')
    p.add_argument('--yes',action='store_true')
    a=p.parse_args()
    print('ComfyUI must be fully stopped. Selected user directory:',a.user)
    print('Selected reset:',a.level,'(backup, not deletion; shared packages and SHARP are untouched)')
    if not a.yes and input('Type RESET to continue: ')!='RESET':return
    print('Backup:',reset(a.user,a.level) or 'Nothing to reset')
if __name__=='__main__':main()
