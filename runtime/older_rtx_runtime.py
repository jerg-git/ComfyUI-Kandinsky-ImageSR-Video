"""Private runtime selection for SM8.x. Imported only by isolated workers."""
import importlib, importlib.util, os, platform, sys
from pathlib import Path
from . import private_runtime as pr
from .rtx_runtime import VERSION, runtime_scope, inside

# Exact PyPI 1.7.1.116 release SHA256 pins (NVIDIA, 2026-10-14).
CU12_WIN={310:'68be7207d732d87bfca4108470dea7d65ec268f52faecaa2e1ea11fa8b397950',311:'1e2c2152bdfd957206663a45ca2abec277d65aaf92a3bedd8e2b050a44727aac',312:'3010a5e9377c40b7db2e86fdc2f5efb537d194be023ecb948d0bed5c10fb79f8',313:'d8d012a6f6e0e7196eb9a719170b9a94c8773c686e1261f1ae1d62c71e6f28d6',314:'d900faa23859715b3ea3206d222356dfc49625a04ac0e220842272bb767d50df'}
CU12_LINUX={310:'03adac6aa0111b18030f4d3301f8f36af8be5dedc18c805ae9ddf0033b52a120',311:'aea28353c9a0e724c60673db48adb0fe4a1970c5109be68a562a32845bc6d230',312:'37bd707a3baeae3cd1cfd5ce7d56d6c9c35f609dd532a3f5c2bbb733433524dd',313:'198b5e812d468b81dc78f9afe75560f2e8af579b0f547f868d801a5009670d38'}

def bundle(cuda, py=None, system=None, machine=None):
    py=py or sys.version_info.major*100+sys.version_info.minor
    system=system or platform.system();machine=(machine or platform.machine()).lower()
    if machine not in ('amd64','x86_64'):return None
    major=str(cuda).split('.')[0]
    if major=='13' and system=='Windows' and py==313:return 'rtx-cu130'
    if major!='12':return None
    platform_tag,hashes,libsha=('win_amd64',CU12_WIN,'28defeb3aca647646308d00f9fe32e91da37920fb1b121f1c5adbd774cd52358') if system=='Windows' else ('manylinux_2_28_x86_64',CU12_LINUX,'68c2615fef1556e7721235682f460f3d78ab89df320a3f34a416367b144817a8') if system=='Linux' else (None,{},None)
    if py not in hashes:return None
    kind=f'rtx-cu12-cp{py}-{platform_tag}'
    pr.BUNDLES[kind]=[
        ('tensorrt-rtx-cu12-bindings',VERSION,f'tensorrt_rtx_cu12_bindings-{VERSION}-cp{py}-none-{platform_tag}.whl',hashes[py]),
        ('tensorrt-rtx-cu12-libs',VERSION,f'tensorrt_rtx_cu12_libs-{VERSION}-py3-none-{platform_tag}.whl',libsha)]
    return kind

def local_site(name):
    try:
        s=importlib.util.find_spec(name)
        if s and s.origin:return Path(s.origin).resolve().parent.parent if s.submodule_search_locations else Path(s.origin).resolve().parent
    except (ImportError,ValueError,OSError):pass
    return None

def runtime_choices(user,cuda,allowed,interrupt,log):
    """Generator: own compatible overlay, existing packages/donor, then pinned download."""
    kind=bundle(cuda); seen=set()
    def entry(site,name):
        if site is None:return None
        pair=(str(Path(site).resolve()),name)
        if pair in seen:return None
        seen.add(pair);return pair
    major=str(cuda).split('.')[0]
    names=('tensorrt_rtx',f'tensorrt_rtx_cu{major}_bindings','tensorrt_rtx_bindings','tensorrt')
    if kind:
        site=pr.ready(user,kind)
        if site:
            for name in names[:-1]:
                e=entry(site,name)
                if e:yield e
    for name in names:
        e=entry(local_site(name),name)
        if e:yield e
    if kind and allowed and not pr.ready(user,kind):
        site=pr.install(user,kind,True,interrupt,log)
        for name in names[:-1]:
            e=entry(site,name)
            if e:yield e

def open_runtime(site,name):
    # RTX private wheel imports are constrained to the chosen site. Standard TRT
    # is only accepted from the interpreter's own installed packages.
    if name=='tensorrt':
        trt=importlib.import_module(name)
    else:
        with runtime_scope(site):
            spec=importlib.util.find_spec(name)
            if spec is None or not inside(spec.origin,site):raise RuntimeError('Selected RTX binding absent or wrong origin')
            trt=importlib.import_module(name)
            if str(getattr(trt,'__version__',''))!=VERSION:raise RuntimeError('Wrong pinned RTX runtime version')
    if not inside(getattr(trt,'__file__',None),site):raise RuntimeError('TensorRT import escaped selected site')
    return trt


def onnx_ready(user,allowed,interrupt,log):
    # Never prepend an unrelated donor or change shared dependencies. Core is
    # already imported in this disposable process.
    try:
        import onnx
        return str(onnx.__version__)
    except ImportError:pass
    py=sys.version_info.major*100+sys.version_info.minor
    if platform.system()!='Windows' or py not in (310,311,312,313):
        raise RuntimeError('No pinned ONNX overlay for this Python; installed ONNX required')
    kind='onnx-cp313'
    if py!=313:
        kind=f'onnx-sm8-cp{py}'
        orig=pr.BUNDLES['onnx-cp313']
        onnx=orig[0] if py==312 else ('onnx','1.20.1',f'onnx-1.20.1-cp{py}-cp{py}-win_amd64.whl',{310:'e2b0cf797faedfd3b83491dc168ab5f1542511448c65ceb482f20f04420cbf3a',311:'d78cde72d7ca8356a2d99c5dc0dbf67264254828cae2c5780184486c0cd7b3bf'}[py])
        ml=('ml-dtypes','0.5.4',f'ml_dtypes-0.5.4-cp{py}-cp{py}-win_amd64.whl',{310:'4ff7f3e7ca2972e7de850e7b8fcbb355304271e2933dd90814c1cb847414d6e2',311:'7c23c54a00ae43edf48d44066a7ec31e05fdc2eee0be2b8b50dd1903a1db94bb',312:'c1a953995cccb9e25a4ae19e34316671e4e2edaebe4cf538229b1fc7109087b7'}[py])
        pr.BUNDLES[kind]=[onnx,orig[1],ml]
    site=pr.install(user,kind,allowed,interrupt,log)
    sys.path.insert(0,str(site))
    import onnx
    if not inside(onnx.__file__,site):raise RuntimeError('ONNX overlay origin mismatch')
    return str(onnx.__version__)
