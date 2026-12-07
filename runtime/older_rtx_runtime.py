"""Private runtime selection for SM8.x. Imported only by isolated workers."""
import importlib, importlib.util, os, platform, sys, sysconfig, struct
from pathlib import Path
from . import private_runtime as pr
from .rtx_runtime import VERSION, runtime_scope, inside

# Exact PyPI 1.7.1.116 release SHA256 pins (NVIDIA, 2026-10-14).
CU12_WIN={310:'68be7207d732d87bfca4108470dea7d65ec268f52faecaa2e1ea11fa8b397950',311:'1e2c2152bdfd957206663a45ca2abec277d65aaf92a3bedd8e2b050a44727aac',312:'3010a5e9377c40b7db2e86fdc2f5efb537d194be023ecb948d0bed5c10fb79f8',313:'d8d012a6f6e0e7196eb9a719170b9a94c8773c686e1261f1ae1d62c71e6f28d6',314:'512bb707429252129427ef3b038e60a120adfea01b8e52d297792cc98dd01a56'}
CU12_LINUX={310:'03adac6aa0111b18030f4d3301f8f36af8be5dedc18c805ae9ddf0033b52a120',311:'aea28353c9a0e724c60673db48adb0fe4a1970c5109be68a562a32845bc6d230',312:'37bd707a3baeae3cd1cfd5ce7d56d6c9c35f609dd532a3f5c2bbb733433524dd',313:'198b5e812d468b81dc78f9afe75560f2e8af579b0f547f868d801a5009670d38',314:'d900faa23859715b3ea3206d222356dfc49625a04ac0e220842272bb767d50df'}

CU13_WIN={310:'55e3f415047664a0fe4f0948a7de00753c571deb046462232ebb4670182c41e8',311:'39c2d8296f934863130531fb0901045a17bb0ea939d0c93678bfb9a0e317c581',312:'13c2d17a2814155ba84c8671d2078a3dc073101531af4d4750c3cb241847c869',313:pr.BUNDLES['rtx-cu130'][0][3],314:'410170fb3e09150dac51b3ca7535369b298a509195a25e76e013dff272b568b4'}
CU13_LINUX={310:'f357cebfed83af6cbd1d3b172632cd9c6bb06a39e8296a8d3c11a9edd2fae357',311:'6a4d2bf39a98b71238046b9a9dd22d0e6b146be90cd56ac09f1e068933e4e18d',312:'52fb62cb86b922637848f5971b53153bf2e091c33948fa89efd215abaa52b044',313:'f15cdb560cf2d926405789985509f5496e378ba457a7fb657592ce7f7311c0ff',314:'675881105d3fa967cc4b3a1258d2bd29545de92e19a7058c0c8a17afa62290cd'}

# Ordinary 64-bit CPython only. Free-threaded ABI is not interchangeable.
def platform_tag(system=None,machine=None,compatible=None):
    system=system or platform.system();machine=(machine or platform.machine()).lower()
    if compatible is None:
        compatible=sys.implementation.name=='cpython' and struct.calcsize('P')==8 and not sysconfig.get_config_var('Py_GIL_DISABLED')
    if not compatible or machine not in ('amd64','x86_64'):return None
    if system=='Linux' and platform.system()=='Linux':
        libc,version=platform.libc_ver()
        if libc!='glibc':return None
        try:
            if tuple(map(int,version.split('.')[:2]))<(2,28):return None
        except ValueError:return None
    return {'Windows':'win_amd64','Linux':'manylinux_2_28_x86_64'}.get(system)

def bundle(cuda, py=None, system=None, machine=None, compatible=None):
    py=py or sys.version_info.major*100+sys.version_info.minor
    tag=platform_tag(system,machine,compatible)
    major=str(cuda).split('.')[0]
    table={('12','win_amd64'):(CU12_WIN,'28defeb3aca647646308d00f9fe32e91da37920fb1b121f1c5adbd774cd52358'),('12','manylinux_2_28_x86_64'):(CU12_LINUX,'68c2615fef1556e7721235682f460f3d78ab89df320a3f34a416367b144817a8'),('13','win_amd64'):(CU13_WIN,pr.BUNDLES['rtx-cu130'][1][3]),('13','manylinux_2_28_x86_64'):(CU13_LINUX,'e3fd45fed001240d63304e77a2d4006319b839994237cb294b6e7ad72acaabcd')}
    hashes,libsha=table.get((major,tag),({},None))
    if py not in hashes:return None
    # Preserve the already deployed cp313 Windows CUDA 13 overlay identity.
    if major=='13' and tag=='win_amd64' and py==313:return 'rtx-cu130'
    kind=f'rtx-cu{major}-cp{py}-{tag}'
    pr.BUNDLES[kind]=[
        (f'tensorrt-rtx-cu{major}-bindings',VERSION,f'tensorrt_rtx_cu{major}_bindings-{VERSION}-cp{py}-none-{tag}.whl',hashes[py]),
        (f'tensorrt-rtx-cu{major}-libs',VERSION,f'tensorrt_rtx_cu{major}_libs-{VERSION}-py3-none-{tag}.whl',libsha)]
    return kind

def runtime_environment(cuda):
    return f'Python {platform.python_version()}, CUDA {cuda}, {platform.system()} {platform.machine()}, ABI {sysconfig.get_config_var("SOABI")}, pinned bundle {bundle(cuda) or "unsupported"}'

def local_site(name):
    try:
        s=importlib.util.find_spec(name)
        if s and s.origin:return Path(s.origin).resolve().parent.parent if s.submodule_search_locations else Path(s.origin).resolve().parent
    except (ImportError,ValueError,OSError):pass
    return None

def runtime_choices(user,cuda,allowed,interrupt,log):
    """Generator: own compatible overlay, existing packages/donor, then pinned download."""
    kind=bundle(cuda); seen=set()
    log('TensorRT discovery: '+runtime_environment(cuda)+'; private downloads='+str(allowed))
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
    if not kind:log('No pinned TensorRT wheel for this environment; trying installed runtimes only')
    elif not allowed and not pr.ready(user,kind):log('Pinned TensorRT overlay missing; private downloads not authorized')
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


def onnx_bundle(py=None,system=None,machine=None,compatible=None):
    py=py or sys.version_info.major*100+sys.version_info.minor
    tag=platform_tag(system,machine,compatible)
    if py not in range(310,315):return None
    if tag=='manylinux_2_28_x86_64':
        kind=f'onnx-sm8-cp{py}-linux-x64'
        wheel_tag='manylinux_2_27_x86_64.manylinux_2_28_x86_64'
        abi=f'cp{py}-cp{py}' if py<312 else 'cp312-abi3'
        sha={310:'0903e6088ed5e8f59ebd381ab2a6e9b2a60b4c898f79aa2fe76bb79cf38a5031',311:'2297f428c51c7fc6d8fad0cf34384284dfeff3f86799f8e83ef905451348ade0',312:'9336b6b8e6efcf5c490a845f6afd7e041c89a56199aeda384ed7d58fb953b080'}[min(py,312)]
        mlsha={310:'388d399a2152dd79a3f0456a952284a99ee5c93d3e2f8dfe25977511e0515270',311:'19b9a53598f21e453ea2fbda8aa783c20faff8e1eeb0d7ab899309a0053f1483',312:'9ad459e99793fa6e13bd5b7e6792c8f9190b4e5a1b45c63aba14a4d0a7f1d5ff',313:'533ce891ba774eabf607172254f2e7260ba5f57bdd64030c9a4fcfbd99815d0d',314:'14a4fd3228af936461db66faccef6e4f41c1d82fcc30e9f8d58a08916b1d811f'}[py]
        pr.BUNDLES[kind]=[('onnx','1.20.1',f'onnx-1.20.1-{abi}-{wheel_tag}.whl',sha),('protobuf','6.33.5','protobuf-6.33.5-cp39-abi3-manylinux2014_x86_64.whl','cbf16ba3350fb7b889fca858fb215967792dc125b35c7976ca4818bee3521cf0'),('ml-dtypes','0.5.4',f'ml_dtypes-0.5.4-cp{py}-cp{py}-{wheel_tag}.whl',mlsha)]
        return kind
    if tag!='win_amd64':return None
    if py==313:return 'onnx-cp313'
    kind=f'onnx-sm8-cp{py}'
    orig=pr.BUNDLES['onnx-cp313']
    onnx=orig[0] if py>=312 else ('onnx','1.20.1',f'onnx-1.20.1-cp{py}-cp{py}-win_amd64.whl',{310:'e2b0cf797faedfd3b83491dc168ab5f1542511448c65ceb482f20f04420cbf3a',311:'d78cde72d7ca8356a2d99c5dc0dbf67264254828cae2c5780184486c0cd7b3bf'}[py])
    ml=('ml-dtypes','0.5.4',f'ml_dtypes-0.5.4-cp{py}-cp{py}-win_amd64.whl',{310:'4ff7f3e7ca2972e7de850e7b8fcbb355304271e2933dd90814c1cb847414d6e2',311:'7c23c54a00ae43edf48d44066a7ec31e05fdc2eee0be2b8b50dd1903a1db94bb',312:'c1a953995cccb9e25a4ae19e34316671e4e2edaebe4cf538229b1fc7109087b7',314:'8c6a2dcebd6f3903e05d51960a8058d6e131fe69f952a5397e5dbabc841b6d56'}[py])
    pr.BUNDLES[kind]=[onnx,orig[1],ml]
    return kind

def onnx_ready(user,allowed,interrupt,log):
    # Validate import AND the actual legacy exporter in a disposable subprocess
    # before touching this isolated qualification worker's module namespace.
    if pr.probe_onnx(None,interrupt):
        import onnx
        log('Installed ONNX export probe passed: '+str(onnx.__version__))
        return str(onnx.__version__)
    kind=onnx_bundle()
    if not kind:raise RuntimeError('Installed ONNX import/export failed; no pinned ONNX overlay for '+runtime_environment('unknown'))
    site=pr.install(user,kind,allowed,interrupt,log)
    if not pr.probe_onnx(site,interrupt):raise RuntimeError('Pinned ONNX import/export probe failed: '+kind)
    sys.path.insert(0,str(site))
    import onnx
    if not inside(onnx.__file__,site):raise RuntimeError('ONNX overlay origin mismatch')
    log('Private ONNX export probe passed: '+kind)
    return str(onnx.__version__)
