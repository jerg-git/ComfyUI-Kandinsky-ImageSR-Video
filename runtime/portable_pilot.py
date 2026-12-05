"""Opt-in cross-hardware experiment; never changes the production backend or disk caches."""
import contextlib
import copy
import gc
import importlib
import importlib.metadata
import inspect
import json
import platform
import sys
import time
import types
import uuid
from pathlib import Path

import torch
import torch.nn.functional as F

from . import hardware, video as v
from .production import atomic_json, ensure_model_ready, is_upstream_quantized, user_dir
from .production_controls import target_conditioning
from .production_geometry import plan, valid_chunk
from .transformer_accel import fingerprint, ATTN_HASH, BLOCK_HASH, rms_rope, compile_pure

PILOT = '0.2.0-alpha3'
STACKS = {
    'Rectangular + Kitchen': ('Comfy Kitchen INT8', False),
    'Rectangular + compiled Kitchen': ('Comfy Kitchen INT8', True),
    'Rectangular + compiled Sage2': ('Sage2', True),
    'Rectangular + compiled SDPA': (None, True),
}
GROUP_LABEL = 'Best stack + group2'
STATIC_LABEL = 'Best stack + static group2'
FOCUSED = ('Rectangular tiles', *STACKS, GROUP_LABEL, STATIC_LABEL)
OPTIONS = ('All available', 'Comfy Kitchen INT8', 'Sage2', 'Sage3 (installed)', 'Rectangular tiles', 'Compiled math (SDPA)', 'Sage2 + compiled math', 'Tile-efficient target', *STACKS, GROUP_LABEL, STATIC_LABEL, 'Diagnostics only')
MATH_LABELS = ('Compiled math (SDPA)', 'Sage2 + compiled math')
NO_KERNEL = ('A-control', 'Z-control-repeat', 'Rectangular tiles', 'Compiled math (SDPA)', 'Tile-efficient target')


def dynamic_patcher(patcher):
    check = getattr(patcher, 'is_dynamic', None)
    return bool(check()) if callable(check) else False


def candidate_spec(label, completed):
    if label in (GROUP_LABEL, STATIC_LABEL):
        eligible = [r for r in completed if r['label'] in STACKS and r['status'] == 'complete']
        if eligible:
            selected = max(eligible, key=lambda r: r['warm_fps'])['label']
        else:
            # Standalone grouping comparison can run without optional packages.
            selected = 'Rectangular tiles'
        kernel, compiled = STACKS.get(selected, (None, False))
        return dict(kernel=kernel, compiled=compiled, rectangle=True, group=2, static=label == STATIC_LABEL, selected_stack=selected)
    if label in STACKS:
        kernel, compiled = STACKS[label]
        return dict(kernel=kernel, compiled=compiled, rectangle=True, group=1, static=False)
    return dict(kernel=None if label in NO_KERNEL else ('Sage2' if label == 'Sage2 + compiled math' else label),
                compiled=label in MATH_LABELS, rectangle=label == 'Rectangular tiles', group=1, static=False)


class CandidateUnavailable(RuntimeError):
    pass


@contextlib.contextmanager
def static_phase_model(upstream, model, vae, device, row):
    """Separate checkpoint-backed static delegate, never rewrap the live dynamic core.

    Keep Comfy's ordinary memory manager in the execution path. Only release the
    independently created delegate on exit. Refuse low-headroom/unknown runtimes.
    """
    if not dynamic_patcher(model.patcher):
        raise CandidateUnavailable('Original patcher is already static; grouping control already measures this policy')
    if device.type != 'cuda' or getattr(torch.version, 'hip', None):
        raise CandidateUnavailable('Static residency pilot is currently NVIDIA only')
    if is_upstream_quantized(model, model.patcher) or str(model.precision) not in ('bfloat16', 'float16'):
        raise CandidateUnavailable('Static residency requires an ordinary BF16/FP16 checkpoint')
    import comfy.model_management as mm
    from comfy.model_patcher import ModelPatcher
    mod = inspect.getmodule(type(upstream))
    K = getattr(mod, 'K', None)
    if not callable(getattr(K, 'load_transformer', None)) or not callable(getattr(mod, '_resolve', None)):
        raise CandidateUnavailable('Upstream independent checkpoint loader unavailable')
    if not isinstance(getattr(mm, 'current_loaded_models', None), list):
        raise CandidateUnavailable('Managed model cleanup API unavailable')
    path = Path(mod._resolve(model.name))
    if not path.is_file() or path.suffix.lower() != '.safetensors':
        raise CandidateUnavailable('Static pilot requires a single local safetensors checkpoint')
    free, total = map(int, torch.cuda.mem_get_info(device))
    required = max(8 * 1024**3, path.stat().st_size + int(getattr(mod, 'STEP_MEMORY', 3 * 1024**3)) + 1024**3)
    row['static_memory_gate'] = dict(free_bytes=free, total_bytes=total, required_free_bytes=required)
    if total < 12 * 1024**3 or free < required:
        raise CandidateUnavailable('Static residency headroom gate rejected; dynamic streaming remains available')
    started = time.perf_counter()
    core = K.load_transformer(str(path), str(model.precision))
    original = model.patcher.model
    if core is original or list(getattr(core, 'baked', ())) != list(model.baked) or getattr(core, 'block_dims', None) != getattr(original, 'block_dims', None):
        raise CandidateUnavailable('Fresh transformer identity/layout mismatch')
    if any(t.device.type != 'cpu' for t in core.parameters()):
        raise CandidateUnavailable('Fresh transformer did not load on CPU')
    delegate = ModelPatcher(core, load_device=device, offload_device=model.patcher.offload_device)
    if dynamic_patcher(delegate):
        raise CandidateUnavailable('Requested static patcher is dynamic')
    local = copy.copy(model)
    local.transformer = core
    local.patcher = delegate
    row['static_setup_s'] = time.perf_counter() - started
    row['static_delegate'] = 'independent checkpoint-backed ModelPatcher'
    try:
        yield local
    finally:
        # Remove only our own loaded-model record; no global unload or cache reset.
        v.sync(device)
        for item in list(mm.current_loaded_models):
            if getattr(item, 'model', None) is delegate:
                if not item.model_unload():
                    raise RuntimeError('Static pilot delegate did not unload; restart before further tests')
                mm.current_loaded_models.remove(item)
        del local, delegate, core
        gc.collect()


def inventory(model, vae, folder_paths):
    patcher = ensure_model_ready(model, vae)
    device = torch.device(patcher.load_device)
    hw = hardware.detect(device)
    versions = {}
    for name in ('comfy-kitchen', 'sageattention', 'sageattn3', 'sageattention3', 'tensorrt-rtx', 'triton', 'onnx'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    runtime = dict(python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
                   hip=getattr(torch.version, 'hip', None), system=platform.system(), machine=platform.machine())
    result = dict(runtime=runtime, hardware=hw, packages=versions, precision=str(model.precision),
                  upstream_quantized=is_upstream_quantized(model, patcher), dynamic_patcher=dynamic_patcher(patcher), native_setup_eligible=False,
                  native_setup_reason='Not a native GPU candidate')
    if device.type == 'cuda' and torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(device)
        result['free_vram_bytes'] = int(free)
        result['total_vram_bytes'] = int(total)
    if hw.get('native_candidate'):
        ok, reason = hardware.setup_eligible(device, user_dir(folder_paths), hardware.DOWNLOAD)
        result['native_setup_eligible'] = ok
        result['native_setup_reason'] = reason or 'Exact pinned runtime eligible; actual profile qualification still required'
    if result['upstream_quantized'] or result['precision'] != 'bfloat16':
        result['native_checkpoint_eligible'] = False
    else:
        result['native_checkpoint_eligible'] = True
    return result


def resolve_candidate(label, device):
    if device.type != 'cuda':
        raise RuntimeError('Attention pilot requires a CUDA or ROCm GPU')
    if label == 'Comfy Kitchen INT8':
        mod = importlib.import_module('comfy_kitchen')
        fn = getattr(mod, 'int8_attention', None)
        if not callable(fn):
            raise RuntimeError('Installed Comfy Kitchen has no int8_attention API')
        return lambda q, k, z, scale: fn(q, k, z, scale=scale), 'comfy_kitchen.int8_attention'
    if getattr(torch.version, 'hip', None):
        raise RuntimeError('Sage pilot requires NVIDIA CUDA')
    major, minor = torch.cuda.get_device_capability(device)
    if label == 'Sage3 (installed)':
        if (major, minor) != (12, 0):
            raise RuntimeError('Sage3 requires supported Blackwell hardware')
        from .sage_backend import resolve
        fn, origin = resolve('sage3')
        def call(q, k, z, scale):
            if q.shape[-1] != 128 or scale != q.shape[-1] ** -.5:
                raise RuntimeError('Unsupported Sage3 signature')
            return fn(q.contiguous(), k.contiguous(), z.contiguous(), is_causal=False, per_block_mean=True)
        return call, origin + '.sageattn3_blackwell'
    if label != 'Sage2' or major < 8:
        raise RuntimeError('Sage2 pilot requires Ampere or newer')
    mod = importlib.import_module('sageattention')
    # Test the established explicit APIs, not a potentially silently falling-back auto dispatcher.
    if (major, minor) == (8, 0) or (major, minor) == (8, 6):
        name = 'sageattn_qk_int8_pv_fp16_cuda'
        extra = dict(qk_quant_gran='per_warp')
    elif (major, minor) in ((8, 9), (9, 0), (12, 0)):
        name = 'sageattn_qk_int8_pv_fp8_cuda'
        extra = dict(qk_quant_gran='per_warp', pv_accum_dtype='fp32+fp32', smooth_k=True)
    else:
        raise RuntimeError('No explicit Sage2 pilot kernel mapped to this compute capability')
    fn = getattr(mod, name, None)
    if not callable(fn):
        raise RuntimeError('Installed Sage2 API unavailable: ' + name)
    return (lambda q, k, z, scale: fn(q.contiguous(), k.contiguous(), z.contiguous(), tensor_layout='HND',
                                       is_causal=False, sm_scale=scale, **extra)), 'sageattention.' + name


class AttentionAdapter:
    """Preserve the real upstream forward function; substitute only its local SDPA call."""
    def __init__(self, kernel, origin):
        self.kernel = kernel
        self.origin = origin
        self.calls = 0
        self.validated = {}

    def __call__(self, q, k, z, attn_mask=None, dropout_p=0.0, is_causal=False, *, scale=None, enable_gqa=False):
        if attn_mask is not None or dropout_p or is_causal or enable_gqa or q.ndim != 4 or q.shape != k.shape or q.shape != z.shape:
            raise RuntimeError('Unsupported attention signature; refusing silent substitution')
        if q.dtype not in (torch.float16, torch.bfloat16) or q.dtype != k.dtype or q.dtype != z.dtype:
            raise RuntimeError('Pilot requires matched FP16/BF16 QKV')
        scale = q.shape[-1] ** -.5 if scale is None else scale
        y = self.kernel(q, k, z, scale)
        if not isinstance(y, torch.Tensor) or y.shape != q.shape or y.dtype != q.dtype or y.device != q.device:
            raise RuntimeError('Candidate returned invalid attention geometry, dtype or device')
        key = str(tuple(q.shape)) + ' ' + str(q.dtype)
        if key not in self.validated:
            ref = F.scaled_dot_product_attention(q, k, z, scale=scale).float()
            delta = y.float() - ref
            if not bool(torch.isfinite(y).all()) or not bool(torch.isfinite(ref).all()):
                raise RuntimeError('Nonfinite attention preflight')
            self.validated[key] = dict(relative_rmse=float(delta.square().mean().sqrt() / ref.square().mean().sqrt().clamp_min(1e-8)),
                                       max_abs=float(delta.abs().max()))
        self.calls += 1
        return y



def pilot_mod(x, shift, scale, dtype):
    return (F.layer_norm(x.float(), (x.shape[-1],), eps=1e-5) * (scale + 1.) + shift).to(dtype)


def pilot_residual(x, value, gate, dtype):
    return (x.float() + gate * value.float()).to(dtype)


def pilot_bias(x, bias, dtype):
    return (x.float() + bias).to(dtype)


def pilot_qk(q, k, qw, kw, cos, sin):
    return rms_rope(q, qw, cos, sin), rms_rope(k, kw, cos, sin)


class MathAdapter:
    """Compile only pure tensor helpers; never capture managed linear modules or attention kernels."""
    def __init__(self, attention=None, compiler=compile_pure):
        self.attention = attention
        self.mod, self.residual, self.bias, self.qk = map(compiler, (pilot_mod, pilot_residual, pilot_bias, pilot_qk))
        self.blocks = 0
        self.attentions = 0

    def phase(self, core, device):
        return scoped_compiled_math(core, self)

    def __call__(self, core, latent, timestep):
        return core(latent, timestep)


@contextlib.contextmanager
def scoped_compiled_math(core, adapter):
    blocks = list(getattr(core, 'visual_transformer_blocks', ()))
    if not blocks:
        raise RuntimeError('Unrecognized upstream transformer layout')
    # Exact known upstream source, including helper arithmetic. No guessing on changed sources.
    helper_hashes = {'_rope': 'e8bcd490a5b9a961a4665fcfa481b1ff5ec6895f888770d4fa8a70367a91b17a',
                     '_ln32': '340299a366c0e72b2c64f710ca5cf21a6361d486025a8c11e06d659d48c5c659',
                     '_rms32': 'ad61609772a75af549bd16f2b989819442a02727109c40da14c830bcdbaa0c91'}
    checked = set()
    for block in blocks:
        for obj, expected in ((block, BLOCK_HASH), (block.self_attention, ATTN_HASH)):
            fn = type(obj).forward
            if 'forward' in obj.__dict__:
                raise RuntimeError('Already patched upstream forward; refusing compiled math')
            if fn not in checked:
                actual=fingerprint(fn)
                if actual != expected:
                    raise RuntimeError(f'Unrecognized upstream block/attention source ({fn.__qualname__}: {actual}, expected {expected}); refusing compiled math')
                checked.add(fn)
                gl = fn.__globals__
                for name, wanted in helper_hashes.items():
                    if name in gl:
                        actual=fingerprint(gl[name])
                        if actual != wanted:raise RuntimeError(f'Upstream helper arithmetic changed: {name}: {actual}, expected {wanted}')
                if 'EPS32' in gl and float(gl['EPS32']) != torch.finfo(torch.float32).eps:
                    raise RuntimeError('Upstream normalization epsilon changed')
    saved = []
    try:
        for block in blocks:
            att = block.self_attention
            def block_forward(x, cos, sin, ti, cdt, rdt, *, block=block):
                d = x.shape[-1]
                m = block.mod_table[ti][:, None, :]
                h = adapter.mod(x, m[..., :d], m[..., d:2*d], cdt)
                x = adapter.residual(x, block.self_attention(h, cos, sin), m[..., 2*d:3*d], rdt)
                x = adapter.bias(x, block.xattn_bias_table[ti][:, None, :], rdt)
                h = adapter.mod(x, m[..., 6*d:7*d], m[..., 7*d:8*d], cdt)
                y = adapter.residual(x, block.feed_forward(h), m[..., 8*d:], rdt)
                adapter.blocks += 1
                return y
            def att_forward(x, cos, sin, *, att=att):
                b, l, _ = x.shape
                shape = (b, l, att.heads, att.head_dim)
                q0, k0 = att.to_query(x).view(shape), att.to_key(x).view(shape)
                if q0.dtype != x.dtype or k0.dtype != x.dtype:
                    raise RuntimeError('Projection dtype differs from upstream compute dtype')
                q, k = adapter.qk(q0, k0, att.query_norm.weight, att.key_norm.weight, cos, sin)
                value = att.to_value(x).view(shape)
                q, k, value = (a.transpose(1, 2) for a in (q, k, value))
                kernel = adapter.attention or F.scaled_dot_product_attention
                out = kernel(q, k, value, scale=att.head_dim ** -.5)
                adapter.attentions += 1
                return att.out_layer(out.transpose(1, 2).reshape(b, l, -1))
            for obj, fn in ((block, block_forward), (att, att_forward)):
                obj.forward = fn
                saved.append(obj)
        yield
    finally:
        for obj in reversed(saved):
            del obj.forward


class TransformerAdapter:
    def __init__(self, attention):
        self.attention = attention

    def phase(self, core, device):
        return scoped_attention(core, self.attention)

    def __call__(self, core, latent, timestep):
        return core(latent, timestep)


def tile_efficient_geometry(K, model, geom):
    """Opt-in: at most 6% lower neural height, same delivered aspect/dimensions and conditioning."""
    from .spatial import grouped_tile_plan
    h, w = geom['neural_hw']
    def count(y, x):
        *_, tops, lefts = grouped_tile_plan(K, y, x, 1, int(model.tile), geom['overlap'], False)
        return len(tops) * len(lefts)
    original = count(h, w)
    for y in range(h - 1, max(16, (94*h + 99)//100) - 1, -1):
        x = max(1, round(y*w/h))
        n = count(y, x)
        if n < original:
            return dict(geom, neural_hw=[y, x], canvas_hw=plan(*geom['source_hw'], geom['conditioning'], 'Direct target', x, y, geom['creativity'], geom['overlap'])['canvas_hw'],
                        pilot_direct_tiles=original, pilot_reduced_tiles=n,
                        pilot_resize='bicubic to requested output; not equal neural resolution')
    raise ValueError('No tile-count reduction within 6% of requested height')


class FunctionalProxy:
    def __init__(self, adapter):
        self.scaled_dot_product_attention = adapter

    def __getattr__(self, name):
        return getattr(F, name)


@contextlib.contextmanager
def scoped_attention(core, adapter):
    blocks = list(getattr(core, 'visual_transformer_blocks', ()))
    if not blocks:
        raise RuntimeError('Unrecognized upstream transformer layout')
    saved = []
    try:
        for block in blocks:
            att = block.self_attention
            fn = type(att).forward
            if 'forward' in att.__dict__ or fingerprint(fn) != ATTN_HASH or fn.__globals__.get('F') is not F:
                raise RuntimeError('Unrecognized or already patched attention source; no substitution made')
            # No global F/torch monkeypatch. Keep the exact verified upstream code object, defaults and closure.
            local = dict(fn.__globals__)
            local['F'] = FunctionalProxy(adapter)
            replacement = types.FunctionType(fn.__code__, local, fn.__name__, fn.__defaults__, fn.__closure__)
            replacement.__kwdefaults__ = fn.__kwdefaults__
            att.forward = types.MethodType(replacement, att)
            saved.append(att)
        yield
    finally:
        for att in reversed(saved):
            del att.forward


def png16(path, frame):
    import struct
    import zlib
    rgb = (frame.detach().cpu().float().clamp(0, 1).numpy() * 65535).round().astype('>u2')
    h, w, channels = rgb.shape
    if channels != 3:
        raise ValueError('Expected RGB frame')
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff)
    raw = b''.join(b'\0' + row.tobytes() for row in rgb)
    path.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 16, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(raw, 3)) + chunk(b'IEND', b''))


def render_group(upstream, model, vae, frames, geom, adapter=None, rectangle=False, group_size=1):
    data = v.resize(frames, *geom['neural_hw'])
    out, detail = v.grouped_candidate(upstream, model, vae, data, 1, geom['creativity'], geom['overlap'],
                                      v.sync, v.interrupt, v.log, conditioning_factor=geom['conditioning'],
                                      transformer_fn=(adapter if isinstance(adapter, MathAdapter) else TransformerAdapter(adapter)) if adapter else None,
                                      rectangular=rectangle, group_size=group_size)
    out = v.resize(out, *geom['output_hw']).detach().cpu().float().contiguous()
    if tuple(out.shape) != (len(frames), *geom['output_hw'], 3) or not bool(torch.isfinite(out).all()):
        raise RuntimeError('Invalid pilot output')
    return out, detail


def render_one(upstream, model, vae, frame, geom, adapter=None, rectangle=False):
    return render_group(upstream, model, vae, frame, geom, adapter, rectangle)


class ImageSRPortablePilot:
    CATEGORY = 'image/upscaling/Kandinsky ImageSR Video/Testing'
    RETURN_TYPES = ()
    FUNCTION = 'run'
    OUTPUT_NODE = True
    DESCRIPTION = 'Experimental short matched portable-renderer A/B test. Does not modify production settings, dependencies or engine caches. Reports and lossless comparison frames stay local.'

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float('nan')

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'model': ('KANDINSKY_SR',), 'vae': ('VAE',), 'image': ('IMAGE',),
                             'candidate': (list(OPTIONS), {'default': OPTIONS[0]}),
                             'output_height': ('INT', {'default': 1080, 'min': 16, 'max': 4320, 'tooltip': 'Aspect-preserving output. Start at 1080p; Tile-efficient target may render at up to 6% lower neural height then resize back.'}),
                             'creativity': ('INT', {'default': 4, 'min': 0, 'max': 8}),
                             'overlap': ('FLOAT', {'default': .0625, 'min': 0., 'max': .5, 'step': .001})}}

    @torch.inference_mode()
    def run(self, model, vae, image, candidate=OPTIONS[0], output_height=1080, creativity=4, overlap=.0625):
        import folder_paths
        import nodes
        if candidate not in OPTIONS or not valid_chunk(image):
            raise ValueError('Invalid pilot controls')
        root = Path(folder_paths.get_output_directory()) / 'kandinsky_hardware_pilot' / uuid.uuid4().hex[:12]
        root.mkdir(parents=True, exist_ok=False)
        report_path = root / 'report.json'
        report = dict(pilot=PILOT, status='running', trials=[], requested=candidate)
        def persist():
            atomic_json(report_path, report)
        persist()
        v.log('Hardware pilot report: ' + str(report_path))
        try:
            report['inventory'] = inventory(model, vae, folder_paths)
            v.log('Hardware pilot inventory: ' + json.dumps(report['inventory']))
            if candidate == 'Diagnostics only':
                report['status'] = 'complete'
                persist()
                return ()
            if len(image) < 3:
                raise ValueError('Load at least 3 frames; one warm-up and two measured frames')
            # Five by default: one warm-up, four measured; accept old 3-frame workflows.
            frames = image[:5] if len(image) >= 5 else image[:3]
            report['measured_frames'] = len(frames) - 1
            device = torch.device(model.patcher.load_device)
            h, w = map(int, frames.shape[1:3])
            geom = plan(h, w, target_conditioning(h, output_height), 'Direct target', 0, output_height, creativity, overlap)
            report['geometry'] = geom
            upstream = nodes.NODE_CLASS_MAPPINGS['LVKandinskySRUpscale']()
            labels = ['A-control'] + (list(FOCUSED) if candidate == OPTIONS[0] else [candidate]) + ['Z-control-repeat']
            for label in labels:
                v.interrupt()
                row = dict(label=label, status='running', frames=[])
                report['trials'].append(row)
                persist()
                adapter = None
                spec = candidate_spec(label, report['trials'])
                row['configuration'] = spec
                try:
                    if spec['kernel']:
                        try:
                            kernel, origin = resolve_candidate(spec['kernel'], device)
                        except (ImportError, AttributeError, OSError, RuntimeError) as e:
                            raise CandidateUnavailable(str(e)) from e
                        adapter = AttentionAdapter(kernel, origin)
                        row['kernel'] = origin
                    if spec['compiled']:
                        if device.type != 'cuda' or not hasattr(torch, 'compile'):
                            raise CandidateUnavailable('GPU torch.compile runtime required')
                        adapter = MathAdapter(adapter)
                    trial_geom = geom
                    if label == 'Tile-efficient target':
                        try:
                            K = inspect.getmodule(type(upstream)).K
                            trial_geom = tile_efficient_geometry(K, model, geom)
                        except (AttributeError, ValueError, RuntimeError) as e:
                            raise CandidateUnavailable(str(e)) from e
                        row['geometry'] = trial_geom
                    if spec['rectangle']:
                        from .spatial import grouped_tile_plan
                        K = inspect.getmodule(type(upstream)).K
                        try:
                            grouped_tile_plan(K, *geom['neural_hw'], 1, int(model.tile), geom['overlap'], True)
                        except (AttributeError, ValueError, RuntimeError) as e:
                            raise CandidateUnavailable(str(e)) from e
                    scope = static_phase_model(upstream, model, vae, device, row) if spec['static'] else contextlib.nullcontext(model)
                    with scope as trial_model:
                        row['dynamic_patcher'] = dynamic_patcher(trial_model.patcher)
                        safe_label = label.replace(' ', '-').replace('(', '').replace(')', '')
                        # Warm up the actual group shape (use frame 0 twice for group2,
                        # never count it as a measured frame). Measured IDs stay identical.
                        groups = [(0, frames[:1].expand(spec['group'], -1, -1, -1).contiguous(), True)]
                        groups += [(i, frames[i:i + spec['group']], False) for i in range(1, len(frames), spec['group'])]
                        for index, batch, warmup in groups:
                            v.interrupt()
                            math_adapter = adapter if isinstance(adapter, MathAdapter) else None
                            attention = math_adapter.attention if math_adapter else adapter
                            calls_before = attention.calls if attention else 0
                            blocks_before = math_adapter.blocks if math_adapter else 0
                            att_before = math_adapter.attentions if math_adapter else 0
                            tick = time.perf_counter()
                            if spec['group'] == 1:
                                y, detail = render_one(upstream, trial_model, vae, batch, trial_geom, adapter, spec['rectangle'])
                            else:
                                y, detail = render_group(upstream, trial_model, vae, batch, trial_geom, adapter, spec['rectangle'], spec['group'])
                            v.sync(device)
                            wall = time.perf_counter() - tick
                            count = attention.calls - calls_before if attention else None
                            if adapter:
                                expected = int(detail['tiles_per_frame']) * len(trial_model.patcher.model.visual_transformer_blocks) * len(batch)
                                if attention and (count != expected or expected <= 0):
                                    raise RuntimeError(f'Incomplete attention substitution: {count} calls, expected {expected}')
                            row['frames'].append(dict(index=index, frame_count=len(batch), warmup=warmup, wall_s=wall, actual_attention_calls=count, detail=detail))
                            if math_adapter:
                                blocks_count = math_adapter.blocks - blocks_before
                                att_count = math_adapter.attentions - att_before
                                if blocks_count != expected or att_count != expected or expected <= 0:
                                    raise RuntimeError('Incomplete compiled-math substitution')
                                row['frames'][-1].update(compiled_blocks=blocks_count, compiled_attentions=att_count)
                            if attention:
                                row['attention_validation'] = attention.validated
                            persist()
                            if not warmup:
                                for j, frame in enumerate(y):
                                    png16(root / f'frame-{index+j:02d}-{safe_label}.png', frame)
                            del y
                            v.log(f'Hardware pilot {label}: frames {index}-{index+len(batch)-1}, {wall:.3f} s' + (' (warmup)' if warmup else ''))
                        measured = [f for f in row['frames'] if not f['warmup']]
                        n = sum(f['frame_count'] for f in measured)
                        row.update(status='complete', warm_fps=n / sum(f['wall_s'] for f in measured),
                                   warm_transformer_loads=sum(f['detail'].get('explicit_transformer_load_calls', 0) for f in measured),
                                   warm_manager_s=sum(f['detail'].get('stage_host_wall_s', {}).get('model_manager', 0) for f in measured))
                except CandidateUnavailable as e:
                    row.update(status='unavailable', reason=str(e))
                except Exception as e:
                    row.update(status='failed', reason=f'{type(e).__name__}: {e}')
                    persist()
                    # Stop after a real kernel error; do not pretend the next control recovered.
                    raise
                finally:
                    persist()
            report['status'] = 'complete' if any(r['status'] == 'complete' and r['label'] not in ('A-control', 'Z-control-repeat') for r in report['trials']) else 'no_candidate_completed'
        except BaseException as e:
            report.update(status='interrupted' if v.cancellation(e) else 'failed', error=f'{type(e).__name__}: {e}')
            raise
        finally:
            persist()
            v.log('Hardware pilot report (review before sharing): ' + str(report_path))
        return ()
