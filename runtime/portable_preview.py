"""Opt-in production preview; stable native and portable nodes are unchanged."""
import inspect
import time
import torch
from . import portable_pilot as pilot, video as v, production as prod
from .production_controls import KandinskyImageSRUniversal
from .spatial import grouped_tile_plan

CHOICES = ('Auto (experimental)', 'Kitchen + compiled math', 'Sage2 + compiled math', 'SDPA + compiled math', 'Rectangular only')

class PortableSession:
    """A job-scoped delegate, closed by the existing production lifecycle."""
    def __init__(self, upstream, model, vae, device, geom, choice):
        self.model = model
        self.scope = None
        self.choice = choice
        self.device = device
        self.adapter = None
        self.rectangle = False
        self.group = 1
        self.row = {}
        K = inspect.getmodule(type(upstream)).K
        try:
            grouped_tile_plan(K, *geom['neural_hw'], 1, int(model.tile), geom['overlap'], True)
            self.rectangle = True
        except ValueError:
            v.log('Portable preview: no smaller exact-resolution tile plan; retaining square tiles')
        if choice != CHOICES[-1]:
            labels = ('Comfy Kitchen INT8', 'Sage2', None) if choice == CHOICES[0] else ({CHOICES[1]:'Comfy Kitchen INT8', CHOICES[2]:'Sage2', CHOICES[3]:None}[choice],)
            for label in labels:
                try:
                    if label is None:
                        attention = None
                    else:
                        kernel, origin = pilot.resolve_candidate(label, device)
                        attention = pilot.AttentionAdapter(kernel, origin)
                    candidate = pilot.MathAdapter(attention)
                    # Verify source fingerprints before attempting actual GPU compilation.
                    with candidate.phase(model.patcher.model, device):
                        pass
                    self.adapter = candidate
                    self.row['attention'] = label or 'SDPA'
                    break
                except (ImportError, AttributeError, RuntimeError, ValueError) as e:
                    if choice != CHOICES[0]:
                        raise RuntimeError('Selected portable preview stack unavailable: '+str(e)) from e
                    v.log('Portable preview: candidate unavailable: '+str(e)[:300])
            if self.adapter is None:
                v.log('Portable preview: compiled/attention source preflight unavailable; using original math')
        try:
            if pilot.dynamic_patcher(model.patcher):
                scope = pilot.static_phase_model(upstream, model, vae, device, self.row)
                try:
                    self.model = scope.__enter__()
                except pilot.CandidateUnavailable as e:
                    v.log('Portable preview: managed residency retained: '+str(e))
                else:
                    self.scope = scope
            self.group = 1 if pilot.dynamic_patcher(self.model.patcher) else 2
            v.log(f'Portable preview: rectangular={self.rectangle}, attention={self.row.get("attention", "original SDPA")}, compiled={self.adapter is not None}, group={self.group}, static_delegate={self.scope is not None}')
        except BaseException:
            self.close()
            raise

    def close(self):
        scope, self.scope = self.scope, None
        try:
            if scope is not None:
                scope.__exit__(None, None, None)
        finally:
            self.model = None
            self.adapter = None

    def render(self, upstream, vae, image, geom, progress):
        tick = time.monotonic()
        data = v.resize(image, *geom['neural_hw'])
        adapter = self.adapter
        before = (adapter.blocks, adapter.attentions, adapter.attention.calls if adapter.attention else 0) if adapter else None
        with v.quiet_loads():
            out, detail = v.grouped_candidate(upstream, self.model, vae, data, 1, geom['creativity'], geom['overlap'], v.sync, v.interrupt, v.log, conditioning_factor=geom['conditioning'], transformer_fn=adapter, rectangular=self.rectangle, group_size=self.group, progress=progress)
        if adapter:
            expected = len(image)*detail['tiles_per_frame']*len(self.model.patcher.model.visual_transformer_blocks)
            if expected <= 0 or adapter.blocks-before[0] != expected or adapter.attentions-before[1] != expected or (adapter.attention and adapter.attention.calls-before[2] != expected):
                raise RuntimeError('Incomplete preview transformer substitution; use stable node')
            if adapter.attention:
                detail['attention_validation'] = adapter.attention.validated
        out = v.resize(out, *geom['output_hw']).detach().cpu().float().contiguous()
        if tuple(out.shape) != (len(image), *geom['output_hw'], 3) or not bool(torch.isfinite(out).all()):
            raise RuntimeError('Invalid portable preview output')
        wall = time.monotonic()-tick
        return out, dict(detail, portable_preview=dict(self.row, rectangular=self.rectangle, group=self.group, compiled=adapter is not None), parent_chunk_wall_s=wall, delivery_fps=len(out)/max(wall,1e-9))

class KandinskyImageSRPortablePreview(KandinskyImageSRUniversal):
    DESCRIPTION = 'Experimental alpha4 production node. Automatic keeps the existing qualified native renderer; choose Compatibility mode to test the new portable stack. Exact target-height upscaling on GPU only. No dependency downloads for portable attention. If a kernel fails, restart the video using another stack or the stable node.'
    @classmethod
    def INPUT_TYPES(cls):
        schema = super().INPUT_TYPES()
        schema['optional']['portable_stack'] = (list(CHOICES), {'default':CHOICES[0], 'tooltip':'Experimental portable stack. Auto tries installed Kitchen, then Sage2, then SDPA with compiled math (source preflight only). Rectangular only avoids custom attention and compilation. Actual runtime failure stops the video; switch stack or use the stable node. Static residency is attempted only with sufficient VRAM.'})
        return schema

    def upscale(self, *args, portable_stack=CHOICES[0], **kwargs):
        if portable_stack not in CHOICES:
            raise ValueError('Unknown portable preview stack')
        self.preview_choice = portable_stack
        return super().upscale(*args, **kwargs)

    def _render_chunk(self, state, image, model, vae, geom, acceleration, requeue, strict_native, progress):
        if state['backend'] != 'portable' or geom['size_mode'] != 'Direct target' or geom['output_hw'] == geom['source_hw'] or torch.device(model.patcher.load_device).type != 'cuda':
            return super()._render_chunk(state, image, model, vae, geom, acceleration, requeue, strict_native, progress)
        if requeue == 0:
            if state.get('worker') is not None:
                raise RuntimeError('Unexpected worker in portable preview')
            state['worker'] = PortableSession(state['upstream'], model, vae, torch.device(model.patcher.load_device), geom, self.preview_choice)
        session = state.get('worker')
        if not isinstance(session, PortableSession) or session.choice != self.preview_choice:
            raise RuntimeError('Portable preview settings changed or session missing; restart video')
        state['portable_geometry'] = geom
        out, detail = session.render(state['upstream'], vae, image, geom, progress)
        progress(len(out),len(image))
        return out, detail, None
