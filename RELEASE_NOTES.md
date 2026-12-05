# v0.2.0-alpha9b — RTX compatibility and diagnostic improvements

- Fix Python 3.12/3.13 AST fingerprint discrepancy without relaxing upstream arithmetic checks. Thanks to skyrimer3d for identifying the issue.
- Permit upstream quantized checkpoints to qualify independent full FP16 TensorRT VAE acceleration; retain their quantized transformer kernels and screen compiled math against original arithmetic.
- Automatically retry older RTX profiles under a new cache identity. Existing Blackwell native cache identity and bounded transport are preserved.
- Opt-in diagnostic ZIP now includes runtime versions, source fingerprints, quantization, routing/rejection reasons and actual decoder execution.
- Experimental pre-release: no live RTX 30/40-series validation. First compatible job may spend minutes qualifying. Subsequent compatible jobs reuse accepted profiles.

# v0.2.0-alpha9a — opt-in diagnostic reporting

- Added Generate diagnostic report (default OFF) to the production node and sample workflow. Applies to native, SM8.x, portable and Safe mode; no launch-file changes needed. Existing environment override remains supported.
- Report ZIPs are local; normal engine/qualification caches remain independent. No neural optimization changes. Exact alpha9 cache identities retained for the diagnostics-only update.
- CPU/mock validation only; Ampere/Ada GPU acceleration remains experimental.

# v0.2.0-alpha9 (experimental community/private test)

- Independent isolated SM8.x acceleration: FP16 TensorRT VAE encode/decode, optional calibrated reduced decoder, INT8 FFNs, compatible CUDA graphs, GPU staging and attention alternatives.
- Automatic selection requires actual accelerator execution, numerical output screening and a final matched warm renderer gain of at least 10%. Explicit fallback when unavailable or slower.
- Persistent exact-configuration qualification and portable choice caches. First setup can take minutes; subsequent compatible jobs skip benchmarking, not normal worker startup.
- Preserves all 34 native Blackwell profile hash inputs and the alpha6 bounded transport.
- No live older-GPU validation yet. Experimental pre-release only; do not claim measured speedups.

## Previous
# v0.2.0-alpha6 (pre-release)

## v0.2.0-alpha6 — unified production preview

**Windows transport hotfix:** native output uses a bounded two-frame file-backed staging buffer and ordinary CPU output tensors. Exact float32 output is unchanged. Large Meta Batches still require RAM for the complete output tensor.

Use **`workflow/kandinsky-production.json`** on every GPU. Automatic is the default. Qualified Blackwell keeps the established NVFP4 + Sage3 + TensorRT renderer; other setups qualify the portable stack on the first source frame, preferring installed Comfy Kitchen INT8, then Sage2, then compiled SDPA, rectangular/original math, or original PyTorch. Compatibility mode forces portable; Safe mode forces conservative PyTorch. No additional portable dependencies are downloaded. Explicit attention preference applies only to portable. If native setup fails safely before delivery, Automatic attempts portable; no backend switching after delivery. CUDA context/restore/cancellation failures stop. Factor-based 2x/4x jobs use source tile interpolation; same-resolution detailing retains the previous implementation. Static residency remains memory gated and ordinary checkpoint only; quantized weights keep upstream layers.

Maintainer RTX 5080 alpha4 reported 0.67 FPS at 720p to 1080p portable production; alpha3 pilot measured 0.529 vs 0.207 FPS. Not a promise for other GPUs. Alpha5 native routing completed the first 100-frame chunk on RTX 5080; alpha6 fixes the subsequent Windows transport failure. Alpha6 awaits live Windows validation. Older NVIDIA and AMD remain community validation targets. Keep v0.1.1 on Registry; publish alpha6 as a GitHub pre-release after smoke testing.


# v0.2.0-alpha3 — Experimental portable stacking pilot only

- Stacks rectangular tiling with Kitchen/Sage2/compiled SDPA at exact requested neural resolution.
- Tests two-frame stage grouping and a separately loaded, memory-gated static transformer delegate.
- Five source frames by default; four matched measured PNGs, manager/load-call telemetry and paired controls.
- Retains individual alpha2 candidates, but removes the lower-resolution trade-off from the default matrix.
- Stable production remains v0.1.1. GPU qualification pending; no dependency installs.

# v0.2.0-alpha2 — Experimental hardware pilot only

- Adds selective compiled math with SDPA or Sage2, and a bounded tile-efficient rendering comparison.
- Credits skyrimer3d, issue #1; reported RTX 4080 results are not independently GPU-verified.
- Production remains v0.1.1, with no changes to existing execution or cache identities.
- Targeted CPU/mock tests only; GPU compile, quality and speed validation outstanding.

# v0.1.1 — LVNodes compatibility hotfix

- Fixes `NoneType` / `load_device` when recent LVNodes defers creation of the model patcher until `ready(vae)`; existing eager loaders continue to work.
- Isolated native workers now load upstream sibling modules correctly and use the upstream plain-linear option, preserving strict BF16 native validation. No global change to LVNodes or ComfyUI settings.
- Upstream INT8/FP8 checkpoints use their own portable kernels; dynamic streaming is respected. RTX 20-series users should choose float16 in the LVNodes loader. For 8 GB VRAM, consider the upstream INT8 checkpoint.
- Existing validated caches from v0.1.0 are eligible for exact-identity migration; changes to installed upstream/model/runtime still require normal qualification.
- No changes to native acceleration algorithms, calibration, output settings or diagnostic defaults. Older-GPU and fresh newer-LVNodes native GPU execution still require live testing.

# v0.1.0 — Initial public beta

- Full-neural video upscaling and detailing in one workflow, with automatic target-resolution conditioning, dynamic tile-aware Balanced and Maximum quality supersampling, and aspect-ratio preservation.
- Isolated acceleration setup for qualified Windows Blackwell systems: NVFP4, Sage3, TensorRT-RTX VAE and CUDA Graphs. Compatible runtime/engine caches reused; no SHARP requirement or shared package modifications.
- Bundled universal decoder calibration from 209 sampled tiles across 30 videos; no per-video decoder fitting. FP8 default and optional FP16 high precision share the same PCA basis, with separately cached engines. FP16 may reduce banding at an estimated 7–8% longer processing time in prior paired tests.
- Sample workflow with a shared Path/Upload input selector, full-path text box, and RAM guidance. Manual model installation documented with direct download links.
- Practical hover help on all 19 inputs, including conditional controls.
- Intrinsic 2x/area-downsample native detailing, plus portable compatibility rendering.
- Persistent Meta Batch workers, shared FP32 output buffers, FPS presets, audio, progress, RAM guidance and opt-in local diagnostic reports (off by default). VHS previews hidden by default.
- Optional QuietNoise queue-continuation guard; no upstream file edits. Consecutive Kandinsky Meta Batch queueing verified.

Measured on RTX 5080: about 0.75–0.77 warm node FPS for 720p → 4K with settings in the README. Other hardware/runtime combinations, clean standalone native setup, final packaged precision switching and mixed-project queue/cancellation stress tests remain unverified. Beta, not a guarantee of artifact-free output or equal speed at all settings.

Latest matched warm renderer results: 720p → 1200p Balanced 1.550 FPS (6 tiles); 720p → 4K Balanced 0.768 FPS (12 tiles), Maximum quality 0.395 FPS (24 tiles); 1080p → 4K Maximum quality 0.769 FPS (12 tiles). Maximum quality is optional and content-dependent.

Alpha4: see README section Alpha4 portable production preview for scope, usage and limitations.
