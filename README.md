# Kandinsky ImageSR Video for ComfyUI

Full-neural video upscaling and same-resolution detailing with [Kandinsky ImageSR 2.0 Prune 2.7B](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B). An independent LVNodes companion with one hardware-adaptive workflow, VHS Meta Batch support and audio passthrough. Every frame receives neural inference.

## Quality comparisons

Before (left) and after (right) frames from video processing. Click any image to view the original 3840 × 2160 comparison.

**Interview footage, facial detail and fabric, refined lens blur, clean text upscaling**

[![Interview footage, facial detail and fabric: before on left, after on right](docs/comparisons/clip2-comparison_0001.jpg)](docs/comparisons/clip2-comparison_0001.jpg?raw=true)

**Sloth fur and tree texture, refined lens blur**

[![Sloth fur and tree texture: before on left, after on right](docs/comparisons/clip3-comparison_0002.jpg)](docs/comparisons/clip3-comparison_0002.jpg?raw=true)

<details>
<summary>More comparison frames</summary>

**Stage lighting, hair and costume detail, refined lens blur, clean text upscaling**

[![Stage lighting, hair and costume detail: before on left, after on right](docs/comparisons/clip1-comparison_0001.jpg)](docs/comparisons/clip1-comparison_0001.jpg?raw=true)

**Bird feathers and foliage, preserved motion blur, refined lens blur**

[![Bird feathers and foliage: before on left, after on right](docs/comparisons/clip3-comparison_0001.jpg)](docs/comparisons/clip3-comparison_0001.jpg?raw=true)

</details>

<!-- VIDEO COMPARISON: paste the GitHub user-attachments video URL here on its own line, outside this comment. -->

## v0.2.3

- Blackwell Balanced overlap: reduce nominal 6.25% only when a lower overlap (at least 5%) removes whole neural tiles. Exact output size, precision and model unchanged. Custom, Efficient, Conservative, Maximum quality and portable paths retain their original behavior.

- RTX 30/40-series: automatic, locally qualified TensorRT VAE, transformer, staging, PCA, selective Ada FP8 and CUDA graph speedups. Optional unrestricted numerical quality screening, off by default.
- Blackwell: qualified native NVFP4/Sage3/TensorRT acceleration, source-preserving Balanced scaling and adaptive grid cancellation.
- Expanded Python/CUDA compatibility, isolated dependency setup, reusable acceleration profiles and optional diagnostic reports.

See [release notes](RELEASE_NOTES.md) for details and validation limits.

**RTX 40-series performance:** In v0.2.1, an RTX 4080 tester measured 1.287 FPS delivery (~0.78 s/frame), excluding qualification, versus a historical 2.91 s/frame in v0.1.1 on the same 1408x832 to 1828x1080 workload: **3.75x throughput (+275%)**, with no visible degradation reported versus Alpha11. An RTX 4060 Ti achieved 2.85x matched throughput versus the upstream reference at 1964x1080 with guarded PCA active. These are measured v0.2.1 results, not new v0.2.3 benchmarks or universal guarantees. See [release notes](RELEASE_NOTES.md).

## Installation / upgrade

1. Extract into `ComfyUI/custom_nodes/ComfyUI-Kandinsky-ImageSR-Video`. Replace the previous node folder rather than keeping duplicates. Keep the ComfyUI user/cache directory.
2. Install [LVNodes Kandinsky ImageSR PyTorch nodes](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B/tree/main/comfyui) (`ComfyUI-Kandinsky-ImageSR`, not MLX), [VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) and FFmpeg. The supplied workflow also uses [Impact Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack) and [RES4LYF](https://github.com/ClownsharkBatwing/RES4LYF).
3. Place the model files in the following directories:

| Model | Directory |
|---|---|
| [kandinsky_imagesr_2.0_2.7B.safetensors](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B/resolve/main/kandinsky_imagesr_2.0_2.7B.safetensors) | `ComfyUI/models/diffusion_models/` |
| [ae.safetensors](https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors) | `ComfyUI/models/vae/` |

Use BF16 for qualified Blackwell native acceleration. On lower VRAM, try the upstream [INT8 ConvRot checkpoint](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B/resolve/main/kandinsky_imagesr_2.0_2.7B_int8_convrot.safetensors) with current LVNodes. On pre-Ampere GPUs select float16 in LVNodes. Models and other custom nodes are not automatically downloaded.

4. Restart ComfyUI, refresh the browser, and open [the production workflow](workflow/kandinsky-production.json).

## Quick start

Choose Video Input Method 1 for a local path or 2 for upload. Keep the shared selector connected to both image and video_info switches. Connect a direct built-in VAELoader for native setup. Leave loader AUDIO disconnected; the upscaler passes audio to Video Combine on the final chunk. Source FPS preserves playback speed (no frame interpolation).

| Setting | Recommended starting point |
|---|---|
| Output resolution | Specified output height; preserves aspect ratio |
| Based on upscale factor | 1x detailing, 2x or 4x |
| Creativity | 4 |
| Tile overlap | Balanced (6.25%; native Blackwell flexes to 5% only to save tiles) |
| Acceleration | Automatic |
| Target quality | Balanced |
| Decoder precision | FP8 (Fast, default); try FP16 if visible tonal banding. Ada FP16 excludes FP8 challengers. |
| VHS frames per batch | 16; adjust for available RAM |

## Acceleration and quality

| Hardware / mode | Behavior |
|---|---|
| Qualified Blackwell (SM120, BF16, supported runtime) | Native NVFP4, Sage3, TensorRT and graph acceleration. |
| Eligible RTX 30/40-series Automatic (SM8.x, at least 8 GiB VRAM) | Local matched speed and quality qualification of supported VAE, transformer and staging candidates. Includes PCA, eligible Ada FP8 and CUDA graphs; only faster passing combinations are selected. |
| Compatibility / other GPUs | Optimized portable route with qualified installed attention backends. |
| Safe | Conservative original portable processing. |

**Allow trusted downloads:** Permits checksum-verified private runtime setup where applicable. Automatic TensorRT RTX/ONNX provisioning covers supported x64 Windows/Linux CPython 3.10–3.14 and CUDA 12/13 combinations (Linux glibc 2.28+). No shared package upgrades, driver changes or SHARP dependency. Unsupported configurations may fall back. Native execution has not been verified on every combination.

**Setup and caching:** First qualification can take several minutes; use a representative short clip (at least six frames recommended). Matching completed profiles skip benchmarking. New input/output geometry, model, runtime, precision or quality policy can require qualification; compatible engines may be reused. Normal worker startup and warm-up still occur. Automatic may fall back before delivery, without switching backend mid-video.

**Unrestricted RTX 30/40-Series Speedups (Experimental):** Off by default. Bypasses numerical similarity gates on eligible Automatic routes, while retaining shape, finite-output, gross flat-frame collapse, execution and speed checks. May introduce visual artifacts or alter details; test a short sample first. Guarded and unrestricted profiles are separate. Unrestricted has no minimum percentage speed gain and retains the exact compatible guarded winner unless a different route measures faster in the matched comparison. Guarded requires a 3% gain. First-time unrestricted qualification can take longer; completed matching profiles skip repeat benchmarks. Actual FPS can vary. No effect on Blackwell. Guarded mode uses real-frame RMSE/P99/max limits of 1.5%/6%/60%, outlier coverage of 0.2% above 15% error, worst 16x16 patch RMSE of 10%, and gradient RMSE/P99/max limits of 1.5%/6%/30%. These are provisional numerical screens, not perceptual guarantees.

**Balanced scaling (qualified Blackwell native):** Uses clean 2x or 4x conditioning without downscaling source dimensions where applicable; pre-resizes noninteger targets at or above 2x. Below 2x uses direct target processing with 2x conditioning. Maximum quality can supersample and cost more tiles. Adaptive grid cancellation is enabled on the native path, including detailing; set `KANDINSKY_GRID_CANCEL=0` before launching ComfyUI to disable it temporarily.

## Performance and memory

Hide or pause previews and judge warm completed-frame throughput rather than startup-inclusive rates. 4K FP32 RGB alone uses about 95 MiB/frame, before input, worker and encoder memory. Start with 8–16 frames per batch for 16 GB system RAM, 16–32 for 32 GB, and up to 64 for 64 GB; reduce if paging or allocation failures occur. Larger Meta Batches reduce boundary overhead but not neural frame latency.

## Diagnostics and troubleshooting

- **Basic diagnostic report (instant):** Off by default. Records normal production timings, hardware, routing and logs without a separate benchmark pass.
- **Advanced benchmark report (requires extra time):** Off by default. Includes Basic diagnostics, detailed qualification metrics and timings. Not required for acceleration. Matching completed profiles are reused; Advanced may retry incomplete qualification. A 30-minute worker limit protects setup, with saved-incumbent recovery where available.
- Report ZIPs are saved under `ComfyUI/output/kandinsky_imagesr_video_reports/`. They contain logs/JSON, not media; review before sharing. Failed runs attempt partial reports. No automatic upload.
- If setup fails, try Compatibility mode. To reset setup, close ComfyUI and run `reset_setup.bat` (Windows Portable) or `reset_setup.py --user <ComfyUI/user> --level setup` using ComfyUI Python. Setup-only reset retains compatible engines/dependencies.
- If using QuietNoise Queue Manager and jobs interleave, queue sequentially; restart cancelled videos from the beginning.

See [UPSTREAM_SOURCES.md](UPSTREAM_SOURCES.md), [LICENSE](LICENSE), [RELEASE_NOTES.md](RELEASE_NOTES.md), and the optional [hardware pilot](HARDWARE_PILOT.md). Thanks to our community testers for their performance and compatibility reports.
