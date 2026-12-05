# Kandinsky ImageSR Video for ComfyUI

Full-neural video upscaling and same-resolution detailing using [Kandinsky ImageSR 2.0 Prune 2.7B](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B). Independent LVNodes companion: one workflow, VHS Meta Batch, audio and hardware-adaptive acceleration. Every frame receives neural inference.

## v0.2.0-alpha10 (GitHub pre-release)

- **Cleaner reconstruction on qualified Blackwell native:** Balanced uses source-preserving integer-scale planning, and adaptive phase-selective grid cancellation reduces repeating neural artifacts before tile blending. No extra neural inference. Maximum quality and native 1x detailing remain available.
- The FP16 grid-correction prototype added 18–19 ms/frame (1.32–1.49% warm renderer overhead) in three RTX 5080 A/B tests. The slightly stronger production correction, combined scaling policy, FP8, portrait and long Meta Batch behavior are not yet GPU-validated. This is not a universal debanding filter.
- Retains alpha9b's improved Python fingerprint compatibility, opt-in reports, isolated experimental Ampere/Ada acceleration and bounded Windows transport. Portable/SM8.x quality math is unchanged. Keep v0.1.1 on Registry until wider validation.

## Installation / upgrade

1. Extract into `ComfyUI/custom_nodes/ComfyUI-Kandinsky-ImageSR-Video` (replace the previous node folder; do not retain duplicate node copies). Keep your ComfyUI user/cache directory.
2. Install [LVNodes Kandinsky ImageSR PyTorch nodes](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B/tree/main/comfyui) (`ComfyUI-Kandinsky-ImageSR`, not MLX) and [VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) with FFmpeg. The supplied workflow also uses [Impact Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack) and [RES4LYF](https://github.com/ClownsharkBatwing/RES4LYF) for input selection and path entry.
3. Reuse or download the models manually:

| Model | Place in |
|---|---|
| [kandinsky_imagesr_2.0_2.7B.safetensors](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B/resolve/main/kandinsky_imagesr_2.0_2.7B.safetensors) | `ComfyUI/models/diffusion_models/` |
| [ae.safetensors](https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors) | `ComfyUI/models/vae/` |

Use the BF16 checkpoint for the qualified Blackwell route. On lower VRAM try the upstream [INT8 checkpoint](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B/resolve/main/kandinsky_imagesr_2.0_2.7B_int8_convrot.safetensors) with updated LVNodes; it uses its own transformer kernels. On pre-Ampere GPUs select float16 in LVNodes. Low-VRAM and older-GPU results are not guaranteed. Models and other custom nodes are not automatically downloaded.

4. Restart ComfyUI, refresh the browser, and open [the production workflow](workflow/kandinsky-production.json).

## Quick start

Choose Video Input Method 1 for a local path (paste the full path) or 2 for upload. Keep the shared selector connected to both image and video_info switches. Connect the direct built-in VAELoader for native setup. Leave loader AUDIO disconnected; the upscaler passes audio to Video Combine on the final chunk. Use Source FPS unless you intend to change playback speed and audio pitch (no frame interpolation).

| Setting | Recommended starting point |
|---|---|
| Output resolution | Specified output height, 2160p (4K); preserves aspect ratio |
| Based on upscale factor | 1x detailing, 2x or 4x |
| Creativity | 4 |
| Tile overlap | Balanced (6.25%) |
| Acceleration | Automatic (recommended) |
| Decoder precision | FP8 (Fast, default); FP16 if visible tonal banding (native only) |
| VHS frames per batch | 16; increase only with sufficient RAM |

**Balanced target processing (qualified Blackwell native):** select the largest clean 2x or 4x conditioning without downscaling either source dimension. For noninteger scales at or above 2x, resize to floor(target/factor) before the normal target interpolation; exact integer targets skip the extra resize. Below 2x use direct target with 2x conditioning. Below-source requests remain direct. Native 1x detailing uses internal 2x reconstruction and area downsampling. Maximum quality can supersample at the next native scale and downsample, sometimes nearly doubling processing time. Grid cancellation is content-adaptive and enabled on the native path, including detailing; to temporarily disable it set `KANDINSKY_GRID_CANCEL=0` before launching ComfyUI (Windows BAT: `set KANDINSKY_GRID_CANCEL=0`).

### Performance and memory

Keep VHS previews hidden/paused, switch away from ComfyUI during rendering if possible, dock or close Job History, and avoid playing media thumbnails. Judge warm completed-frame throughput, not startup-inclusive averages. Previous RTX 5080 720p → 4K native runs measured about 0.75–0.77 FPS warm node delivery, not a guarantee for alpha10 or other hardware. Maximum quality may cost extra tiles. Larger Meta Batches reduce boundary overhead, not neural frame latency. 4K FP32 RGB alone is about 95 MiB/frame, plus input, worker, encoder and system memory. Start at 8–16 frames for 16 GB RAM, 16–32 for 32 GB, 64 for 64 GB; reduce if paging/allocation failures occur.

## Acceleration and compatibility

| Mode / hardware | Behavior |
|---|---|
| Qualified Blackwell (SM120, BF16 model, supported runtime) | NVFP4 + Sage3 + TensorRT-RTX + graphs. Tested predecessor on RTX 5080 Windows Portable. |
| Ampere/Ada Automatic (eligible SM8.x, at least 8 GiB VRAM) | Isolated experimental qualification of VAE, transformer and staging candidates; accepts only matched speed/quality-screened improvement. No live 30/40-series validation of alpha9b/alpha10. |
| Compatibility mode / other GPUs | Optimized portable; installed Kitchen, Sage2 or SDPA when qualified. |
| Safe mode | Conservative original portable processing. |

Allow trusted downloads enables verified private runtime dependencies (TensorRT, ONNX, Sage wheels) where applicable. Disable for local-only setup. No shared Python package upgrades, driver changes or SHARP dependency. First use or changed configuration may take minutes to qualify; use a representative clip with at least six frames. Existing exact compatible native profiles migrate with normal checkpoint/runtime/engine checks; SM8.x identities may requalify. Cached engines and compatible dependency installations are retained where possible. Decoder precision profiles are separate. Normal worker startup and graph warm-up still occur. Automatic may safely fall back before delivery; no mid-video backend switching. Other platforms and fresh setup remain subject to upstream/runtime support.

## Troubleshooting

- Slow? Hide previews and check the selected backend and actual completed-frame rate. Use Automatic with a direct model/VAE loader on eligible hardware.
- Setup fails? Try Compatibility mode. Close ComfyUI before running `reset_setup.bat` (Windows Portable) or `reset_setup.py --user <ComfyUI/user> --level setup` with ComfyUI Python. Setup-only reset retains compatible engines/dependencies. Do not upgrade shared packages to fix a private runtime.
- For bugs enable **Generate diagnostic report** (default OFF), run a short representative clip, and share the latest `production-...-report.zip` in `ComfyUI/output/kandinsky_imagesr_video_reports/`. Failed runs attempt partial reports. Includes runtime, geometry, routing, fingerprints and timings; review before sharing. No automatic upload.
- The optional QuietNoise Queue Manager guard prioritizes recognized VHS continuations. If jobs interleave, queue sequentially; restart cancelled videos from the beginning.

## Credits and history

See [UPSTREAM_SOURCES.md](UPSTREAM_SOURCES.md), [LICENSE](LICENSE) and [RELEASE_NOTES.md](RELEASE_NOTES.md). Model checkpoints, upstream nodes and third-party wheels retain their own terms. Thanks to skyrimer3d for RTX compatibility feedback. Alpha6 introduced unified routing and bounded transport; alpha9–9b added experimental older-RTX qualification and diagnostics; v0.1.1 remains the Registry beta. The optional [hardware pilot](HARDWARE_PILOT.md) is not required for normal use.
