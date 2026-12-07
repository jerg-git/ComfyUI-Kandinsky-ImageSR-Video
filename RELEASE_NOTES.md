# v0.2.1 — Faster, hardware-adaptive video upscaling

This release consolidates the v0.2.0 alpha series into one production workflow, with particular improvements for RTX 30/40-series GPUs. Every frame still receives full neural reconstruction.

## What's new

- **RTX 30/40-series acceleration:** Automatic qualification of compatible TensorRT VAE encoding/decoding, optimized transformer attention, compiled math and GPU staging. Includes local PCA decoder compression, selective FP8 decoding on supported Ada GPUs, and CUDA graph replay where beneficial. The fastest qualifying combination is selected automatically; results vary by hardware and workload.
- **No diagnostic setup required:** Eligible acceleration paths qualify in normal Automatic mode. Basic and Advanced reports remain optional; both are off by default.
- **More flexible quality screening:** Updated guarded numerical thresholds and an off-by-default **Unrestricted RTX 30/40-Series Speedups (Experimental)** option. Unrestricted mode bypasses numerical similarity limits, not hardware, execution, output sanity or speed checks. It may introduce visual artifacts: test a short sample before longer jobs.
- **Expanded runtime compatibility:** Isolated, checksum-verified TensorRT RTX and ONNX provisioning for supported x64 Windows/Linux CPython 3.10–3.14 and CUDA 12/13 combinations (Linux glibc 2.28+). Fixed Python 3.12/CUDA 13 compatibility and a PCA export tensor-lifecycle issue. No shared Python dependency upgrades.
- **Blackwell image quality:** Source-preserving Balanced scaling and adaptive grid-artifact cancellation on the qualified native path, retained from the alpha series. Existing Blackwell acceleration code is unchanged from Alpha12g.
- **Setup and reliability:** Compatible engines are reused where possible, completed profiles skip repeat qualification, and failed candidates retain or recover a qualifying incumbent. Improved stage-specific diagnostics and partial reports.

## RTX 40-series performance versus v0.1.1

- **Measured historical improvement (RTX 4080): approximately 100–108% higher throughput (2.0–2.08x).** On the same 1408x832 to 1828x1080 workload, the community tester reported 2.91 s/frame in v0.1.1 versus 1.40–1.46 s/frame in earlier v0.2.0 alphas, before TensorRT VAE acceleration was available on their installation.
- **Conditional v0.2.1 projection: approximately +240% throughput (3.4x) versus v0.1.1 on that RTX 4080 workload** if its newly available TensorRT VAE paths deliver the same incremental gain as the RTX 4060 Ti's matched test (12.98 s to 7.62 s for four frames, or 1.70x). This would correspond to about 0.86 s/frame instead of 2.91 s/frame. This is an illustrative cross-GPU extrapolation, not a measured v0.2.1 benchmark or a guaranteed result. PCA or other optional accelerations may add gains if they qualify; no extra gain is assumed in this projection.
- **Measured matched reference (RTX 4060 Ti): approximately 2.74x throughput (+174%) versus the upstream reference**, not versus v0.1.1. Different comparison baselines should not be conflated.

These figures concern rendering throughput, excluding first-time qualification; actual end-to-end performance varies with GPU, model, resolution, runtime and selected acceleration path. No comparable v0.1.1-to-v0.2.1 measurement is available for RTX 30-series hardware.

## Upgrading

Replace the previous custom-node folder with this release, keep the ComfyUI user/cache directory, restart ComfyUI and refresh the browser. Open the supplied `workflow/kandinsky-production.json` if you need the updated controls. Use Automatic acceleration; enable trusted downloads only if you accept private verified dependency provisioning.

A first qualification or changed model, geometry, runtime, decoder precision or quality policy may take several minutes. Matching completed profiles reuse their selected route. Guarded and unrestricted profiles are separate. For a new configuration, use a short representative clip first.

## Validation and limitations

Earlier community builds achieved up to approximately **2.74x matched acceleration over the upstream reference on an RTX 4060 Ti** at 1964x1080 output, with no visible degradation reported for the selected route. This is a historical matched benchmark, not a guaranteed v0.2.1 speedup. PCA export/build execution was subsequently confirmed on that card; activation under the revised default quality policy and unrestricted mode has not yet been field-validated. The broader runtime matrix has been selection-tested, not GPU-tested in every environment. FP8 and CUDA graph replay may provide no benefit on some GPUs and are not selected when slower. Other configurations may fall back to portable processing.

Thanks to the RTX 4060 Ti and RTX 4080 community testers, including skyrimer3d, for their detailed reports and compatibility feedback.
