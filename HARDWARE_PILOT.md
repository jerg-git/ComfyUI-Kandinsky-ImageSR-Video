# Hardware and attention pilot — 0.2.0-alpha3

This is an opt-in test build based on the exact v0.1.1 production runtime, not a new Registry release. Existing production workflow, accelerated code, calibration and cache identities are unchanged. Do not upload this as a stable Registry version.

1. Back up your existing Kandinsky companion directory; replace it with this tester package (never install two copies). Restart ComfyUI. No dependency installation is performed by this test. Keep existing caches.
2. Open `workflow/kandinsky-hardware-pilot.json`. Select your existing model/VAE; enter a video path. The loader caps at 5 frames. On RTX 20-series use float16 in the LVNodes loader. Use BF16 on supported GPUs; test an INT8 checkpoint separately if needed for 8GB.
3. Select `Diagnostics only` if your Blackwell system is unexpectedly slow; queue once. The report records actual GPU, Python, PyTorch, CUDA/HIP, package versions and whether the exact pinned native setup gate is satisfied (does not attempt setup or prove it worked). For performance testing choose `All available` or a specific candidate; default target 1080p.
4. The default stacking matrix renders the same five source frames using the portable direct-target renderer: one warm-up and four measured. It runs A-control, rectangular tiles, rectangular + Kitchen, rectangular + compiled Kitchen/Sage2/SDPA, best stack + group2, best stack + static group2, and Z-control. Alpha2 individual candidates remain selectable. Group2 warms on a pair of duplicate frame 0, then measures two pairs of distinct frames. Missing optional APIs are reported and skipped. The Sage2 route selects FP16 PV on Ampere, FP8 PV with FP32+FP32 accumulation on mapped newer architectures. It is not a claim of universal Sage2++ wheel support. Sage3 here is standalone portable attention, not the optimized native segmented-graph pipeline. No frame skipping/reuse in the renders.
5. Local results in `ComfyUI/output/kandinsky_hardware_pilot/<run>/`: atomic `report.json`, matched RGB16 PNGs of measured frames. Share report JSON and quality observations only; inspect for local details before sharing. A kernel failure stops the pilot and preserves prior measurements; reopen stable production workflow to render. Missing native packages do not get installed in this experiment.

No hardware speed or quality claims are made. CPU/mock tests check interface and restoration; actual GPU tests required. The portable attention wrapper copies the verified upstream forward's globals locally; it changes only the SDPA call in scoped instances, restores on exit and counts actual calls, without global monkeypatch or upstream edits. Current native production requires exact supported ABI. This pilot does not yet port TensorRT VAE or NVFP4 to different runtimes. Next: analyze results, qualify components separately, extend accelerated VAE and transformer paths.

Rollback: restore original v0.1.1 node directory and restart; leave caches untouched.

## Alpha2: community AdaBoost follow-up

Thanks to [skyrimer3d in issue #1](https://github.com/jerg-git/ComfyUI-Kandinsky-ImageSR-Video/issues/1) for RTX 4080 measurements and the selective-compile and tile-sizing suggestions. Reported timings are community observations, not reproduced on our hardware. This pilot independently implements the techniques using our existing fingerprint-checked math helpers; it does not bundle the submitted extension.

New candidates:

- **Compiled math (SDPA):** selectively compile pure normalization, modulation, Q/K rotary embedding and residual arithmetic while leaving managed linear layers and attention dispatch outside the compiled graph.
- **Sage2 + compiled math:** same helper compilation with the explicit installed Sage2 attention kernel.
- **Tile-efficient target:** if reducing the neural height by at most 6% reduces square-tile count, render at that size and bicubic-resize to the original requested dimensions. Report both tile counts and both resolutions. This is an explicit quality/workload trade-off, not an equal-neural-resolution benchmark. Try a requested 1080p target on landscape footage to investigate the reported 1024p cliff; a reduction is not guaranteed.

For compilation, a working local PyTorch Inductor toolchain is required. First-frame time includes compilation; the measured frames are timed separately. No package installation or global upstream class monkeypatching. A real candidate failure stops this run with a saved report; rerun selecting a different candidate. No production speedups or quality guarantees until GPU measurements and visual review.

## Alpha3: exact-resolution stacking and model-management probe

Use the same 720p landscape clip at 1080p, BF16, creativity 4, overlap 0.0625. Default **All available** now excludes the lower-neural-resolution tile-efficient trade-off; that candidate is still individually selectable. Rectangular tiles retain requested neural dimensions but change tile context. Compare the four matching measured PNGs per candidate.

The fastest completed rectangular attention/compile stack in this run is reused for both group2 trials (recorded in the report); if no stack completed or a group trial is selected individually, the rectangular SDPA baseline is used. Group2 groups two frames by encode/transformer/decode phase, not by neural batch size, and does not omit any tile inference. It reports measured frame count, wall time, explicit transformer load count, manager host-wall time and actual attention/compiled block calls. Dynamic patchers still get all required per-tile model-manager calls.

The optional static group2 trial uses an independent CPU-loaded local checkpoint and ordinary ComfyUI ModelPatcher only on NVIDIA, with an ordinary BF16/FP16 single-file checkpoint and sufficient free/total VRAM. It does not rewrap or mutate the original dynamic core. The initial checkpoint reload is recorded separately; normal memory-manager calls remain in place. The delegate is unloaded and removed from ComfyUI's loaded-model list on exit. It may skip if the original patcher is static, unsupported, or headroom is insufficient. No forced bypass of the dynamic manager on low-memory hardware. This is not yet a validated resident path, nor a guarantee of concurrent VAE residency. If a real render/compile error occurs, the run stops and records the failing candidate. Do not distribute until a local GPU smoke test passes.

Alpha5: see README for the unified workflow and limitations.

Alpha5: production workflow now unified; pilot remains optional benchmarking only.
