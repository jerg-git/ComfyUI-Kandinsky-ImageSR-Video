# v0.2.3 — Adaptive Balanced Tile Overlap

- Native Blackwell Balanced overlap now flexes from 6.25% down to no less than 5%, **only if this removes whole neural tiles**. The planner chooses the highest feasible overlap achieving the smallest grid within that band.
- Avoids disproportionate slowdowns at tile-count boundaries. Example: 704x1280 input to 3927x2160 output (3928-pixel padded width) now plans 12 instead of 15 tiles: **20% less tile work, up to 25% higher tile-dominated throughput**. This is a geometry-derived estimate, not a measured v0.2.3 FPS result.
- Exact output dimensions, source conditioning, model precision, neural tile size, grid cancellation and existing seam blending remain unchanged. Every output pixel is covered by neural tiles; no frame skipping.
- Exact UHD and other geometries that cannot save tiles retain the existing layout. Custom, Efficient, Conservative, Maximum quality and portable/Ampere/Ada routes retain their original behavior. Use Custom 0.0625 for the previous fixed-overlap behavior, or Conservative if seams are visible.
- Existing compatible qualification profiles and engines are retained. No workflow edits or new dependencies. This release is based on stable v0.2.2, not the experimental transformer branch.

**Validation:** CPU geometry, blending, route selection, cache identity and continuation tests passed. The reduced overlap changes tile context, so perceptual seam quality and actual GPU throughput await field validation. Diagnostic reports and logs include the effective overlap and tile savings when applied.

Upgrade by replacing the existing custom-node folder, retaining your ComfyUI user/cache directory, and restarting ComfyUI.

For previous release details and measured RTX 40-series acceleration results, see the README and the v0.2.2 release history below.

---

# v0.2.2 — Reliable unrestricted acceleration selection

A focused RTX 30/40-series qualification and cache update, building on v0.2.1's measured acceleration gains.

## What's new

- **Unrestricted RTX 30/40-Series Speedups (Experimental)** is now a superset of the guarded policy at route selection. The exact compatible guarded winner is retained unless another unrestricted route measures faster on the same warmed sample. No minimum percentage speed gain and no numerical image-similarity limits apply in unrestricted mode. Execution, finite output, shape, catastrophic flat-output sanity and hardware checks remain mandatory. Test a short sample before longer jobs; unrestricted processing may visibly alter detail.
- **Guarded qualification:** retains v0.2.1 numerical quality limits and lowers the minimum incremental and final speed gain to 3%. Refreshes incumbent timings and repeats borderline candidate measurements; unrestricted candidates and the final head-to-head comparison use three timed samples per route.
- **Reusable profiles:** guarded and unrestricted quality policies remain separate. Unrestricted qualification establishes the compatible guarded route first, compares the final candidates, and caches the winning route against that guarded identity. Compatible v0.2.1 engines are reused when available; old profiles may require one-time requalification. If unrestricted qualification fails, the guarded route is recovered when available.
- Blackwell acceleration, Balanced scaling, adaptive grid cancellation, workflow and dependencies are unchanged. Every frame still receives full neural inference.

## Measured community performance in v0.2.1

| GPU / workload | Measured result | Comparison |
|---|---:|---|
| RTX 4080, 1408x832 to 1828x1080, INT8 ConvRot + FP16, 64 frames | 1.287 FPS delivery (~0.78 s/frame), excluding setup | 3.75x (+275%) vs tester's historical v0.1.1 timing of 2.91 s/frame; ~1.8x vs Alpha11 |
| RTX 4060 Ti, 1280x704 to 1964x1080, INT8 ConvRot | 0.552 renderer FPS with guarded PCA; 0.541 FPS delivery | 2.85x (+185%) in matched qualification vs upstream reference, not v0.1.1 |

RTX 4080: TensorRT VAE encoding and decoding both qualified with Python 3.12/CUDA 13, automatically provisioned. The tester reported no visible degradation versus Alpha11 in the selected configuration. Qualification took 175 seconds including provisioning and builds. RTX 4060 Ti: guarded PCA activated; unrestricted narrowly missed the old 5% speed gate, motivating this release. These are historical v0.2.1 measurements, not measured v0.2.2 gains or universal GPU guarantees. Renderer-only and delivery throughput are distinguished; first-time setup is excluded. No equivalent v0.1.1-to-v0.2.1 comparison is available for RTX 30-series.

## Upgrade

Replace the custom-node folder, retain your ComfyUI user/cache directory, restart ComfyUI and refresh the browser. Keep Automatic acceleration. Unrestricted remains off by default. Basic and Advanced reports are optional; they are not needed for normal acceleration.

First-time unrestricted setup may take longer because it establishes the guarded route and evaluates unrestricted candidates. A matching completed profile skips repeat qualification. A changed model, geometry, runtime, decoder precision or guarded winner may require requalification. The guarded floor is a matched benchmark selection rule, not a guarantee of identical or higher real-world FPS on every run; GPU load, thermal state, footage and startup cost can vary. If no eligible guarded accelerated route exists, unrestricted qualifies against the normal reference and may fall back. The new policy has been CPU/mock tested; native GPU qualification and perceptual quality of newly selected experimental routes remain to be field-validated.

Thanks to our RTX 4060 Ti and RTX 4080 community testers, including skyrimer3d, for their detailed reports and continued feedback.
