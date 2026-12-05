# v0.2.0-alpha10 — Adaptive reconstruction quality (pre-release)

- Balanced target-size rendering on the qualified Blackwell native path now chooses clean 2x/4x conditioning with an optional source-preserving pre-resize; requested output resolution and neural tile count stay unchanged relative to direct target processing. Exact scales skip pre-resize. Below 2x, render directly; Maximum quality and native 1x detailing remain available.
- Adaptive grid cancellation reduces fine periodic reconstruction patterns before tile blending and output resizing. No extra neural passes. Content-based confidence, source-detail protection and correction caps are retained; production uses 15% stronger correction and a 10% lower amplitude floor than the tested prototype.
- On three RTX 5080 4K FP16 A/B runs the original correction added 1.32–1.49% warm renderer time (18–19 ms/frame), with favorable maintainer visual feedback. Revised tuning, combined policy, FP8, portrait, long Meta Batch and other GPU results remain unverified. Not a general debanding filter.
- Existing exact compatible native engine profiles can migrate without forcing calibration; runtime, checkpoint, engine and cache validation still apply. Portable/SM8.x rendering math unchanged; changed profile identity may trigger local requalification there.
- Keeps one production workflow and the alpha9b compatibility, diagnostic and bounded Windows transport improvements. No temporal residual correction in production (no visible benefit established).

GitHub pre-release; keep v0.1.1 on Registry until wider GPU validation. No new dependencies. Thanks to skyrimer3d for earlier Python fingerprint/RTX compatibility feedback.
