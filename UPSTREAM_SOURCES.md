# Upstream sources and notices

Independent integration; no third-party model checkpoints, upstream source trees or third-party binary wheels are bundled.

- [Kandinsky ImageSR 2.0](https://github.com/kandinskylab/kandinsky-image-sr) / [base model](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0): Kandinsky Lab, MIT. The inference design and conditioning originate here.
- [Pruned model and PyTorch ComfyUI nodes](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B): lvladikov, MIT; see upstream [LICENSE](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B/blob/main/LICENSE) and [NOTICE](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B/blob/main/NOTICE). Installed LVNodes implementation is used at runtime; qualification checks actual source and checkpoint identity.
- [FLUX.1-schnell VAE](https://huggingface.co/black-forest-labs/FLUX.1-schnell): Black Forest Labs, Apache-2.0; obtained separately.
- [ComfyUI](https://github.com/Comfy-Org/ComfyUI), [VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite), QuietNoise Queue Manager: external host/integration projects. Queue guard adapted from [jerg-git/ComfyUI-SHARP-VR-Video](https://github.com/jerg-git/ComfyUI-SHARP-VR-Video), distributed under GPL-3.0. SHARP itself is not a dependency.
- [PyTorch](https://github.com/pytorch/pytorch), [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen), [SageAttention](https://github.com/thu-ml/SageAttention), [Comfy-Org wheels](https://github.com/Comfy-Org/wheels), [ONNX](https://github.com/onnx/onnx) and [NVIDIA TensorRT-RTX](https://developer.nvidia.com/tensorrt-rtx): external compute packages. Optional downloads are version/hash pinned in `private_runtime.py` and `sage_setup.py`; their own licenses and notices apply.

The bundled `runtime_data/universal_decoder_v1.bin` contains derived PCA bases and scalar activation peaks, not video frames, clip paths, model checkpoints or hardware-specific engines. It is intended for the tested pruned Kandinsky model and conventional FLUX VAE. The full upstream weights are required separately.

The included project license is GPL-3.0, consistent with the queue-guard source project's licensing. Upstream model licenses are separate.

- Community experiment inspiration: [skyrimer3d, issue #1](https://github.com/jerg-git/ComfyUI-Kandinsky-ImageSR-Video/issues/1). The pilot implements selective compilation and tile-size experiments independently; no contributor source archive is redistributed.
