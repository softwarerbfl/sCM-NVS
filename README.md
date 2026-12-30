<div align="center">

# sCM-NVS

**Accelerating Diffusion-Based Novel View Synthesis via Consistency Distillation and VAE Decoder Fine-Tuning**

[Gyu Li Bae (배규리)](https://github.com/softwarerbfl)<br>
Department of Artificial Intelligence · Hanyang University

[**Model on Hugging Face**](https://huggingface.co/baegyuli/sCM-NVS) · [Quick start](#quick-start) · [Your own scene](#your-own-scene) · [Results](#results)

</div>

## Overview

sCM-NVS takes **six calibrated photos** of a scene and renders **one 832 × 480 image** from a new camera pose. The four-step student runs on one GPU. This repository contains the inference code for the final model in my master's thesis.

The model uses [FrameCrafter](https://github.com/szqwu/FrameCrafter)'s independent view encoding and camera conditioning with a [Wan2.1-VACE-1.3B](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B) backbone. Continuous-time consistency distillation (sCM) reduces generation from 50 steps to four. A LoCON-adapted VAE decoder then reconstructs the target view from the student's latent.

```mermaid
flowchart LR
    A["6 input views"] --> B["Per-view VAE encoder"]
    C["7 cameras"] --> D["Target-relative rays"]
    B --> E["4-step student"]
    D --> E
    E -->|"Target latent"| F["VAE decoder + LoCON"]
    F --> G["832 × 480 RGB"]
```

## Environment setup

Tested on Linux with Python 3.10, PyTorch 2.9.1, CUDA 13.0 and one NVIDIA RTX A6000. The model requires a CUDA GPU with native BF16 support. Peak PyTorch tensor allocation was about 7.6 GB in our single-view checks. Allow additional GPU memory for the CUDA runtime and workspaces.

```bash
git clone https://github.com/softwarerbfl/sCM-NVS.git
cd sCM-NVS
conda create -n scm-nvs python=3.10 -y
conda activate scm-nvs
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -e .
```

For CUDA 12.6 or 12.8, choose the corresponding [PyTorch 2.9.1 wheel](https://pytorch.org/get-started/previous-versions/).

## Quick start

```bash
python infer.py --example
```

Open **`results/target.png`**. The example uses the six photographs and target camera from [FrameCrafter example 1](https://github.com/szqwu/FrameCrafter/tree/ff1e09b066d703bad8ed99731c2cc75c952e14ff/examples/example1). The inputs are cached in the PyTorch Hub directory. The default seed is `42`.

### Model weights

The first run downloads [`scm_nvs.safetensors`](https://huggingface.co/baegyuli/sCM-NVS/blob/0248bda4f7db7d64cf79fc14aa57d750aa04f782/scm_nvs.safetensors) (3.18 GB) to the Hugging Face cache. This single file contains the student, NVS input projection, VAE, adapters and fixed conditioning embedding. No separate Wan download or teacher checkpoint is needed.

For offline use, [download the checkpoint](https://huggingface.co/baegyuli/sCM-NVS/resolve/0248bda4f7db7d64cf79fc14aa57d750aa04f782/scm_nvs.safetensors) in advance and add `--checkpoint /path/to/scm_nvs.safetensors` to the local scene command below.

## Your own scene

Use undistorted pinhole images of the same static scene. List the images in the same order as the first six camera rows. The seventh row specifies the desired view. No target image is required.

```bash
python infer.py \
  --images scene/0.png scene/1.png scene/2.png scene/3.png scene/4.png scene/5.png \
  --poses_npz scene/scene_data.npz \
  --seed 42 --output_dir results
```

### Camera file

| Key | Shape | Meaning |
| --- | --- | --- |
| `w2c_poses` | `(7, 4, 4)` | World-to-camera transforms in OpenCV convention, with x right, y down and z forward |
| `intrinsics` | `(7, 3, 3)` | Zero-skew camera matrices in pixels at the original resolutions |
| `orig_wh` | `(7, 2)` | Optional original width and height of each view, including the target |

```python
import numpy as np

# Stack six source cameras and then one target camera, in that order.
np.savez("scene/scene_data.npz", w2c_poses=w2c, intrinsics=K, orig_wh=sizes_wh)
```

If `orig_wh` is omitted, the source sizes are read from the images and the target uses the first image's size. The loader resizes and center-crops each view and adjusts its intrinsics. Supply the original calibration only once. If you have OpenCV camera-to-world poses, invert them with `np.linalg.inv(c2w)` before saving.

### Python API

```python
from pathlib import Path
from scm_nvs import SCMNVS

model = SCMNVS.from_pretrained()
scene = Path("scene")
images = [scene / f"{i}.png" for i in range(6)]
target = model.generate(images, scene / "scene_data.npz", seed=42)
target.save("target.png")
```

Reuse the same model for other target cameras. Each call generates a single view. A fixed seed helps reproduce a result on the same hardware and software stack.

## Results

The thesis evaluated 426 target views from 10 scenes of the DL3DV-140 SEVA O-split. Image metrics use the center 480 × 480 crop. Timing covers observation encoding through RGB decoding for one target on an RTX A6000, averaged over one target per scene.

| Model | Steps | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ | Seconds / view ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Thesis teacher | 50 | 14.88 | 0.3275 | 0.3278 | **0.1081** | 62.106 |
| Student · base decoder | 4 | 16.22 | 0.3828 | 0.3835 | 0.1740 | — |
| **Student · LoCON (C+P)** | **4** | **16.62** | **0.4012** | **0.3262** | 0.1568 | **6.317** |

The final student was **9.83× faster** than the thesis teacher. With the student latents held fixed, the decoder adapted with Charbonnier and LPIPS losses (C+P) improved all four image metrics over the base decoder. The teacher retained a lower DreamSim distance. Views with little overlap may contain plausible but inaccurate details.

These are the thesis measurements (Tables 4-2, 4-3 and 4-5). For the inference pipeline, see Figure 4 on p. 18 and Figure 6 on p. 24. Figures 10 and 11 on pp. 35 and 38 show the decoder comparison and results across scenes.

## Citation

```bibtex
@mastersthesis{bae2027scmnvs,
  author = {Bae, Gyu Li},
  title  = {Accelerating Diffusion-Based Novel View Synthesis via Consistency Distillation and {VAE} Decoder Fine-Tuning},
  school = {Hanyang University},
  year   = {2027}
}
```

## Acknowledgments

This implementation adapts the camera utilities from [FrameCrafter](https://github.com/szqwu/FrameCrafter) and the Wan modules and sampler from [Wan2.1](https://github.com/Wan-Video/Wan2.1) and [NVIDIA rCM](https://github.com/NVlabs/rcm). The example images and calibration remain hosted by FrameCrafter. See [LICENSE](LICENSE) for the Apache 2.0 terms and the [model card](https://huggingface.co/baegyuli/sCM-NVS) for checkpoint provenance.
