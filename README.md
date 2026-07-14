# GAN-3DGS: Adversarial Refinement of 3D Gaussian Scenes


We present GAN-3DGS, a framework that uses an adversarial
learning objective to refine [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)
scenes. For each scene, a lightweight patch discriminator is trained from scratch
and directly supervises the rendered Gaussians alongside a perceptual loss. 
On sevenScanNet++ scenes, our method improves PSNR, SSIM, and LPIPS. 
On seven Mip-NeRF 360 scenes, our method achieves a controlled trade-off,
enhancing perceptual quality while slightly compromising reconstruction accuracy.

The method is a single-stage modification of the reconstruction objective: the
adversarial and perceptual terms flow into the Gaussians during training; the
discriminator is updated separately with an R1 penalty. There is no 2D
post-processing network, so the output is an ordinary Gaussian scene that
any 3DGS viewer can open.

You can access the 📄 [Report](docs/gan-3dgs_report.pdf), 🖼️ [Poster](docs/gan-3dgs_poster.pdf), and 📎 [Supplementary](docs/gan-3dgs_report_supplementary_material.pdf) here.

## Method

![GAN-3DGS training pipeline](docs/architecture.png)

Each step renders a training view from the Gaussians (🔥 = optimized) and, from
it, samples aligned patches against the ground-truth frame. The reconstruction
(L1 + SSIM) loss acts on the full frame. Meanwhile the frozen VGG perceptual loss (❄️)
and the StyleGAN2 patch discriminator *D<sub>φ</sub>* score on
render versus ground-truth aligned crops. The generator (adversarial) gradient flows directly
back into the Gaussians.

## Results

Across both datasets the adversarial term consistently lowers LPIPS. On
ScanNet++ it improves **all three** metrics; on Mip-NeRF 360 it trades a small
amount of PSNR/SSIM for the LPIPS gain — a near-Pareto move along the
perception–distortion curve.

<p align="center">
  <img src="docs/mipnerf_qualitative.png" width="45%">
  <img src="docs/scannet_qualitative.png" width="45%">
</p>

### ScanNet++ (7 scenes)

| Scene | PSNR ↑ base | PSNR ↑ ours | SSIM ↑ base | SSIM ↑ ours | LPIPS ↓ base | LPIPS ↓ ours |
| --- | --- | --- | --- | --- | --- | --- |
| 0a5c013435 | 22.33 | **24.04** | 0.884 | **0.893** | 0.248 | **0.229** |
| 8d563fc2cc | 24.89 | **25.05** | 0.911 | 0.911 | 0.181 | **0.165** |
| b6d73041c8 | 21.61 | **22.41** | 0.883 | **0.890** | 0.293 | **0.253** |
| bb87c292ad | 25.40 | **25.91** | 0.889 | **0.891** | 0.246 | **0.235** |
| e8ea9b4da8 | 29.25 | **30.70** | 0.932 | **0.944** | 0.200 | **0.183** |
| faba6e97d7 | 21.79 | **22.66** | 0.840 | **0.848** | 0.455 | **0.347** |
| fe1733741f | 23.23 | **23.34** | 0.832 | 0.832 | 0.290 | **0.272** |
| **Mean** | 24.07 | **24.87** | 0.882 | **0.887** | 0.273 | **0.241** |

**Mean Δ:** +0.80 dB PSNR, +0.005 SSIM, **−11.9% LPIPS**.

### Mip-NeRF 360 (7 scenes)

| Scene | PSNR ↑ base | PSNR ↑ ours | SSIM ↑ base | SSIM ↑ ours | LPIPS ↓ base | LPIPS ↓ ours |
| --- | --- | --- | --- | --- | --- | --- |
| bicycle | **25.63** | 25.45 | **0.791** | 0.782 | 0.155 | **0.145** |
| bonsai | **33.22** | 32.66 | **0.952** | 0.948 | 0.116 | **0.111** |
| counter | **29.72** | 29.31 | **0.922** | 0.915 | 0.131 | 0.131 |
| garden | **27.37** | 27.31 | **0.868** | 0.863 | 0.085 | **0.082** |
| kitchen | **32.36** | 32.08 | **0.935** | 0.932 | 0.090 | 0.090 |
| room | **32.16** | 32.12 | **0.931** | 0.928 | 0.144 | **0.143** |
| stump | 27.17 | **27.33** | 0.806 | **0.807** | 0.130 | **0.123** |
| **Mean** | **29.66** | 29.47 | **0.886** | 0.882 | 0.122 | **0.118** |

**Mean Δ:** −0.20 dB PSNR, −0.004 SSIM, **−3.2% LPIPS**.

## Installation

Python dependencies are managed with [uv](https://docs.astral.sh/uv/); the
StyleGAN2 discriminator uses custom CUDA ops that are JIT-compiled at first run,
so a CUDA toolchain (`nvcc` / `CUDA_HOME`) must also be on the path.

```bash
# 1. CUDA toolchain (provides nvcc / CUDA_HOME for the StyleGAN2 ops)
conda create -n gan-3dgs python=3.12
conda activate gan-3dgs

# 2. Python deps (torch cu124, gsplat built from source, etc.)
uv sync
```

`gsplat` (v1.5.3), a pure-Python COLMAP reader, and `fused-ssim` are built from
source on first sync; expect the initial install to take a few minutes. Run
everything through `uv run` inside the activated conda env, e.g.
`uv run python train.py ...`.

## Data

Two dataset formats are supported, selected by `data.source` in the config.

**Mip-NeRF 360** (`source: "mipnerf"`) — a COLMAP scene:

```
<scene_dir>/
  sparse/0/          # COLMAP cameras + points (bin or txt)
  images_4/          # downscaled RGB (downscale factor set in the config)
```

**ScanNet++ DSLR** (`source: "scannetpp"`) — the undistorted nerfstudio export:

```
<scene_dir>/dslr/
  nerfstudio/transforms_undistorted.json   # OpenGL c2w poses + PINHOLE intrinsics
  resized_undistorted_images/              # RGB
  resized_anon_masks/                      # anonymization masks (optional)
  colmap/points3D.{bin,txt}                # SfM init (falls back to random if absent)
```

## Training

```bash
uv run python train.py \
    --scene_dir /path/to/scene \
    --output_dir results/my_run \
    --config configs/mipnerf.json
```

`--config` is required and is the single source of truth for the run. Four
reference configs are provided:

| config | dataset | description |
| --- | --- | --- |
| `configs/mipnerf.json` | Mip-NeRF 360 | GAN-3DGS (adversarial + VGG) |
| `configs/mipnerf_baseline.json` | Mip-NeRF 360 | plain 3DGS baseline |
| `configs/scannetpp.json` | ScanNet++ | GAN-3DGS (adversarial + VGG) |
| `configs/scannetpp_baseline.json` | ScanNet++ | plain 3DGS baseline |

Each baseline is identical to its GAN counterpart with the adversarial and VGG
weights set to zero, so the two isolate exactly the effect of the adversarial
refinement. Checkpoints, eval renders, and the resolved config are written to
`--output_dir`; the final checkpoint is `<output_dir>/checkpoints/final.pt`.

### Experiment tracking

Runs log to [Weights & Biases](https://wandb.ai). Set `wandb.mode` in the config
(or the `WANDB_MODE` env var) to `"online"`, `"offline"`, or `"disabled"`. Leave
`wandb.entity` as `null` to use your own default entity.

## Exporting to `.ply`

Convert a trained checkpoint to a standard 3DGS `.ply` (viewable in SuperSplat,
the gsplat viewer, Brush, etc.):

```bash
uv run python scripts/export_ply.py results/my_run/checkpoints/final.pt -o scene.ply
```

## License

The original code in this repository is released under the **MIT License**
(see [`LICENSE`](LICENSE)).

The code under [`generator/`](generator/) is derived from NVIDIA's
[StyleGAN2-ADA](https://github.com/NVlabs/stylegan2-ada-pytorch) and is governed
by the **NVIDIA Source Code License** (see [`generator/LICENSE`](generator/LICENSE)),
which permits **research / non-commercial use only**. That restriction applies
to any use of this repository that includes the discriminator.

## Acknowledgements

This work builds on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
and [gsplat](https://github.com/nerfstudio-project/gsplat), the StyleGAN2
discriminator from [StyleGAN2-ADA](https://github.com/NVlabs/stylegan2-ada-pytorch),
and takes methodological inspiration from [GANeRF](https://github.com/barbararoessle/ganerf).
Evaluated on the [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) and
[ScanNet++](https://kaldir.vc.in.tum.de/scannetpp/) datasets.
