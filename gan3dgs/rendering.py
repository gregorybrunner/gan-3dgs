"""Render a 'GaussianModel' from a 'Camera' via 'gsplat.rasterization',
and crop aligned (rendered, GT) patches for the discriminator/VGG loss.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

import gsplat

from .gaussians import MAX_SH_DEGREE, GaussianModel
from .data import Camera


BackgroundMode = Literal["random", "white", "black"]


def _make_background(
    mode: BackgroundMode,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Return a (1, 1, 3) RGB background tensor in [0, 1], ready to broadcast
    against an (H, W, 3) image. We composite the background manually after rasterization.
    """
    if mode == "random":
        if generator is None:
            return torch.rand((1, 1, 3), device=device)
        return torch.rand((1, 1, 3), generator=generator, device=device)
    if mode == "white":
        return torch.ones((1, 1, 3), device=device)
    if mode == "black":
        return torch.zeros((1, 1, 3), device=device)
    raise ValueError(f"Unknown background mode: {mode!r}")


@dataclass
class RenderOutput:
    """Output of one full-image render.

    - 'rgb': (H, W, 3) float in [0, 1] (post-clamp to keep losses well-defined).
    - 'alpha': (H, W) float in [0, 1], accumulated opacity.
    - 'info': gsplat's auxiliary dict (radii, conics, etc.)
    """

    rgb: torch.Tensor
    alpha: torch.Tensor
    info: dict


def render_full(
    model: GaussianModel,
    camera: Camera,
    background: BackgroundMode | torch.Tensor = "random",
    rasterize_mode: Literal["classic", "antialiased"] = "antialiased",
    bg_generator: torch.Generator | None = None,
    absgrad: bool = False,
    sh_degree: int = MAX_SH_DEGREE,
) -> RenderOutput:
    """Rasterize the full camera view.

    Returns RGB+alpha. The output is the gradient-attached tensor straight
    from 'gsplat.rasterization', so backpropping through it updates the model.
    """
    if sh_degree < 0 or sh_degree > MAX_SH_DEGREE:
        raise ValueError(
            f"sh_degree must be in [0, {MAX_SH_DEGREE}], got {sh_degree}"
        )
    device = model.means.device
    cam = camera.to(device)

    if isinstance(background, torch.Tensor):
        bg = background.to(device).reshape(1, 1, 3)
    else:
        bg = _make_background(background, device, generator=bg_generator)

    out, alphas, info = gsplat.rasterization(
        means=model.means,
        quats=model.quats,
        scales=model.scales,
        opacities=model.opacities,
        colors=model.sh_coeffs,
        viewmats=cam.viewmat[None],   # (1, 4, 4)
        Ks=cam.K[None],               # (1, 3, 3)
        width=cam.width,
        height=cam.height,
        sh_degree=sh_degree,
        render_mode="RGB",
        rasterize_mode=rasterize_mode,
        packed=False,
        absgrad=absgrad,
    )
    # out: (1, H, W, 3) for "RGB".
    rgb_raw = out[0, ..., :3]
    alpha = alphas[0, ..., 0]
    # Composite the background manually: rgb = fg + bg * (1 - alpha).
    # 'alpha[..., None]' broadcasts (H, W) -> (H, W, 1) against bg (1, 1, 3).
    rgb = (rgb_raw + bg * (1.0 - alpha[..., None])).clamp(0.0, 1.0)
    return RenderOutput(rgb=rgb, alpha=alpha, info=info)


@dataclass
class PatchCrops:
    """Aligned (rendered, GT) patches for the discriminator / VGG losses.

    All tensors are NCHW.

    - 'fake_rgb': (B, 3, P, P) with gradients into the Gaussians.
    - 'real_rgb': (B, 3, P, P) no gradients; co-located with 'fake_rgb'.
                  Used both as the reals the D is trained on and by the
                  paired VGG perceptual loss.
    """

    fake_rgb: torch.Tensor
    real_rgb: torch.Tensor


def random_patch_crops(
    rendered: torch.Tensor,
    gt: torch.Tensor,
    patch_size: int,
    n_patches: int,
    generator: torch.Generator | None = None,
) -> PatchCrops:
    """Take 'n_patches' random aligned patches from a rendered + GT pair.

    The same crop locations are applied to 'rendered' and 'gt', 
    so the discriminator always compares corresponding image regions.

    Inputs:
        rendered: (H, W, 3) float in [0, 1], with gradients.
        gt:       (H, W, 3) float in [0, 1], no gradients.
    """
    if rendered.shape != gt.shape:
        raise ValueError(
            f"rendered {tuple(rendered.shape)} and gt {tuple(gt.shape)} must match"
        )

    H, W, _ = rendered.shape

    if H < patch_size or W < patch_size:
        raise ValueError(
            f"patch_size={patch_size} exceeds the rendered image ({H}x{W}); "
            f"lower loss.patch_size or use a finer data.downscale."
        )

    device = rendered.device
    if generator is None:
        ys = torch.randint(0, H - patch_size + 1, (n_patches,), device=device)
        xs = torch.randint(0, W - patch_size + 1, (n_patches,), device=device)
    else:
        ys = torch.randint(
            0, H - patch_size + 1, (n_patches,), generator=generator, device=device
        )
        xs = torch.randint(
            0, W - patch_size + 1, (n_patches,), generator=generator, device=device
        )

    fakes, reals = [], []
    for i in range(n_patches):
        y, x = int(ys[i]), int(xs[i])
        fakes.append(rendered[y : y + patch_size, x : x + patch_size, :])
        reals.append(gt[y : y + patch_size, x : x + patch_size, :])

    fake = torch.stack(fakes, dim=0).permute(0, 3, 1, 2).contiguous()  # (B, 3, P, P)
    real = torch.stack(reals, dim=0).permute(0, 3, 1, 2).contiguous()  # (B, 3, P, P)

    return PatchCrops(fake_rgb=fake, real_rgb=real)
