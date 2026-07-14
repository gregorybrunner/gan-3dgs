"""Loss functions used for training gan-3dgs.

The main reconstruction loss combines pixel-wise L1 and SSIM terms over the entire image:

    L_rec = w_l1 * L1(rendered, gt) + w_ssim * (1 - SSIM(rendered, gt))

The loss for gan-3dgs is extended with additional terms:

    - Adversarial loss via a pluggable 'AdversarialLoss' interface.
      StyleGAN2 adv discriminator operating on
      crops aligned between (rendered, ground truth) pairs.
      The adversarial generator loss propagates into the Gaussians; the discriminator
      R1/GP update is handled separately.
    - VGG perceptual loss via 'VGGLoss', using a frozen VGG19 network on corresponding crops.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from fused_ssim import FusedSSIMMap, fused_ssim
from torchvision.models import VGG19_Weights
from torchvision.transforms import functional as TVF


# ---------------------------------------------------------------------------
# adv-discriminator interface
# ---------------------------------------------------------------------------


class VGGLoss(nn.Module):
    """VGG perceptual loss.
    
    We instantiate VGG19 once and slice its '.features' into blocks.
    """

    def __init__(self, device: torch.device | str, resize: bool = True) -> None:
        super().__init__()
        device = torch.device(device)

        vgg_feat = torchvision.models.vgg19(
            weights=VGG19_Weights.IMAGENET1K_V1
        ).features

        # Split blocks after activation before pooling
        # [:4], [4:9], [9:18], [18:27], [27:36]
        blocks = [
            vgg_feat[:4].eval(),
            vgg_feat[4:9].eval(),
            vgg_feat[9:18].eval(),
            vgg_feat[18:27].eval(),
            vgg_feat[27:36].eval(),
        ]
        for bl in blocks:
            bl.to(device)
            for p in bl.parameters():
                p.requires_grad_(False)

        self.blocks = nn.ModuleList(blocks)
        self.loss_blocks = [0, 1, 2, 3, 4]
        self.resize = bool(resize)
        self._device = device

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if input.shape[1] != 3:
            input = input.repeat(1, 3, 1, 1)
            target = target.repeat(1, 3, 1, 1)

        vgg_mean = [0.485, 0.456, 0.406]
        vgg_std = [0.229, 0.224, 0.225]
        input = TVF.normalize(input, mean=vgg_mean, std=vgg_std)
        target = TVF.normalize(target, mean=vgg_mean, std=vgg_std)

        if self.resize:
            input = F.interpolate(
                input, mode="bilinear", size=(224, 224), align_corners=False
            )
            target = F.interpolate(
                target, mode="bilinear", size=(224, 224), align_corners=False
            )

        loss = input.new_zeros(())
        x = input
        y = target
        for i, block in enumerate(self.blocks):
            x = block(x)
            y = block(y)
            if i in self.loss_blocks:
                loss = loss + F.mse_loss(x, y)
                if i == self.loss_blocks[-1]:
                    break
        return loss

class AdversarialLoss(Protocol):
    """Stateful adv-based GAN loss (the discriminator owns its own optimizer).

    Both methods receive NCHW float tensors in [0, 1] of shape (B, 3, P, P).
    'fake' carries gradients into the Gaussians, 'real' does not.
    """

    def generator_loss(
        self,
        fake: torch.Tensor,
        real: torch.Tensor,
    ) -> torch.Tensor:
        """Scalar loss to add to the 3DGS (generator) backward pass."""
        ...

    def discriminator_step(
        self,
        fake: torch.Tensor,
        real: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Update the discriminator on '(fake.detach(), real)'. Returns a dict
        of scalar tensors for logging (e.g. {"d_loss": ..., "d_real": ...})."""
        ...


# ---------------------------------------------------------------------------
# Composite training loss
# ---------------------------------------------------------------------------


@dataclass
class LossWeights:
    """Loss lambda multipliers."""

    l1_mult: float = 1.0
    ssim_mult: float = 0.2
    adv_mult: float = 0.006
    vgg_mult: float = 0.003

    # MCMC regularizers
    opacity_reg: float = 0.0 
    scale_reg: float = 0.0 


@dataclass
class LossOutputs:
    """Container for the per-step losses (all scalar tensors)."""

    total: torch.Tensor
    l1: torch.Tensor
    ssim: torch.Tensor
    adv_g: torch.Tensor
    vgg: torch.Tensor
    opacity_reg: torch.Tensor | None = None
    scale_reg: torch.Tensor | None = None
    extra: dict[str, torch.Tensor] = field(default_factory=dict)


_SSIM_C1 = 0.01 ** 2
_SSIM_C2 = 0.03 ** 2


def _ssim_fused(
    rendered: torch.Tensor,
    gt: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable SSIM via the 'fused_ssim' CUDA kernel.

    Inputs are (H, W, 3) in [0, 1]. Returns a scalar in [-1, 1]. 
    The 5-pixel border where the 11-tap Gaussian window 
    does not fully fit is excluded from the average.

    When 'mask' is provided (shape (H, W, 1), values in {0, 1}), the per-pixel
    SSIM map is multiplied by the mask before averaging. We use padding="same"
    on the masked path so the mask still aligns pixel-for-pixel with the map.
    """
    a = rendered.permute(2, 0, 1)[None].contiguous()  # (1, 3, H, W)
    b = gt.permute(2, 0, 1)[None].contiguous()
    if mask is None:
        return fused_ssim(a, b, padding="valid")
    ssim_map = FusedSSIMMap.apply(_SSIM_C1, _SSIM_C2, a, b, "same", True, 2)
    m = mask.permute(2, 0, 1)[None]                   # (1, 1, H, W)
    denom = (m.sum() * ssim_map.shape[1]).clamp_min(1.0)
    return (ssim_map * m).sum() / denom

class CompositeLoss(nn.Module):
    """Loss = w_l1 * L1(rendered, gt) + w_ssim * (1 - SSIM(rendered, gt))
            + w_adv * adv_loss.generator_loss(fake_adves, real_adves)
            + w_vgg * vgg_loss(fake_adves, real_adves)

    The discriminator update ('adv_loss.discriminator_step') must be invoked
    *separately* by the trainer, after the generator backward pass. This keeps
    G's and D's gradient graphs cleanly disjoint.
    """

    def __init__(
        self,
        adv_loss: AdversarialLoss | None = None,
        weights: LossWeights | None = None,
        vgg_loss: VGGLoss | None = None,
    ):
        super().__init__()
        self.weights = weights or LossWeights()
        self.adv_loss = adv_loss
        self.vgg_loss = vgg_loss

    def __call__(
        self,
        rendered_full: torch.Tensor,  # (H, W, 3), with grad
        gt_full: torch.Tensor,        # (H, W, 3), no grad
        fake_adves: torch.Tensor | None = None,  # (B, 3, P, P), with grad
        real_adves: torch.Tensor | None = None,  # (B, 3, P, P), no grad
        compute_adv: bool = True,
        compute_vgg: bool = True,
        mask: torch.Tensor | None = None,  # (H, W, 1) float in {0, 1}
        opacities_logit: torch.Tensor | None = None,  # raw '_params["opacities"]'
        scales_log: torch.Tensor | None = None,        # raw '_params["scales"]'
    ) -> LossOutputs:
        if mask is None:
            l1 = F.l1_loss(rendered_full, gt_full)
        else:
            # Sum-then-divide-by-mask-sum keeps the loss magnitude independent
            # of mask area; 'F.l1_loss(mean)' would divide by the full H*W*3
            # and silently downweight scenes with large masked regions.
            diff = (rendered_full - gt_full).abs() * mask
            denom = (mask.sum() * rendered_full.shape[-1]).clamp_min(1.0)
            l1 = diff.sum() / denom
        ssim = _ssim_fused(rendered_full, gt_full, mask=mask)

        zero = torch.zeros((), device=rendered_full.device, dtype=rendered_full.dtype)

        if (
            compute_adv
            and self.adv_loss is not None
            and self.weights.adv_mult > 0.0
        ):
            if fake_adves is None or real_adves is None:
                raise ValueError("adv loss requires patch tensors")
            adv_g = self.adv_loss.generator_loss(fake_adves, real_adves)
        else:
            adv_g = zero

        if (
            compute_vgg
            and self.vgg_loss is not None
            and self.weights.vgg_mult > 0.0
        ):
            if fake_adves is None or real_adves is None:
                raise ValueError("vgg loss requires patch tensors")
            vgg = self.vgg_loss(fake_adves, real_adves)
        else:
            vgg = zero

        opacity_reg_term: torch.Tensor | None = None
        scale_reg_term: torch.Tensor | None = None
        if self.weights.opacity_reg > 0.0 and opacities_logit is not None:
            opacity_reg_term = torch.sigmoid(opacities_logit).mean()
        if self.weights.scale_reg > 0.0 and scales_log is not None:
            scale_reg_term = torch.exp(scales_log).mean()

        total = (
            self.weights.l1_mult * l1
            + self.weights.ssim_mult * (1.0 - ssim)
            + self.weights.adv_mult * adv_g
            + self.weights.vgg_mult * vgg
        )
        if opacity_reg_term is not None:
            total = total + self.weights.opacity_reg * opacity_reg_term
        if scale_reg_term is not None:
            total = total + self.weights.scale_reg * scale_reg_term
        return LossOutputs(
            total=total,
            l1=l1,
            ssim=ssim,
            adv_g=adv_g,
            vgg=vgg,
            opacity_reg=opacity_reg_term,
            scale_reg=scale_reg_term,
        )
