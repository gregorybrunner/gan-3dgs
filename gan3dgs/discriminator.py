"""
StyleGAN2 patch discriminator + adversarial loss with R1.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from generator.stylegan2 import Discriminator


def _set_requires_grad(module: nn.Module, requires_grad: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(requires_grad)


class StyleGAN2PatchDiscriminator(nn.Module):
    """StyleGAN2 patch-discriminator wrapper.

    Owns the StyleGAN2 `Discriminator` and its dedicated RMSprop optimizer
    Exposes:

      - 'generator_loss(fake, real)':
          scalar adversarial loss to add to the 3DGS backward pass.
          D parameters are frozen during this call so the G backward never
          accumulates D gradients.

      - 'discriminator_step(fake_detached, real)':
          unfreezes D, computes 'loss_D = D_real + D_fake + gp_loss_mult * R1',
          backprops, and steps RMSprop. Returns a dict of detached scalars
          for logging.

    Both methods take 4D tensors of shape (B, 3, P, P) in [0, 1].
    """

    def __init__(
        self,
        d_resolution: int = 64,
        channel_base: int = 16384,
        channel_max: int = 512,
        num_fp16_res: int = 4,
        conv_clamp: int = 256,
        mbstd_group_size: int = 4,
        lr: float = 1e-3,
        gp_loss_mult: float = 0.2,
        img_channels: int = 3,
        device: torch.device | str = "cuda",
    ):
        super().__init__()
        self.d_resolution = int(d_resolution)
        self.gp_loss_mult = float(gp_loss_mult)
        self.img_channels = int(img_channels)

        self.discriminator = Discriminator(
            c_dim=0,
            img_resolution=self.d_resolution,
            img_channels=self.img_channels,
            channel_base=channel_base,
            channel_max=channel_max,
            num_fp16_res=num_fp16_res,
            conv_clamp=conv_clamp,
            block_kwargs={},
            mapping_kwargs={},
            epilogue_kwargs={"mbstd_group_size": mbstd_group_size},
        ).to(device)

        self.optimizer = torch.optim.RMSprop(
            self.discriminator.parameters(), lr=float(lr)
        )

    @staticmethod
    def _to_pn1(x_01: torch.Tensor) -> torch.Tensor:
        """Map [0, 1] -> [-1, 1] (StyleGAN2 input convention)."""
        return x_01 * 2.0 - 1.0

    def _assemble(self, rgb: torch.Tensor) -> torch.Tensor:
        """Build the D input tensor (B, 3, P, P), mapping RGB [0,1]->[-1,1]."""
        return self._to_pn1(rgb)

    def _run_d(self, x_pn1: torch.Tensor) -> torch.Tensor:
        """Tile (N, 3, H, W) into (N*K, 3, P, P) sub-patches and run D once.

        K = (H / d_resolution) * (W / d_resolution). 
        Output shape is (N*K, 1), one logit per sub-patch.
        """
        _, c, h, w = x_pn1.shape
        if self.d_resolution < h or self.d_resolution < w:
            x_pn1 = (
                x_pn1.contiguous()
                .unfold(2, self.d_resolution, self.d_resolution)
                .unfold(3, self.d_resolution, self.d_resolution)
                .permute(0, 2, 3, 1, 4, 5)
                .reshape(-1, c, self.d_resolution, self.d_resolution)
            )
        return self.discriminator(x_pn1)

    # ---- generator side --------------------------------------------------

    def generator_loss(
        self,
        fake: torch.Tensor,
        real: torch.Tensor,
    ) -> torch.Tensor:
        """Non-saturating G loss.

        'real' is unused here, kept in the signature for the protocol.
        """
        del real
        _set_requires_grad(self.discriminator, False)
        pred_fake = self._run_d(self._assemble(fake))
        return F.softplus(-pred_fake).mean()

    # ---- discriminator side ----------------------------------------------

    def discriminator_step(
        self,
        fake: torch.Tensor,
        real: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """One D update step with R1 on reals.

        Combines D_real + D_fake + gp_loss_mult * R1 into a single backward
        pass. Returns detached scalars for logging.
        """
        _set_requires_grad(self.discriminator, True)
        self.optimizer.zero_grad(set_to_none=True)

        # R1 needs grads of D's logits w.r.t. its real input. We build a fresh
        # leaf from the assembled RGB real so the dataset GT is never poked.
        real_in = (
            self._assemble(real).detach().clone().requires_grad_(True)
        )
        fake_in = self._assemble(fake.detach())

        pred_real = self._run_d(real_in)
        pred_fake = self._run_d(fake_in)

        r1_grads = torch.autograd.grad(
            outputs=[pred_real.sum()],
            inputs=[real_in],
            create_graph=True,
            only_inputs=True,
        )[0]
        r1_penalty = r1_grads.square().sum(dim=[1, 2, 3]).mean() / 2

        loss_d_real = F.softplus(-pred_real).mean()
        loss_d_fake = F.softplus(pred_fake).mean()
        loss_d = loss_d_real + loss_d_fake + self.gp_loss_mult * r1_penalty

        loss_d.backward()
        
        self.optimizer.step()

        return {
            "d_loss": loss_d.detach(),
            "d_real": loss_d_real.detach(),
            "d_fake": loss_d_fake.detach(),
            "d_r1": r1_penalty.detach(),
        }
