"""Training loop for the gan-3dgs pipeline.

Per step:

    1. Sample one random training camera.
    2. Render the full view with 'render_full' (with grad).
    3. Compute photometric L1 + (1 - SSIM) on the full image.
    4. Crop 'n_patches' aligned random patches.
    5. Add adv / VGG terms.
    6. Backward, optimizer step, and zero_grad on the Gaussian parameters.
    7. Update Discriminator.
    8. Periodically: render eval views, log PSNR / SSIM / LPIPS, save renders and checkpoint.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import wandb
from gsplat.strategy import DefaultStrategy, MCMCStrategy
from PIL import Image as PILImage
from torchmetrics.functional.image import (
    peak_signal_noise_ratio,
    structural_similarity_index_measure,
)
from torchmetrics.image import LearnedPerceptualImagePatchSimilarity
from tqdm import tqdm

from .config import TrainerConfig
from .dataset import ImageDataset
from .gaussians import MAX_SH_DEGREE, GaussianModel
from .losses import CompositeLoss
from .data import Scene
from .rendering import RenderOutput, random_patch_crops, render_full


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_nchw(image_hwc: torch.Tensor) -> torch.Tensor:
    """(H, W, 3) -> (1, 3, H, W), the layout torchmetrics expects."""
    return image_hwc.permute(2, 0, 1)[None]


def _save_rgb(rgb: torch.Tensor, path: Path) -> None:
    """rgb: (H, W, 3) float in [0, 1]."""
    arr = (rgb.detach().clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    PILImage.fromarray(arr).save(path)


def _to_wandb_image(rgb: torch.Tensor) -> wandb.Image:
    """rgb: (H, W, 3) float in [0, 1]."""
    arr = (rgb.detach().clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return wandb.Image(arr)


def _means_lr_at_step(step: int, cfg: TrainerConfig, base_lr: float) -> float:
    """Exponential decay of the means LR."""
    decay_steps = cfg.optim.means_lr_decay_steps
    if decay_steps <= 0:
        return base_lr
    t = min(1.0, step / decay_steps)
    return float(base_lr * (cfg.optim.means_lr_decay_factor ** t))


def _sh_degree_at_step(step: int, sh_degree_interval: int) -> int:
    """SH curriculum: one new SH band every 'sh_degree_interval'
    steps, capped at 'MAX_SH_DEGREE'."""
    if sh_degree_interval <= 0:
        return MAX_SH_DEGREE
    return min(step // sh_degree_interval, MAX_SH_DEGREE)


def _build_strategy(
    cfg: TrainerConfig, scene_scale: float
) -> tuple[DefaultStrategy | MCMCStrategy, dict]:
    """Construct the densification strategy + its running state."""
    name = cfg.densifier.strategy.lower()
    if name == "default":
        strategy = DefaultStrategy(**asdict(cfg.densifier.default))
        state = strategy.initialize_state(scene_scale=scene_scale)
        return strategy, state
    if name == "mcmc":
        strategy = MCMCStrategy(**asdict(cfg.densifier.mcmc))
        state = strategy.initialize_state()
        return strategy, state
    raise ValueError(
        f"Unknown densifier.strategy={cfg.densifier.strategy!r} "
        "(expected 'default' or 'mcmc')."
    )


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class Trainer:
    def __init__(
        self,
        scene: Scene,
        train_dataset: ImageDataset,
        eval_dataset: ImageDataset,
        model: GaussianModel,
        loss: CompositeLoss,
        cfg: TrainerConfig,
    ):
        seed = cfg.system.seed
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            
        self.scene = scene
        self.train_ds = train_dataset
        self.eval_ds = eval_dataset
        self.model = model
        self.loss = loss
        self.cfg = cfg

        self.train_ds.reseed(seed)
        self.eval_ds.reseed(seed + 1)

        self.device = torch.device(cfg.system.device)
        self.model.to(self.device)

        # Per-parameter Adam, with the canonical 3DGS LRs.
        self.optimizers: dict[str, torch.optim.Adam] = self.model.make_optimizers(
            cfg.optim.gaussian_lr, scene.scene_scale
        )
        self._means_base_lr = float(self.optimizers["means"].param_groups[0]["lr"])

        self.strategy, self.strategy_state = _build_strategy(cfg, scene.scene_scale)
        self.strategy.check_sanity(self.model.params, self.optimizers)
        # If the chosen strategy uses absolute gradients (AbsGS), gsplat must
        # be told to accumulate them on 'info["means2d"].absgrad'.
        self._absgrad = bool(
            isinstance(self.strategy, DefaultStrategy) and self.strategy.absgrad
        )

        # Background generator, decoupled from the global RNG so changing the bg
        # mode never disturbs the training-camera shuffle order.
        self._bg_gen = torch.Generator(device=self.device).manual_seed(seed + 2)

        # Patch generator on GPU for fast `randint` when sampling crops.
        self._patch_gen = torch.Generator(device=self.device).manual_seed(seed + 3)

        cfg.output_dir.mkdir(parents=True, exist_ok=True)

        self._wandb_run = wandb.run

        self._eval_lpips = LearnedPerceptualImagePatchSimilarity(
            net_type="alex", normalize=True
        ).to(self.device)
        self._eval_lpips.eval()

        self.step = 0

    def _log_lrs(self) -> dict[str, float]:
        """Log every Gaussian-parameter optimizer's LR."""
        out: dict[str, float] = {}
        for name, opt in self.optimizers.items():
            out[f"lr/{name}"] = float(opt.param_groups[0]["lr"])
        return out

    def _log_checkpoint_artifact(self, ckpt_path: Path) -> None:
        if wandb.run is None:
            return
        art = wandb.Artifact(
            name=f"{self.cfg.output_dir.name}-checkpoint-{self.step:07d}",
            type="checkpoint",
            metadata={"step": int(self.step)},
        )
        art.add_file(str(ckpt_path))
        wandb.log_artifact(art)

    def _log_eval_renders_artifact(self, save_dir: Path) -> None:
        if wandb.run is None:
            return
        if not save_dir.exists():
            return
        art = wandb.Artifact(
            name=f"{self.cfg.output_dir.name}-eval-renders-{self.step:07d}",
            type="eval_renders",
            metadata={"step": int(self.step)},
        )
        art.add_dir(str(save_dir))
        wandb.log_artifact(art)

    # ---- core step --------------------------------------------------------

    def train_step(self) -> dict[str, float]:
        cfg = self.cfg
        device = self.device

        idx = self.train_ds.random_index()
        cam, gt_cpu, mask_cpu = self.train_ds.get(idx)
        gt = gt_cpu.to(device, non_blocking=True).float() / 255.0
        mask = None
        if mask_cpu is not None:
            mask = (
                mask_cpu.to(device, non_blocking=True).float() / 255.0
            ).unsqueeze(-1)  # (H, W, 1)

        sh_degree_to_use = _sh_degree_at_step(
            self.step, cfg.model.sh_degree_interval
        )

        adv_enabled = (
            cfg.loss.adv_every > 0
            and self.loss.adv_loss is not None
            and cfg.loss.weights.adv_mult > 0.0
        )
        vgg_enabled = (
            cfg.loss.vgg_every > 0
            and self.loss.vgg_loss is not None
            and cfg.loss.weights.vgg_mult > 0.0
        )
        adv_active = (
            adv_enabled
            and self.step >= cfg.loss.adv_start_iter
            and (self.step % cfg.loss.adv_every == 0)
        )
        vgg_active = (
            vgg_enabled
            and self.step >= cfg.loss.vgg_start_iter
            and (self.step % cfg.loss.vgg_every == 0)
        )

        out: RenderOutput = render_full(
            self.model,
            cam,
            background=cfg.rendering.background,
            rasterize_mode=cfg.rendering.rasterize_mode,
            bg_generator=self._bg_gen,
            absgrad=self._absgrad,
            sh_degree=sh_degree_to_use,
        )

        fake_patches: torch.Tensor | None = None
        real_patches: torch.Tensor | None = None
        crops = None
        if adv_active or vgg_active:
            crops = random_patch_crops(
                out.rgb,
                gt,
                patch_size=cfg.loss.patch_size,
                n_patches=cfg.loss.n_patches,
                generator=self._patch_gen,
            )
            fake_patches, real_patches = crops.fake_rgb, crops.real_rgb

        # Discriminator update on the same aligned reals as VGG loss.
        if adv_active:
            d_log = self.loss.adv_loss.discriminator_step(
                fake_patches.detach(),
                real_patches,
            )
        else:
            d_log = {}

        loss_out = self.loss(
            out.rgb,
            gt,
            fake_patches,
            real_patches,
            compute_adv=adv_active,
            compute_vgg=vgg_active,
            mask=mask,
            opacities_logit=self.model.params["opacities"],
            scales_log=self.model.params["scales"],
        )

        self.strategy.step_pre_backward(
            params=self.model.params,
            optimizers=self.optimizers,
            state=self.strategy_state,
            step=self.step,
            info=out.info,
        )

        loss_out.total.backward()

        means_lr = _means_lr_at_step(self.step, cfg, self._means_base_lr)
        self.optimizers["means"].param_groups[0]["lr"] = means_lr
        for opt in self.optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)

        if isinstance(self.strategy, DefaultStrategy):
            self.strategy.step_post_backward(
                params=self.model.params,
                optimizers=self.optimizers,
                state=self.strategy_state,
                step=self.step,
                info=out.info,
                packed=False,
            )
        else: # MCMC
            self.strategy.step_post_backward(
                params=self.model.params,
                optimizers=self.optimizers,
                state=self.strategy_state,
                step=self.step,
                info=out.info,
                lr=means_lr,
            )

        with torch.no_grad():
            psnr_train = float(peak_signal_noise_ratio(out.rgb, gt, data_range=1.0))

        log: dict[str, float] = {
            "total": float(loss_out.total),
            "l1": float(loss_out.l1),
            "ssim": float(loss_out.ssim),
            "adv_g": float(loss_out.adv_g),
            "vgg": float(loss_out.vgg),
            "psnr": psnr_train,
            "num_gaussians": float(self.model.num_gaussians),
            "sh_degree": float(sh_degree_to_use),
            **{k: float(v) for k, v in d_log.items()},
        }
        if loss_out.opacity_reg is not None:
            log["opacity_reg"] = float(loss_out.opacity_reg)
        if loss_out.scale_reg is not None:
            log["scale_reg"] = float(loss_out.scale_reg)
        return log

    # ---- evaluation -------------------------------------------------------

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        if len(self.eval_ds) == 0:
            return {}
        psnrs: list[float] = []
        ssims: list[float] = []
        lpipss: list[float] = []
        self._eval_lpips.reset()

        sh_degree_to_use = _sh_degree_at_step(
            self.step, self.cfg.model.sh_degree_interval
        )

        save_dir = self.cfg.output_dir / "eval" / f"step_{self.step:07d}"
        for i in range(len(self.eval_ds)):
            # '_' to discard the mask
            cam, gt_cpu, _ = self.eval_ds.get(i)
            gt = gt_cpu.to(self.device, non_blocking=True).float() / 255.0
            out = render_full(
                self.model,
                cam,
                background="black",  # deterministic bg for eval metrics
                rasterize_mode=self.cfg.rendering.rasterize_mode,
                sh_degree=sh_degree_to_use,
            )
            # LPIPS expects values in [0, 1] (we set 'normalize=True'); clamp
            # any small overshoot from rasterization for safety.
            rendered_nchw = _to_nchw(out.rgb).clamp(0.0, 1.0)
            gt_nchw = _to_nchw(gt)

            psnrs.append(
                float(peak_signal_noise_ratio(out.rgb, gt, data_range=1.0))
            )
            ssims.append(
                float(
                    structural_similarity_index_measure(
                        rendered_nchw, gt_nchw, data_range=1.0
                    )
                )
            )
            lpipss.append(float(self._eval_lpips(rendered_nchw, gt_nchw)))

            if i < self.cfg.system.save_eval_renders:
                stem = Path(cam.name).stem
                _save_rgb(out.rgb, save_dir / f"{stem}_render.png")
                _save_rgb(gt, save_dir / f"{stem}_gt.png")
        return {
            "eval/psnr": float(np.mean(psnrs)),
            "eval/ssim": float(np.mean(ssims)),
            "eval/lpips": float(np.mean(lpipss)),
        }

    # ---- checkpointing ----------------------------------------------------

    def save_checkpoint(self, path: Path | None = None) -> Path:
        if path is None:
            path = self.cfg.output_dir / "checkpoints" / f"step_{self.step:07d}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "step": self.step,
            "model": self.model.state_dict(),
            "optimizers": {
                name: opt.state_dict() for name, opt in self.optimizers.items()
            },
            "config": self.cfg.to_jsonable(),
            "scene_scale": self.scene.scene_scale,
            "scene_center": self.scene.scene_center.tolist(),
            "num_gaussians": self.model.num_gaussians,
        }
        # Optionally persist the discriminator weights for post-hoc viz.
        if self.cfg.training.save_discriminator and self.loss.adv_loss is not None:
            payload["discriminator"] = self.loss.adv_loss.state_dict()
        torch.save(payload, path)
        return path

    # ---- main loop --------------------------------------------------------

    def fit(self) -> None:
        cfg = self.cfg
        pbar = tqdm(
            range(1, cfg.training.num_steps + 1), desc="train", dynamic_ncols=True
        )
        ema_loss = None
        ema_psnr = None
        t0 = time.perf_counter()
        for step in pbar:
            self.step = step
            log = self.train_step()
        
            ema_loss = log["total"] if ema_loss is None else 0.99 * ema_loss + 0.01 * log["total"]
            ema_psnr = log["psnr"] if ema_psnr is None else 0.99 * ema_psnr + 0.01 * log["psnr"]
            pbar.set_postfix(
                loss=f"{ema_loss:.4f}",
                psnr=f"{ema_psnr:.2f}",
                ngs=f"{int(log['num_gaussians'])}",
                lr=f"{self.optimizers['means'].param_groups[0]['lr']:.2e}",
                sh=f"{int(log['sh_degree'])}",
            )

            if step % cfg.training.log_every == 0:
                payload = {f"train/{k}": v for k, v in log.items()}
                payload["train/iter_per_sec"] = step / (time.perf_counter() - t0)
                payload.update(self._log_lrs())
                wandb.log(payload, step=step)

            if cfg.training.eval_every > 0 and step % cfg.training.eval_every == 0:
                ev = self.evaluate()
                if ev:
                    wandb.log(ev, step=step)
                if ev:
                    pbar.write(
                        f"[step {step:>6d}] eval PSNR={ev['eval/psnr']:.3f}  "
                        f"SSIM={ev['eval/ssim']:.4f}  "
                        f"LPIPS={ev['eval/lpips']:.4f}"
                    )

                # Log a small set of images alongside the eval metrics.
                # Same N train + eval views rendered with the same (black) bg.
                if self.cfg.system.save_eval_renders > 0:
                    with torch.no_grad():
                        imgs: dict[str, wandb.Image] = {}
                        sh_degree_to_use = _sh_degree_at_step(
                            self.step, cfg.model.sh_degree_interval
                        )
                        train_save_dir = (
                            self.cfg.output_dir / "train_renders"
                            / f"step_{self.step:07d}"
                        )
                        n_eval = min(
                            self.cfg.system.save_eval_renders, len(self.eval_ds)
                        )
                        for i in range(n_eval):
                            cam, gt_cpu, _ = self.eval_ds.get(i)
                            gt = gt_cpu.to(self.device, non_blocking=True).float() / 255.0
                            out = render_full(
                                self.model,
                                cam,
                                background="black",
                                rasterize_mode=self.cfg.rendering.rasterize_mode,
                                sh_degree=sh_degree_to_use,
                            )
                            stem = Path(cam.name).stem
                            imgs[f"eval/render/{stem}"] = _to_wandb_image(out.rgb)
                            imgs[f"eval/gt/{stem}"] = _to_wandb_image(gt)
                        n_train = min(
                            self.cfg.system.save_eval_renders, len(self.train_ds)
                        )
                        for i in range(n_train):
                            cam, gt_cpu, _ = self.train_ds.get(i)
                            gt = gt_cpu.to(self.device, non_blocking=True).float() / 255.0
                            out = render_full(
                                self.model,
                                cam,
                                background="black",
                                rasterize_mode=self.cfg.rendering.rasterize_mode,
                                sh_degree=sh_degree_to_use,
                            )
                            stem = Path(cam.name).stem
                            imgs[f"train/render/{stem}"] = _to_wandb_image(out.rgb)
                            imgs[f"train/gt/{stem}"] = _to_wandb_image(gt)
                            _save_rgb(out.rgb, train_save_dir / f"{stem}_render.png")
                            _save_rgb(gt, train_save_dir / f"{stem}_gt.png")
                        if imgs:
                            wandb.log(imgs, step=step)
                        # Upload the on-disk subset of eval PNGs as an artifact too.
                        save_dir = self.cfg.output_dir / "eval" / f"step_{self.step:07d}"
                        self._log_eval_renders_artifact(save_dir)

            if cfg.training.save_every > 0 and step % cfg.training.save_every == 0:
                p = self.save_checkpoint()
                pbar.write(f"[step {step:>6d}] saved checkpoint -> {p}")
                self._log_checkpoint_artifact(p)

        # Final save
        if cfg.training.save_every > 0 or cfg.training.save_final:
            p = self.save_checkpoint(self.cfg.output_dir / "checkpoints" / "final.pt")
            self._log_checkpoint_artifact(p)
            pbar.write(f"[done] final checkpoint -> {p}")
        wandb.finish()
