"""Entry point for GAN-3DGS training run.

Usage Mip-NeRF 360:
    python train.py \
        --scene_dir scene/dir \
        --output_dir output/dir \
        --config configs/mipnerf.json

Usage ScanNet++ DSLR:
    python train.py \
        --scene_dir scene/dr \
        --output_dir output/dir \
        --config configs/scannetpp.json

The dataset format is selected by `data.source` in the JSON.

Exactly one JSON file backs a run.
Missing keys in it fall back to the dataclass defaults in
'gan3dgs.config'; config files are *never merged together*.
'--scene_dir' and '--output_dir' are CLI-only and are not part of the JSON.
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

import torch
import wandb

from gan3dgs import (
    CompositeLoss,
    GaussianModel,
    ImageDataset,
    RunConfig,
    StyleGAN2PatchDiscriminator,
    Trainer,
    build_train_eval_split,
    load_scene,
)
from gan3dgs.losses import VGGLoss


def _build_loss(cfg: RunConfig) -> CompositeLoss:
    """Compose photometric + StyleGAN2 / VGG patch losses."""
    loss_cfg = cfg.trainer.loss
    adv_loss = None
    if loss_cfg.adv_every > 0 and loss_cfg.weights.adv_mult > 0.0:
        adv_loss = StyleGAN2PatchDiscriminator(
            d_resolution=loss_cfg.d_resolution,
            channel_base=loss_cfg.d_channel_base,
            channel_max=loss_cfg.d_channel_max,
            gp_loss_mult=loss_cfg.gp_loss_mult,
            lr=loss_cfg.lr_adv,
            device=cfg.trainer.system.device,
        )
    vgg_loss = None
    if loss_cfg.vgg_every > 0 and loss_cfg.weights.vgg_mult > 0.0:
        vgg_loss = VGGLoss(device=cfg.trainer.system.device)
    return CompositeLoss(
        adv_loss=adv_loss, weights=loss_cfg.weights, vgg_loss=vgg_loss
    )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GAN-3DGS run.")
    p.add_argument(
        "--scene_dir",
        type=Path,
        required=True,
        help=(
            "Path to the scene directory. For 'data.source=mipnerf', "
            "a Mip-NeRF 360-style folder with 'sparse/0/' + 'images_{k}/'. "
            "For 'data.source=scannetpp', a ScanNet++ scene root with "
            "'dslr/nerfstudio/transforms_undistorted.json' + "
            "'dslr/resized_undistorted_images/'."
        ),
    )
    p.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Path to write checkpoints, eval renders, config.json, and W&B logs.",
    )
    p.add_argument(
        "--config",
        type=Path,
        required=True,
        help=(
            "Path to the run config JSON (e.g. configs/mipnerf.json or "
            "configs/scannetpp.json). Missing keys fall back to the "
            "dataclass defaults in gan3dgs.config."
        ),
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    cfg = RunConfig.from_json(args.config)
    cfg.data.scene_dir = args.scene_dir
    run_id = uuid.uuid4().hex[:8]
    base_output_dir = args.output_dir
    unique_output_dir = base_output_dir.with_name(f"{base_output_dir.name}-{run_id}")
    cfg.trainer.output_dir = unique_output_dir

    if cfg.trainer.system.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available.")

    cfg.trainer.output_dir.mkdir(parents=True, exist_ok=True)

    # Persist the full RunConfig, same schema as the configs/ files.
    with open(cfg.trainer.output_dir / "config.json", "w") as f:
        json.dump(cfg.to_jsonable(), f, indent=2)

    wandb.init(
        mode=cfg.wandb.mode,
        entity=cfg.wandb.entity,
        project=cfg.wandb.project,
        tags=cfg.wandb.tags or None,
        name=cfg.trainer.output_dir.name,
        group=base_output_dir.name,
        dir=str(cfg.trainer.output_dir),
        config=cfg.to_jsonable(),
        settings=wandb.Settings(console="wrap", _disable_stats=False),
    )

    print(
        f"[gan-3dgs] loading scene: {cfg.data.scene_dir} "
        f"(source={cfg.data.source}, downscale x{cfg.data.downscale})"
    )
    scene = load_scene(cfg)
    train_cams, eval_cams = build_train_eval_split(cfg, scene)
    print(
        f"[gan-3dgs] scene_scale={scene.scene_scale:.3f}  "
        f"cameras: {len(scene.cameras)} total -> "
        f"{len(train_cams)} train + {len(eval_cams)} eval"
    )
    print(f"[gan-3dgs] SfM points: {scene.points3D.shape[0]}")

    train_ds = ImageDataset(train_cams)
    eval_ds = ImageDataset(eval_cams)

    model = GaussianModel(
        points=scene.points3D,
        colors_rgb_uint8=scene.points3D_rgb,
        init_opacity=cfg.trainer.model.init_opacity,
        init_scale=cfg.trainer.model.init_scale,
    )
    print(
        f"[gan-3dgs] model: {model.num_gaussians} Gaussians  "
        f"sh_degree={model.sh_degree} (max; ramped via "
        f"sh_degree_interval={cfg.trainer.model.sh_degree_interval})  "
        f"K={(model.sh_degree + 1) ** 2}"
    )

    loss = _build_loss(cfg)
    print(
        f"[gan-3dgs] adv: "
        f"{'on' if loss.adv_loss is not None else 'off'} "
        f"(every={cfg.trainer.loss.adv_every}, mult={cfg.trainer.loss.weights.adv_mult})  "
        f"vgg: "
        f"{'on' if loss.vgg_loss is not None else 'off'} "
        f"(every={cfg.trainer.loss.vgg_every}, mult={cfg.trainer.loss.weights.vgg_mult})"
    )

    trainer = Trainer(
        scene=scene,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        model=model,
        loss=loss,
        cfg=cfg.trainer,
    )
    print(f"[gan-3dgs] outputs -> {cfg.trainer.output_dir}")
    trainer.fit()


if __name__ == "__main__":
    main()
