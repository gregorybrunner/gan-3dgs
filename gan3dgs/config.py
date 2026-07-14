"""Run / trainer configuration with proper nested structure and JSON I/O.

The full configuration tree is:

    RunConfig
      data:    DataConfig                 (downscale, every_n_eval, scene_dir)
      wandb:   WandbConfig                (entity, project)
      trainer: TrainerConfig
        training:  TrainingScheduleConfig (num_steps, eval_every, ...)
        model:     ModelConfig            (sh_degree_interval, init_opacity)
        loss:      LossConfig             (weights, gp_loss_mult, lr_adv,
                                           patch_size, n_patches)
        optim:     OptimConfig            (gaussian_lr, means_lr_decay_*)
        densifier: DensifierConfig        (strategy)
        rendering: RenderingConfig        (background, rasterize_mode)
        system:    SystemConfig           (seed, device, save_eval_renders)
        output_dir: Path                  (set programmatically from CLI)

Loading a run is 'RunConfig.from_json(path)'. 
JSON file is the source of truth for a run. Missing keys at any level fall back to
the dataclass defaults defined in this file, so partial files work, but
the user file is never silently merged with another config file.
"""

from __future__ import annotations

import json
from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

from .gaussians import GaussianLRConfig
from .losses import LossWeights


# ---------------------------------------------------------------------------
# Trainer-side sub-configs
# ---------------------------------------------------------------------------


@dataclass
class TrainingScheduleConfig:
    """Training loop schedule and checkpointing intervals."""
    num_steps: int = 30_000
    eval_every: int = 2_000
    save_every: int = 5_000
    log_every: int = 50
    save_final: bool = True
    save_discriminator: bool = False


@dataclass
class ModelConfig:
    """Initial Gaussian-splatting parameters from the SfM point cloud."""
    sh_degree_interval: int = 1000
    init_opacity: float = 0.1
    init_scale: float = 1.0


@dataclass
class LossConfig:
    """Generator-side loss weights + discriminator + patch-sampling settings."""

    weights: LossWeights = field(default_factory=LossWeights)
    # R1 gradient-penalty weight on Discriminator
    gp_loss_mult: float = 0.2
    # RMSprop learning rate on Discriminator
    lr_adv: float = 1e-3

    # StyleGAN2 Discriminator 
    d_resolution: int = 64
    d_channel_base: int = 2048
    d_channel_max: int = 64

    # Patch sampling for the disc / VGG losses.
    patch_size: int = 256
    n_patches: int = 4
    
    # 1 = every step; 0 = off
    adv_every: int = 1
    vgg_every: int = 1
    
    # Warmup: skip adv until step >= adv_start_iter
    adv_start_iter: int = 0
    vgg_start_iter: int = 0


@dataclass
class OptimConfig:
    """Per-parameter Gaussian LR + means-LR exponential decay schedule."""

    gaussian_lr: GaussianLRConfig = field(default_factory=GaussianLRConfig)
    means_lr_decay_steps: int = 30_000
    means_lr_decay_factor: float = 0.01


@dataclass
class DefaultStrategyConfig:
    """Mirror of 'gsplat.strategy.DefaultStrategy''s constructor arguments."""

    prune_opa: float = 0.005
    grow_grad2d: float = 0.0002
    grow_scale3d: float = 0.01
    grow_scale2d: float = 0.05
    prune_scale3d: float = 0.1
    prune_scale2d: float = 0.15
    refine_scale2d_stop_iter: int = 0
    refine_start_iter: int = 500
    refine_stop_iter: int = 15_000
    reset_every: int = 3_000
    refine_every: int = 100
    pause_refine_after_reset: int = 0
    absgrad: bool = False
    revised_opacity: bool = False
    verbose: bool = False
    key_for_gradient: str = "means2d"  # 'means2d' (3DGS) | 'gradient_2dgs' (2DGS)


@dataclass
class MCMCStrategyConfig:
    """Mirror of 'gsplat.strategy.MCMCStrategy''s constructor arguments."""

    cap_max: int = 1_000_000
    noise_lr: float = 5e5
    refine_start_iter: int = 500
    refine_stop_iter: int = 25_000
    refine_every: int = 100
    min_opacity: float = 0.005
    verbose: bool = False


@dataclass
class DensifierConfig:
    """Densification config: warmup + periodic refinement, original 3DGS recipe.

    The trainer wraps the per-parameter Gaussian optimizers in a
    'gsplat.strategy' instance and calls its 'step_pre_backward' /
    'step_post_backward' hooks each step.

    'strategy="default"' follows Inria's clone/split/prune + opacity reset
    recipe; 'strategy="mcmc"' follows the 3DGS-as-MCMC paper (relocate dead
    Gaussians + sample new ones up to 'cap_max', plus a position-noise term).
    The 'default' and 'mcmc' sub-blocks expose every constructor argument of
    the corresponding 'gsplat.strategy' class; only the one selected by
    'strategy' is read. To train with a fixed Gaussian count, set the chosen
    strategy's 'refine_stop_iter' <= 'refine_start_iter'.
    """

    strategy: str = "mcmc"  # 'default' | 'mcmc'
    default: DefaultStrategyConfig = field(default_factory=DefaultStrategyConfig)
    mcmc: MCMCStrategyConfig = field(default_factory=MCMCStrategyConfig)


@dataclass
class RenderingConfig:
    background: str = "random"           # 'random' | 'white' | 'black'
    rasterize_mode: str = "antialiased"  # 'classic' | 'antialiased'


@dataclass
class SystemConfig:
    seed: int = 0
    device: str = "cuda"
    save_eval_renders: int = 4  # number of eval views to save as PNG each eval


@dataclass
class TrainerConfig:
    """All knobs the 'Trainer' reads.

    'output_dir' is set programmatically from the CLI ('--output_dir') and
    is not part of the JSON schema. Exposed as a top-level field
    because the trainer writes its on-disk artefacts there.
    """

    training: TrainingScheduleConfig = field(default_factory=TrainingScheduleConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    densifier: DensifierConfig = field(default_factory=DensifierConfig)
    rendering: RenderingConfig = field(default_factory=RenderingConfig)
    system: SystemConfig = field(default_factory=SystemConfig)

    output_dir: Path = Path("results")

    def to_jsonable(self) -> dict:
        d = asdict(self)
        d["output_dir"] = str(self.output_dir)
        return d


# ---------------------------------------------------------------------------
# Run-level sub-configs (data + wandb)
# ---------------------------------------------------------------------------


@dataclass
class DataConfig:
    """Scene loading + train/eval split.

    'scene_dir' is set programmatically from the CLI ('--scene_dir') and is
    not part of the JSON schema.

    'source' selects the on-disk dataset format:
      - '"mipnerf"'    : Mip-NeRF 360-style COLMAP scene with 'sparse/0/' +
                         'images_{k}/' (loaded by 'MipNerfParser').
                         The train/eval split follows the every-N convention.
      - '"scannetpp"'  : ScanNet++ DSLR scene with
                         'dslr/nerfstudio/transforms_undistorted.json' and
                         'dslr/resized_undistorted_images/' (loaded by
                         'ScannetppParser'). The train/eval split follows the
                         explicit 'frames' / 'test_frames' partition in the JSON.
    """

    downscale: int = 4
    every_n_eval: int = 8
    source: str = "mipnerf"
    
    # ScanNet++ only: optional exact (width, height) for cameras/images,
    # overriding the integer 'downscale' division
    # To match external GANeRF ScanNet++ at 1152x768).
    target_size: list[int] | None = None
    scene_dir: Path = Path("data/scene")


@dataclass
class WandbConfig:
    mode: str = "online" # 'offline' 'online' 'disabled'
    entity: str | None = None
    project: str = "gan-3dgs"
    tags: list[str] = field(default_factory=list)


@dataclass
class RunConfig:
    """Top-level config bundle for one training run."""

    data: DataConfig = field(default_factory=DataConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunConfig":
        return _load_dataclass(cls, data)

    @classmethod
    def from_json(cls, user_path: Path) -> "RunConfig":
        """Load a single config file and parse it into a 'RunConfig'.

        Keys not present in it fall back to the dataclass defaults.
        """
        path = Path(user_path)
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)

    def to_jsonable(self) -> dict:
        return {
            "data": {
                "downscale": self.data.downscale,
                "every_n_eval": self.data.every_n_eval,
                "source": self.data.source,
                "target_size": self.data.target_size,
                "scene_dir": str(self.data.scene_dir),
            },
            "wandb": asdict(self.wandb),
            "trainer": self.trainer.to_jsonable(),
        }


# ---------------------------------------------------------------------------
# Helpers: dict -> nested dataclass loading
# ---------------------------------------------------------------------------


def _field_default(f) -> Any:
    """Best-effort instantiation of a dataclass field's default value, used
    only to detect whether the field's type is itself a dataclass / a Path."""
    if f.default_factory is not MISSING:  # type: ignore[misc]
        try:
            return f.default_factory()  # type: ignore[misc]
        except TypeError:
            return None
    if f.default is not MISSING:
        return f.default
    return None


def _load_dataclass(cls: type, data: dict[str, Any]) -> Any:
    """Construct a (possibly nested) dataclass from a dict.

    - Unknown keys raise 'ValueError' (catches typos in user JSON).
    - Missing keys fall back to the dataclass default.
    - Nested dataclass fields are recursed into.
    - 'Path'-typed fields are converted from 'str'.
    """
    if not is_dataclass(cls):
        raise TypeError(f"{cls!r} is not a dataclass")
    if not isinstance(data, dict):
        raise TypeError(
            f"Expected a dict for {cls.__name__}, got {type(data).__name__}"
        )

    field_map = {f.name: f for f in fields(cls)}
    unknown = set(data.keys()) - set(field_map.keys())
    if unknown:
        raise ValueError(
            f"Unknown config keys for {cls.__name__}: {sorted(unknown)} "
            f"(allowed: {sorted(field_map.keys())})"
        )

    kwargs: dict[str, Any] = {}
    for name, f in field_map.items():
        if name not in data:
            continue
        sub_default = _field_default(f)
        value = data[name]
        if is_dataclass(sub_default):
            kwargs[name] = _load_dataclass(type(sub_default), value)
        elif isinstance(sub_default, Path):
            kwargs[name] = Path(value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def parse_dataclass(cls: type, data: dict[str, Any]) -> Any:
    """Public alias for :func:'_load_dataclass' (JSON → nested dataclass)."""
    return _load_dataclass(cls, data)
