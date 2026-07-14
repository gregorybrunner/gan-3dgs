"""
gan3dgs: 3D Gaussian Splatting training pipeline with a pluggable
StyleGAN2 patch-discriminator loss.
"""

from .config import (
    DataConfig,
    DefaultStrategyConfig,
    DensifierConfig,
    LossConfig,
    MCMCStrategyConfig,
    ModelConfig,
    OptimConfig,
    RenderingConfig,
    RunConfig,
    SystemConfig,
    TrainerConfig,
    TrainingScheduleConfig,
    WandbConfig,
)
from .dataset import ImageDataset, train_eval_split
from .discriminator import StyleGAN2PatchDiscriminator
from .gaussians import GaussianModel
from .losses import (
    AdversarialLoss,
    CompositeLoss,
)
from .data import (
    BaseParser,
    MipNerfParser,
    Camera,
    Scene,
    ScannetppParser,
)
from .rendering import random_patch_crops, render_full
from .scene import build_train_eval_split, load_scene
from .trainer import Trainer

__all__ = [
    "AdversarialLoss",
    "BaseParser",
    "CompositeLoss",
    "DataConfig",
    "DefaultStrategyConfig",
    "DensifierConfig",
    "GaussianModel",
    "ImageDataset",
    "LossConfig",
    "MCMCStrategyConfig",
    "MipNerfParser",
    "ModelConfig",
    "Camera",
    "Scene",
    "OptimConfig",
    "RenderingConfig",
    "RunConfig",
    "ScannetppParser",
    "StyleGAN2PatchDiscriminator",
    "SystemConfig",
    "Trainer",
    "TrainerConfig",
    "TrainingScheduleConfig",
    "WandbConfig",
    "build_train_eval_split",
    "load_scene",
    "random_patch_crops",
    "render_full",
    "train_eval_split",
]
