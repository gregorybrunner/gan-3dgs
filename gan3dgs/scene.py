"""Dataset-source dispatch helpers.

Centralises:
  1. 'load_scene' -> a 'Scene' from disk based on 'cfg.data.source'.
  2. 'build_train_eval_split' -> partition 'scene.cameras' into train + eval.

Supported 'cfg.data.source' values:
  - '"mipnerf"'    -> 'MipNerfParser' (Mip-NeRF 360 sparse/0 + images_k, every-N split).
  - '"scannetpp"'  -> 'ScannetppParser' (nerfstudio JSON, explicit test_frames split).
"""

from __future__ import annotations

from .config import DataConfig, RunConfig
from .dataset import train_eval_split
from .data import Camera, Scene
from .data.parsers import MipNerfParser, ScannetppParser


def _data_cfg(cfg: RunConfig | DataConfig) -> DataConfig:
    """Accept either a full 'RunConfig' or just its 'DataConfig'."""
    return cfg.data if isinstance(cfg, RunConfig) else cfg


def load_scene(cfg: RunConfig | DataConfig) -> Scene:
    """Load a 'Scene' from disk according to 'cfg.data.source'."""
    data = _data_cfg(cfg)
    source = data.source.lower()
    if source == "mipnerf":
        return MipNerfParser(
            data.scene_dir,
            downscale=data.downscale,
        ).parse()
    if source == "scannetpp":
        return ScannetppParser(
            data.scene_dir,
            downscale=data.downscale,
            target_size=data.target_size,
        ).parse()
    raise ValueError(
        f"Unknown data.source={data.source!r} (expected 'mipnerf' or 'scannetpp')."
    )


def build_train_eval_split(
    cfg: RunConfig | DataConfig, scene: Scene
) -> tuple[list[Camera], list[Camera]]:
    """Partition 'scene.cameras' into (train, eval) lists.

    - 'mipnerf' source  : every-Nth camera (sorted by name) is held out.
    - 'scannetpp' source: explicit split from the JSON's 'test_frames'.
    """
    data = _data_cfg(cfg)
    source = data.source.lower()
    if source == "mipnerf":
        return train_eval_split(scene.cameras, every_n=data.every_n_eval)
    if source == "scannetpp":
        test_names = ScannetppParser.test_frame_names(data.scene_dir)
        train_cams: list[Camera] = []
        eval_cams: list[Camera] = []
        for cam in scene.cameras:
            (eval_cams if cam.name in test_names else train_cams).append(cam)
        train_cams.sort(key=lambda c: c.name)
        eval_cams.sort(key=lambda c: c.name)
        return train_cams, eval_cams
    raise ValueError(
        f"Unknown data.source={data.source!r} (expected 'mipnerf' or 'scannetpp')."
    )
