"""Unified data containers for the data loading layer.

Conventions
-----------
- 'viewmat' is world-to-camera in OpenCV / COLMAP axes (x-right, y-down,
  z-forward). This is what 'gsplat.rasterization' expects.
- 'K' is a 3x3 pinhole intrinsic matrix in pixels of the rendered image.
- All camera matrices are stored as float32 torch tensors on CPU. The
  trainer moves them to GPU per step via 'to(device)'.
- World coordinates are the dataset's original (e.g. metric) world frame;
  the camera-rig extent is reported via 'Scene.scene_scale' so the trainer
  can calibrate LRs and densification thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class Camera:
    name: str
    width: int
    height: int
    image_path: Path
    K: torch.Tensor              # (3, 3) float32
    viewmat: torch.Tensor        # (4, 4) float32, OpenCV w2c
    cam_to_world: torch.Tensor   # (4, 4) float32, inv(viewmat)
    mask_path: Path | None = None

    def to(self, device: torch.device | str) -> "Camera":
        return Camera(
            name=self.name,
            width=self.width,
            height=self.height,
            image_path=self.image_path,
            K=self.K.to(device),
            viewmat=self.viewmat.to(device),
            cam_to_world=self.cam_to_world.to(device),
            mask_path=self.mask_path,
        )


@dataclass
class Scene:
    cameras: list[Camera]
    points3D: np.ndarray          # (N, 3) float64, OpenCV world frame
    points3D_rgb: np.ndarray      # (N, 3) uint8
    scene_center: np.ndarray      # (3,) camera-rig centroid (logging only)
    scene_scale: float            # 1.1 * max camera distance from the centroid
    downscale: int
