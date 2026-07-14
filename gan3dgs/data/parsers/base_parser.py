"""Abstract base parser for scene datasets (Mip-NeRF 360, ScanNet++, ...).

Subclasses are expected to populate an OpenCV-w2c list of 'Camera's and
an SfM point cloud, then call '_finalize' (which computes 'scene_scale'
and assembles the 'Scene').
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import torch

from ..containers import Camera, Scene


def as_f32_tensor(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr.astype(np.float32))


class BaseParser(ABC):
    """Common parser interface.

    Concrete parsers override 'parse()' and call '_finalize(...)' at the end.
    """

    def __init__(
        self,
        scene_dir: Path | str,
        *,
        downscale: int = 1,
    ):
        self.scene_dir = Path(scene_dir).resolve()
        self.downscale = int(downscale)
        if self.downscale < 1:
            raise ValueError(f"downscale must be >= 1, got {downscale}")
        if not self.scene_dir.is_dir():
            raise FileNotFoundError(f"Scene dir not found: {self.scene_dir}")

    @abstractmethod
    def parse(self) -> Scene:
        """Read everything from disk and return a fully-populated 'Scene'."""
        ...

    def _resolve_mask_path(self, image_path: Path) -> Path | None:
        """Default: no masks. Subclasses override for datasets that ship them."""
        return None

    def _finalize(
        self,
        cameras: list[Camera],
        cam_centers: np.ndarray,
        points3D: np.ndarray,
        points3D_rgb: np.ndarray,
    ) -> Scene:
        """Compute 'scene_scale' and assemble the 'Scene'.

        Geometry is kept in the dataset's original world frame; the rig
        extent is reported via 'scene_scale' so the trainer can calibrate
        LRs / densification thresholds.
        """
        if not cameras:
            raise RuntimeError(
                f"No usable cameras parsed from {self.scene_dir}"
            )
        if cam_centers.shape[0] != len(cameras):
            raise ValueError(
                f"cam_centers ({cam_centers.shape[0]}) and cameras "
                f"({len(cameras)}) length mismatch"
            )

        # gsplat reference convention: 1.1 * max distance from centroid.
        centre = cam_centers.mean(axis=0)
        scene_scale = float(
            1.1 * np.linalg.norm(cam_centers - centre, axis=1).max()
        )

        return Scene(
            cameras=cameras,
            points3D=points3D,
            points3D_rgb=points3D_rgb,
            scene_center=cam_centers.mean(axis=0),
            scene_scale=scene_scale,
            downscale=self.downscale,
        )
