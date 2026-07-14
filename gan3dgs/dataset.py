"""Train / eval dataset over a list of 'Camera's.

GT images and (optional) anonymization masks are loaded lazily from disk
and cached on CPU as uint8. The trainer converts them to float / [0, 1]
on device, so the dataset itself never holds float32 copies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image as PILImage

from .data import Camera


def train_eval_split(
    cameras: list[Camera], every_n: int = 8
) -> tuple[list[Camera], list[Camera]]:
    """Mip-NeRF 360 convention: every Nth image (sorted by name) goes to eval."""
    if every_n <= 1:
        return list(cameras), []
    sorted_cams = sorted(cameras, key=lambda c: c.name)
    train, evals = [], []
    for i, cam in enumerate(sorted_cams):
        (evals if i % every_n == 0 else train).append(cam)
    return train, evals


@dataclass
class _CachedImage:
    """uint8 arrays kept on CPU. Allocated on first access.

    - 'rgb':  (H, W, 3) uint8.
    - 'mask': (H, W) uint8, strict 0/255 (None when the camera has no mask).
    """

    rgb: np.ndarray | None = None
    mask: np.ndarray | None = None


class ImageDataset:
    """Holds a fixed list of 'Camera's and their on-disk GT images + masks."""

    def __init__(self, cameras: list[Camera], cache_in_memory: bool = True):
        self.cameras = list(cameras)
        self._cache_in_memory = cache_in_memory
        self._cache: list[_CachedImage] = [_CachedImage() for _ in self.cameras]
        self._rng = np.random.default_rng(0)

    def __len__(self) -> int:
        return len(self.cameras)

    def reseed(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def random_index(self) -> int:
        return int(self._rng.integers(0, len(self.cameras)))

    def _load_rgb_uint8(self, idx: int) -> np.ndarray:
        cam = self.cameras[idx]
        with PILImage.open(cam.image_path) as im:
            arr = np.array(im.convert("RGB"), dtype=np.uint8)
        if arr.shape[0] != cam.height or arr.shape[1] != cam.width:
            arr = np.array(
                PILImage.fromarray(arr).resize(
                    (cam.width, cam.height), PILImage.BILINEAR
                ),
                dtype=np.uint8,
            )
        return arr

    def _load_mask_uint8(self, idx: int) -> np.ndarray | None:
        cam = self.cameras[idx]
        if cam.mask_path is None:
            return None
        with PILImage.open(cam.mask_path) as im:
            arr = np.array(im.convert("L"), dtype=np.uint8)  # (H, W)
        if arr.shape[0] != cam.height or arr.shape[1] != cam.width:
            arr = np.array(
                PILImage.fromarray(arr).resize(
                    (cam.width, cam.height), PILImage.BILINEAR
                ),
                dtype=np.uint8,
            )
        # Threshold to strict 0/255 so the bilinear resize above does not bleed
        # gradient weight across the mask boundary.
        return np.where(arr >= 128, np.uint8(255), np.uint8(0))

    def _get_cached(self, idx: int) -> _CachedImage:
        if not self._cache_in_memory:
            return _CachedImage(
                rgb=self._load_rgb_uint8(idx),
                mask=self._load_mask_uint8(idx),
            )
        slot = self._cache[idx]
        if slot.rgb is None:
            slot.rgb = self._load_rgb_uint8(idx)
            slot.mask = self._load_mask_uint8(idx)
        return slot

    def get(
        self, idx: int
    ) -> tuple[Camera, torch.Tensor, torch.Tensor | None]:
        cam = self.cameras[idx]
        slot = self._get_cached(idx)
        gt = torch.from_numpy(slot.rgb)
        mask = torch.from_numpy(slot.mask) if slot.mask is not None else None
        return cam, gt, mask
