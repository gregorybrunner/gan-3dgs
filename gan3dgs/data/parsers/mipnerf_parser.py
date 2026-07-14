"""MipNeRF 360 parser.

Reads '<scene_dir>/sparse/0/' via pycolmap and the matching downscaled
    images at '<scene_dir>/images_{k}/'. Camera extrinsics from pycolmap are
    already OpenCV world-to-camera, so no axis flip is needed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image as PILImage
from pycolmap import SceneManager

from ..containers import Camera, Scene
from .base_parser import BaseParser, as_f32_tensor


def _colmap_image_to_viewmat(image) -> np.ndarray:
    """Convert a 'pycolmap.Image' (quat + tvec, world->cam) to a 4x4 w2c matrix."""
    R = image.q.ToR()
    t = np.asarray(image.tvec, dtype=np.float64).reshape(3)
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = R
    M[:3, 3] = t
    return M


def _scale_intrinsics(camera, target_w: int, target_h: int) -> np.ndarray:
    """Build a 3x3 K matched to a downscaled image of size (target_w, target_h).

    Mip-NeRF 360's 'images_k/' folders aren't always exactly W/k x H/k (e.g.
    bicycle: 4946/4 = 1236.5 but on-disk is 1237). We rescale fx/cx by
    target_w/W and fy/cy by target_h/H so K matches the loaded image.
    """
    sx = target_w / camera.width
    sy = target_h / camera.height
    return np.array(
        [
            [camera.fx * sx, 0.0, camera.cx * sx],
            [0.0, camera.fy * sy, camera.cy * sy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _downscaled_image_dir(scene_dir: Path, downscale: int) -> Path:
    sub = "images" if downscale == 1 else f"images_{downscale}"
    p = scene_dir / sub
    if not p.is_dir():
        raise FileNotFoundError(
            f"Image folder '{sub}' not found in {scene_dir}. "
            f"Available downscales: 1, 2, 4, 8."
        )
    return p


class MipNerfParser(BaseParser):
    """COLMAP 'sparse/0' + 'images_{k}/' -> Scene."""

    def parse(self) -> Scene:
        sparse_dir = self.scene_dir / "sparse" / "0"
        if not sparse_dir.is_dir():
            raise FileNotFoundError(f"COLMAP sparse dir not found: {sparse_dir}")

        sm = SceneManager(str(sparse_dir) + "/")
        sm.load()
        img_dir = _downscaled_image_dir(self.scene_dir, self.downscale)

        cameras: list[Camera] = []
        cam_centers: list[np.ndarray] = []
        for image_id in sm.images:
            ci = sm.images[image_id]
            cam_intr = sm.cameras[ci.camera_id]
            image_path = img_dir / ci.name
            if not image_path.is_file():
                continue
            with PILImage.open(image_path) as im:
                target_w, target_h = im.size
            K = _scale_intrinsics(cam_intr, target_w, target_h)
            viewmat = _colmap_image_to_viewmat(ci)
            cam_to_world = np.linalg.inv(viewmat)
            cam_centers.append(cam_to_world[:3, 3])
            cameras.append(
                Camera(
                    name=ci.name,
                    width=target_w,
                    height=target_h,
                    image_path=image_path,
                    K=as_f32_tensor(K),
                    viewmat=as_f32_tensor(viewmat),
                    cam_to_world=as_f32_tensor(cam_to_world),
                )
            )

        if not cameras:
            raise RuntimeError(f"No images from COLMAP found in {img_dir}")

        return self._finalize(
            cameras=cameras,
            cam_centers=np.stack(cam_centers, axis=0),
            points3D=sm.points3D.astype(np.float64),
            points3D_rgb=sm.point3D_colors.astype(np.uint8),
        )
