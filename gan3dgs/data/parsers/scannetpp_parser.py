"""ScanNet++ DSLR parser.

Reads:
  - '<scene_dir>/dslr/nerfstudio/transforms_undistorted.json' (OpenGL c2w)
  - '<scene_dir>/dslr/resized_undistorted_images/*.JPG' (RGB)
  - '<scene_dir>/dslr/resized_anon_masks/*.png' (8-bit anonymization masks)
  - '<scene_dir>/dslr/colmap/points3D.{bin,txt}' (SfM cloud, optional)

The shipped transforms are OpenGL c2w; we flip to OpenCV w2c via
'opengl_c2w_to_opencv_w2c'.

Anonymization masks: PNG, 8-bit grayscale, dims matching RGB. The
parser only attaches paths. Loading + thresholding happens in the
dataset to keep the parser side cheap.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

from ..containers import Camera, Scene
from ..utils.coordinates import opengl_c2w_to_opencv_w2c
from .base_parser import BaseParser, as_f32_tensor


_TRANSFORMS_CANDIDATES = (
    Path("dslr/nerfstudio/transforms_undistorted.json"),
    Path("dslr/nerfstudio/transforms.json"),
    Path("transforms.json"),
)
_IMAGE_DIR_CANDIDATES = (
    Path("dslr/resized_undistorted_images"),
    Path("undistorted_images"),
    Path("dslr/resized_images"),
)
_COLMAP_DIR_CANDIDATES = (
    Path("dslr/colmap"),
    Path("colmap"),
    Path("sparse/0"),
)


@dataclass(frozen=True)
class _Frame:
    file_path: str          # bare filename
    c2w_gl: np.ndarray      # (4, 4) float64, OpenGL c2w
    is_test: bool


def _find_one(scene_dir: Path, candidates) -> Path | None:
    for rel in candidates:
        p = scene_dir / rel
        if p.exists():
            return p
    return None


def _read_transforms_json(scene_dir: Path) -> tuple[dict, Path]:
    p = _find_one(scene_dir, _TRANSFORMS_CANDIDATES)
    if p is None or not p.is_file():
        raise FileNotFoundError(
            f"No ScanNet++ transforms JSON under {scene_dir}. "
            f"Expected one of: {[str(scene_dir / c) for c in _TRANSFORMS_CANDIDATES]}"
        )
    with open(p, "r") as f:
        return json.load(f), p


def _check_pinhole(transforms: dict, json_path: Path) -> None:
    model = str(transforms.get("camera_model", "")).upper()
    if model not in ("PINHOLE", "OPENCV"):
        raise ValueError(
            f"ScanNet++ parser requires undistorted PINHOLE/OPENCV intrinsics, "
            f"got camera_model={model!r} in {json_path}. Run the ScanNet++ "
            f"undistortion tool first."
        )
    for k in ("k1", "k2", "k3", "k4"):
        v = float(transforms.get(k, 0.0))
        if abs(v) > 1e-9:
            raise ValueError(
                f"Expected undistorted intrinsics but {k}={v} in {json_path}. "
                f"Use the *_undistorted* transforms JSON."
            )


def _parse_frames(transforms: dict) -> list[_Frame]:
    out: list[_Frame] = []
    for key, is_test in (("frames", False), ("test_frames", True)):
        for fr in transforms.get(key, []):
            if fr.get("is_bad", False):
                continue
            name = Path(fr["file_path"]).name
            c2w = np.asarray(fr["transform_matrix"], dtype=np.float64)
            if c2w.shape != (4, 4):
                raise ValueError(
                    f"Expected 4x4 transform_matrix for {name}, got {c2w.shape}"
                )
            out.append(_Frame(file_path=name, c2w_gl=c2w, is_test=is_test))
    return out


def _intrinsics(transforms: dict, target_w: int, target_h: int) -> np.ndarray:
    w = int(transforms["w"])
    h = int(transforms["h"])
    sx = target_w / w
    sy = target_h / h
    return np.array(
        [
            [float(transforms["fl_x"]) * sx, 0.0, float(transforms["cx"]) * sx],
            [0.0, float(transforms["fl_y"]) * sy, float(transforms["cy"]) * sy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


# ---- point-cloud loading --------------------------------------------------


def _read_points3D_txt(path: Path) -> tuple[np.ndarray, np.ndarray]:
    xyz: list[tuple[float, float, float]] = []
    rgb: list[tuple[int, int, int]] = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            try:
                x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                r, g, b = int(parts[4]), int(parts[5]), int(parts[6])
            except ValueError:
                continue
            xyz.append((x, y, z))
            rgb.append((r, g, b))
    if not xyz:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.uint8)
    return np.asarray(xyz, dtype=np.float64), np.asarray(rgb, dtype=np.uint8)


def _read_points3D_bin(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        data = f.read()
    pos = 0
    (num_points,) = struct.unpack_from("<Q", data, pos)
    pos += 8
    xyz = np.empty((num_points, 3), dtype=np.float64)
    rgb = np.empty((num_points, 3), dtype=np.uint8)
    for i in range(num_points):
        _id, x, y, z, r, g, b, _err = struct.unpack_from("<Qdddbbbd", data, pos)
        pos += 8 + 24 + 3 + 8
        xyz[i] = (x, y, z)
        rgb[i] = (r & 0xFF, g & 0xFF, b & 0xFF)
        (track_len,) = struct.unpack_from("<Q", data, pos)
        pos += 8
        pos += track_len * 8  # skip track
    return xyz, rgb


def _load_colmap_points(scene_dir: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Read COLMAP points and transform from COLMAP world -> nerfstudio world.

    The empirically-verified swap (across scenes 0a5c013435 and 8d563fc2cc):
        NS_X = COLMAP_Y,  NS_Y = COLMAP_X,  NS_Z = -COLMAP_Z
    """
    pts_file: Path | None = None
    for d in _COLMAP_DIR_CANDIDATES:
        d_abs = scene_dir / d
        if not d_abs.is_dir():
            continue
        for name in ("points3D.bin", "points3D.txt"):
            p = d_abs / name
            if p.is_file():
                pts_file = p
                break
        if pts_file is not None:
            break
    if pts_file is None:
        return None
    try:
        if pts_file.suffix == ".bin":
            pts, rgb = _read_points3D_bin(pts_file)
        else:
            pts, rgb = _read_points3D_txt(pts_file)
    except Exception:
        return None
    if pts.shape[0] == 0 or rgb.shape != pts.shape:
        return None
    pts = pts[:, [1, 0, 2]] * np.array([1.0, 1.0, -1.0])
    return pts, rgb


def _random_points_init(
    cam_centers: np.ndarray,
    num_points: int,
    *,
    margin: float = 0.5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    bmin = cam_centers.min(axis=0)
    bmax = cam_centers.max(axis=0)
    extent = bmax - bmin
    bmin = bmin - margin * extent
    bmax = bmax + margin * extent
    pts = rng.uniform(low=bmin, high=bmax, size=(num_points, 3)).astype(np.float64)
    rgb = np.full((num_points, 3), 128, dtype=np.uint8)
    return pts, rgb


class ScannetppParser(BaseParser):
    """ScanNet++ DSLR transforms_undistorted.json -> Scene."""

    def __init__(
        self,
        scene_dir: Path | str,
        *,
        downscale: int = 1,
        target_size: tuple[int, int] | list[int] | None = None,
    ):
        super().__init__(scene_dir, downscale=downscale)
        self.target_size = (
            (int(target_size[0]), int(target_size[1]))
            if target_size is not None
            else None
        )
        self._mask_dir = self.scene_dir / "dslr" / "resized_anon_masks"

    @classmethod
    def test_frame_names(cls, scene_dir: Path | str) -> set[str]:
        """Return the set of file basenames listed under 'test_frames'."""
        transforms, _ = _read_transforms_json(Path(scene_dir).resolve())
        return {Path(fr["file_path"]).name for fr in transforms.get("test_frames", [])}

    def _resolve_mask_path(self, image_path: Path) -> Path | None:
        candidate = self._mask_dir / (image_path.stem + ".png")
        return candidate if candidate.is_file() else None

    def _undistorted_image_dir(self) -> Path:
        p = _find_one(self.scene_dir, _IMAGE_DIR_CANDIDATES)
        if p is None or not p.is_dir():
            raise FileNotFoundError(
                f"No undistorted-image folder found under {self.scene_dir}. "
                f"Expected one of: "
                f"{[str(self.scene_dir / c) for c in _IMAGE_DIR_CANDIDATES]}"
            )
        return p

    def parse(self) -> Scene:
        transforms, json_path = _read_transforms_json(self.scene_dir)
        _check_pinhole(transforms, json_path)
        img_dir = self._undistorted_image_dir()
        frames = _parse_frames(transforms)
        if not frames:
            raise RuntimeError(
                f"No usable frames in transforms JSON for {self.scene_dir}"
            )

        cameras: list[Camera] = []
        cam_centers: list[np.ndarray] = []
        for fr in frames:
            image_path = img_dir / fr.file_path
            if not image_path.is_file():
                continue
            with PILImage.open(image_path) as im:
                on_disk_w, on_disk_h = im.size
            if self.target_size is not None:
                target_w, target_h = self.target_size
            else:
                target_w = max(1, on_disk_w // self.downscale)
                target_h = max(1, on_disk_h // self.downscale)
            K = _intrinsics(transforms, target_w, target_h)
            viewmat, c2w = opengl_c2w_to_opencv_w2c(fr.c2w_gl)
            cam_centers.append(c2w[:3, 3])
            cameras.append(
                Camera(
                    name=fr.file_path,
                    width=target_w,
                    height=target_h,
                    image_path=image_path,
                    K=as_f32_tensor(K),
                    viewmat=as_f32_tensor(viewmat),
                    cam_to_world=as_f32_tensor(c2w),
                    mask_path=self._resolve_mask_path(image_path),
                )
            )

        if not cameras:
            raise RuntimeError(
                f"No images from transforms JSON found in {img_dir}"
            )

        cam_centers_arr = np.stack(cam_centers, axis=0)

        # Point init: COLMAP if available, otherwise random.
        loaded = _load_colmap_points(self.scene_dir)
        if loaded is not None:
            points3D, points3D_rgb = loaded
        else:
            points3D, points3D_rgb = _random_points_init(
                cam_centers_arr, num_points=100_000, seed=0
            )
            print(
                f"[gan-3dgs/scannetpp] no usable COLMAP points found under "
                f"{self.scene_dir}; falling back to {points3D.shape[0]} random points."
            )

        return self._finalize(
            cameras=cameras,
            cam_centers=cam_centers_arr,
            points3D=points3D,
            points3D_rgb=points3D_rgb,
        )
