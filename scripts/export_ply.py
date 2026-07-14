"""Export a trained checkpoint (.pt) to a 3DGS-standard .ply file.

The PLY follows the Inria 3DGS convention:

    x y z nx ny nz
    f_dc_0 f_dc_1 f_dc_2                  # SH degree-0 (N, 3)
    f_rest_0 .. f_rest_{3*(K-1)-1}        # SH degrees 1..3, channel-first
    opacity                               # raw logit
    scale_0 scale_1 scale_2               # raw log-scale
    rot_0 rot_1 rot_2 rot_3               # raw wxyz quaternion

Usage:
    python scripts/export_ply.py path/to/checkpoint.pt -o scene.ply
    python scripts/export_ply.py path/to/checkpoint.pt -o scene.ply \\
        --align-up-from-cameras /path/to/colmap/sparse/0/images.bin
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import torch


# ----------------------------------------------------------------------------
# COLMAP parsing + alignment
# ----------------------------------------------------------------------------


def _quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ])


def _matrix_to_quat_wxyz(m: np.ndarray) -> np.ndarray:
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        return np.array([0.25 * s,
                         (m[2, 1] - m[1, 2]) / s,
                         (m[0, 2] - m[2, 0]) / s,
                         (m[1, 0] - m[0, 1]) / s])
    if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        return np.array([(m[2, 1] - m[1, 2]) / s,
                         0.25 * s,
                         (m[0, 1] + m[1, 0]) / s,
                         (m[0, 2] + m[2, 0]) / s])
    if m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        return np.array([(m[0, 2] - m[2, 0]) / s,
                         (m[0, 1] + m[1, 0]) / s,
                         0.25 * s,
                         (m[1, 2] + m[2, 1]) / s])
    s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
    return np.array([(m[1, 0] - m[0, 1]) / s,
                     (m[0, 2] + m[2, 0]) / s,
                     (m[1, 2] + m[2, 1]) / s,
                     0.25 * s])


def _quat_left_multiply(q_left: np.ndarray, Q: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q_left
    w2, x2, y2, z2 = Q[:, 0], Q[:, 1], Q[:, 2], Q[:, 3]
    return np.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], axis=1)


def _read_colmap_images_txt(path: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    with open(path) as f:
        lines = [ln.strip() for ln in f
                 if ln.strip() and not ln.lstrip().startswith("#")]
    poses = []
    for i in range(0, len(lines), 2):
        tok = lines[i].split()
        qw, qx, qy, qz = (float(t) for t in tok[1:5])
        tx, ty, tz = (float(t) for t in tok[5:8])
        poses.append((np.array([qw, qx, qy, qz]),
                      np.array([tx, ty, tz])))
    return poses


def _read_colmap_images_bin(path: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    poses = []
    with open(path, "rb") as f:
        (num_images,) = struct.unpack("<Q", f.read(8))
        for _ in range(num_images):
            f.read(4)  # image_id (uint32)
            qw, qx, qy, qz = struct.unpack("<4d", f.read(32))
            tx, ty, tz = struct.unpack("<3d", f.read(24))
            f.read(4)  # camera_id (uint32)
            # null-terminated UTF-8 image name
            name_chars = bytearray()
            while True:
                ch = f.read(1)
                if ch == b"\x00" or ch == b"":
                    break
                name_chars += ch
            (num_pts2d,) = struct.unpack("<Q", f.read(8))
            f.read(num_pts2d * 24)  # skip (x, y, point3D_id) = 2*float64 + int64
            poses.append((np.array([qw, qx, qy, qz]),
                          np.array([tx, ty, tz])))
    return poses


def _read_colmap_images(path: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    suffix = path.suffix.lower()
    if suffix == ".bin":
        return _read_colmap_images_bin(path)
    if suffix == ".txt":
        return _read_colmap_images_txt(path)
    raise ValueError(f"unsupported COLMAP images file: {path} (need .bin or .txt)")


def _world_up_from_colmap(images_path: Path) -> np.ndarray:
    poses = _read_colmap_images(images_path)
    if not poses:
        raise ValueError(f"no poses found in {images_path}")
    # Camera centers in world frame: C = -R_w2c^T @ t. For a typical capture
    # the centers lie close to a horizontal plane, so PCA's smallest
    # eigenvector approximates gravity. Sign is fixed by the per-camera
    # "down-in-world" vote (row 1 of R_w2c, since OpenCV camera-+Y is local down).
    centers = []
    cam_down_votes = []
    for q, t in poses:
        R = _quat_wxyz_to_matrix(q)
        centers.append(-R.T @ t)
        cam_down_votes.append(R[1, :])
    centers = np.asarray(centers)
    cam_down_avg = np.mean(cam_down_votes, axis=0)

    centered = centers - centers.mean(axis=0)
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    spread_ratio = eigvals[0] / max(eigvals[1], 1e-12)
    up_pca = eigvecs[:, 0]
    if up_pca @ -cam_down_avg < 0:
        up_pca = -up_pca
    up_pca /= np.linalg.norm(up_pca)

    if spread_ratio > 0.25:
        # Plane fit is ambiguous (cameras roughly spherical/blob-shaped);
        # fall back to the orientation-average instead.
        print(f"  warning: camera centers don't lie on a clear plane "
              f"(spread ratio {spread_ratio:.3f}); using orientation average")
        up = -cam_down_avg / np.linalg.norm(cam_down_avg)
    else:
        up = up_pca

    up_orient = -cam_down_avg / np.linalg.norm(cam_down_avg)
    print(f"  detected up (PCA):         {up_pca.round(4).tolist()}")
    print(f"  detected up (orient avg):  {up_orient.round(4).tolist()}")
    print(f"  PCA eigenvalue ratio (smallest/middle): {spread_ratio:.4f}")
    return up


def _rotation_aligning(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    s = src / np.linalg.norm(src)
    d = dst / np.linalg.norm(dst)
    c = float(np.dot(s, d))
    if c > 1 - 1e-9:
        return np.eye(3)
    if c < -1 + 1e-9:
        axis = np.cross(s, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(s, [0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]],
                      [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
        return np.eye(3) + 2 * K @ K
    v = np.cross(s, d)
    K = np.array([[0, -v[2], v[1]],
                  [v[2], 0, -v[0]],
                  [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


# ----------------------------------------------------------------------------
# Real-SH rotation (Inria 3DGS basis, degrees 0..3)
# ----------------------------------------------------------------------------


def _eval_real_sh(l: int, dirs: np.ndarray) -> np.ndarray:
    x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
    if l == 0:
        return np.broadcast_to(0.28209479177387814,
                               dirs.shape[:-1] + (1,)).copy()
    if l == 1:
        c = 0.4886025119029199
        return np.stack([-c*y, c*z, -c*x], axis=-1)
    if l == 2:
        return np.stack([
             1.0925484305920792 * x * y,
            -1.0925484305920792 * y * z,
             0.31539156525252005 * (2*z*z - x*x - y*y),
            -1.0925484305920792 * x * z,
             0.5462742152960396 * (x*x - y*y),
        ], axis=-1)
    if l == 3:
        return np.stack([
            -0.5900435899266435 * y * (3*x*x - y*y),
             2.890611442640554  * x * y * z,
            -0.4570457994644658 * y * (4*z*z - x*x - y*y),
             0.3731763325901154 * z * (2*z*z - 3*x*x - 3*y*y),
            -0.4570457994644658 * x * (4*z*z - x*x - y*y),
             1.445305721320277  * z * (x*x - y*y),
            -0.5900435899266435 * x * (x*x - 3*y*y),
        ], axis=-1)
    raise ValueError(f"unsupported SH degree {l}")


def _real_sh_rotation_matrix(R: np.ndarray, l: int) -> np.ndarray:
    # Solve Y(d) M = Y(R^T d) so that c' = M c reproduces f'(d) = f(R^T d).
    if l == 0:
        return np.array([[1.0]])
    n = 2 * l + 1
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(8 * n, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    Y = _eval_real_sh(l, dirs)
    Y_rot = _eval_real_sh(l, dirs @ R)
    M, *_ = np.linalg.lstsq(Y, Y_rot, rcond=None)
    return M


def _rotate_shN(shN: np.ndarray, R: np.ndarray, max_degree: int) -> np.ndarray:
    out = np.empty_like(shN)
    idx = 0
    for l in range(1, max_degree + 1):
        n = 2 * l + 1
        Ml = _real_sh_rotation_matrix(R, l)
        out[:, idx:idx+n, :] = np.einsum(
            'ij,Bjc->Bic', Ml, shN[:, idx:idx+n, :])
        idx += n
    if idx != shN.shape[1]:
        raise ValueError(
            f"SH layout mismatch: {shN.shape[1]} rest coeffs, "
            f"max_degree={max_degree} expects {idx}")
    return out


def _infer_sh_max_degree(n_rest_per_channel: int) -> int:
    deg = int(round((n_rest_per_channel + 1) ** 0.5)) - 1
    if (deg + 1) ** 2 - 1 != n_rest_per_channel:
        raise ValueError(
            f"cannot infer SH degree from {n_rest_per_channel} rest coeffs")
    return deg


def _outlier_keep_mask(means: np.ndarray, radius_factor: float) -> tuple[np.ndarray, float]:
    """Mask out far-flung floater Gaussians.

    MCMC scatters a handful of near-transparent splats thousands of units from
    the actual scene. They're invisible in a render, but they blow up the PLY's
    bounding box, which wrecks a viewer's auto near/far on a *compact* scene
    (e.g. a ScanNet++ room ~5 units across with floaters out at 50,000): the
    auto-near plane gets pushed past the room and clips it in animated/video
    renders, even though the interactive preview — which refocuses per frame —
    looks fine. Large outdoor scenes (Mip-NeRF) tolerate it because the real
    content extent already dwarfs the relative floater offset.

    Keep everything within `radius_factor x` the 99th-percentile radius from the
    robust (median) center, so the cutoff scales with the real scene extent.
    """
    center = np.median(means, axis=0)
    r = np.linalg.norm(means - center, axis=1)
    thr = radius_factor * float(np.percentile(r, 99.0))
    return r <= thr, thr


# ----------------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------------


def _attr_names(n_sh_rest: int, n_scale: int, n_rot: int) -> list[str]:
    names = ["x", "y", "z", "nx", "ny", "nz"]
    names += [f"f_dc_{i}" for i in range(3)]
    names += [f"f_rest_{i}" for i in range(n_sh_rest)]
    names += ["opacity"]
    names += [f"scale_{i}" for i in range(n_scale)]
    names += [f"rot_{i}" for i in range(n_rot)]
    return names


def export_ply(ckpt_path: Path, out_path: Path,
               align_up_from: Path | None = None,
               cull_outliers: bool = True,
               cull_radius_factor: float = 10.0) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model"]

    means = sd["_params.means"].float().numpy()              # (N, 3)
    scales = sd["_params.scales"].float().numpy()            # (N, 3) log
    quats = sd["_params.quats"].float().numpy()              # (N, 4) wxyz
    opac = sd["_params.opacities"].float().numpy()           # (N,) logit
    sh0 = sd["_params.sh0"].float().numpy()                  # (N, 1, 3)
    shN = sd["_params.shN"].float().numpy()                  # (N, K-1, 3)

    n = means.shape[0]
    if opac.ndim == 1:
        opac = opac[:, None]

    if cull_outliers:
        keep, thr = _outlier_keep_mask(means, cull_radius_factor)
        n_drop = int((~keep).sum())
        if n_drop:
            bbox_before = (means.max(0) - means.min(0)).round(1).tolist()
            means, scales, quats = means[keep], scales[keep], quats[keep]
            opac, sh0, shN = opac[keep], sh0[keep], shN[keep]
            n = means.shape[0]
            bbox_after = (means.max(0) - means.min(0)).round(1).tolist()
            print(f"Culled {n_drop} far-outlier gaussians beyond r={thr:.1f} "
                  f"({cull_radius_factor:g}x the 99th-pct radius)")
            print(f"  scene bbox extent {bbox_before} -> {bbox_after}")

    if align_up_from is not None:
        up = _world_up_from_colmap(align_up_from)
        R = _rotation_aligning(up, np.array([0.0, 1.0, 0.0]))
        print(f"Aligning scene: world-up {up.round(4).tolist()} -> +Y")
        means = means @ R.T
        q_R = _matrix_to_quat_wxyz(R)
        quats = _quat_left_multiply(q_R, quats)
        max_deg = _infer_sh_max_degree(shN.shape[1])
        shN = _rotate_shN(shN, R, max_deg)

    f_dc = np.ascontiguousarray(sh0.transpose(0, 2, 1).reshape(n, -1))
    f_rest = np.ascontiguousarray(shN.transpose(0, 2, 1).reshape(n, -1))
    normals = np.zeros_like(means)

    cols = [means, normals, f_dc, f_rest, opac, scales, quats]
    data = np.concatenate(cols, axis=1).astype(np.float32)

    attr_names = _attr_names(
        n_sh_rest=f_rest.shape[1],
        n_scale=scales.shape[1],
        n_rot=quats.shape[1],
    )
    assert data.shape[1] == len(attr_names), (
        f"attr count mismatch: data has {data.shape[1]}, names has {len(attr_names)}"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
        *[f"property float {name}" for name in attr_names],
        "end_header",
        "",
    ]
    header = "\n".join(header_lines).encode("ascii")

    with open(out_path, "wb") as f:
        f.write(header)
        f.write(np.ascontiguousarray(data, dtype="<f4").tobytes())

    print(f"Wrote {n} gaussians ({data.shape[1]} attrs each) -> {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Export a .pt checkpoint to a 3DGS-standard .ply")
    p.add_argument("checkpoint", type=Path, help="path to .pt checkpoint")
    p.add_argument("-o", "--output", type=Path, default=None,
                   help="output .ply path")
    p.add_argument(
        "--align-up-from-cameras",
        type=Path,
        default=None,
        metavar="IMAGES_BIN_OR_TXT",
        help="Estimate world-up from a COLMAP images.bin or images.txt and "
             "bake a tilt-only rotation (means, quaternions, SH) into the "
             "PLY so the ground sits flat on SuperSplat's red/blue X-Z grid.",
    )
    p.add_argument(
        "--no-cull-outliers",
        dest="cull_outliers",
        action="store_false",
        help="Keep far-flung floater Gaussians.",
    )
    p.add_argument(
        "--cull-radius-factor",
        type=float,
        default=10.0,
        help="cull Gaussians farther than this multiple of the 99th-pct "
             "radius from the scene center (default: 10)",
    )
    args = p.parse_args()

    out = args.output or args.checkpoint.with_suffix(".ply")
    export_ply(args.checkpoint, out,
               align_up_from=args.align_up_from_cameras,
               cull_outliers=args.cull_outliers,
               cull_radius_factor=args.cull_radius_factor)


if __name__ == "__main__":
    main()
