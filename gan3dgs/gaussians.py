"""3D-Gaussian-Splatting parameter container, initialized from an SfM point cloud.

Everything stored in unconstrained / log /
logit space and activated only at render time so Adam sees Euclidean params.

Stored in a 'nn.ParameterDict' keyed exactly by the names that
'gsplat.strategy' expects. The model exposes its 'params' dict directly.

'sh0' and 'shN' are kept as separate parameters so a much smaller LR can be
applied to the higher-order bands. 
At render time they are concatenated to '[N, K, 3]' and passed to 'gsplat.rasterization'.
The model always carries the full 'MAX_SH_DEGREE' SH bands; the *active*
degree at any given training step is controlled at render time by the
'sh_degree' argument of 'render_full' (ramp-up).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

# "RGB -> SH band-0" constant (= 0.5 * sqrt(1/pi)).
_SH_C0 = 0.28209479177387814

MAX_SH_DEGREE: int = 3

PARAM_NAMES: tuple[str, ...] = ("means", "scales", "quats", "opacities", "sh0", "shN")


def _rgb_to_sh0(rgb_01: np.ndarray) -> np.ndarray:
    """Invert the SH band-0 evaluation so a constant SH coeff renders as 'rgb'."""
    return (rgb_01 - 0.5) / _SH_C0


def _knn_rms_dist(points: np.ndarray, k: int = 4) -> np.ndarray:
    """RMS distance to each point's 'k' nearest neighbors.

    'sqrt(mean(d_i**2))' over the 'k' nearest neighbors.
    """
    n = points.shape[0]
    tree = cKDTree(points)
    dists, _ = tree.query(points, k=min(k + 1, n))
    if dists.ndim == 1:
        dists = dists[:, None]
    if dists.shape[1] > 1:
        nn = np.sqrt((dists[:, 1:] ** 2).mean(axis=1))
    else:
        nn = np.full(n, 0.01)
    return np.clip(nn, 1e-7, None)


@dataclass
class GaussianLRConfig:
    """Per-parameter learning rates.

    'means_lr' is multiplied by 'scene_scale' at construction time so that the
    effective per-iteration translation is in pixels-on-image, regardless of
    the absolute world-coordinate scale of the COLMAP reconstruction.
    """

    means: float = 1.6e-4   # scaled by scene_scale internally
    quats: float = 1.0e-3
    scales: float = 5.0e-3
    opacities: float = 5.0e-2
    sh0: float = 2.5e-3
    shN: float = 2.5e-3 / 20.0


class GaussianModel(nn.Module):
    def __init__(
        self,
        points: np.ndarray,           # (N, 3) float
        colors_rgb_uint8: np.ndarray, # (N, 3) uint8 in 0..255
        init_opacity: float = 0.1,
        init_scale: float = 1.0,
        init_scale_knn_k: int = 3,
    ):
        super().__init__()
        n = points.shape[0]
        if n == 0:
            raise ValueError("Cannot initialize GaussianModel with 0 points.")
        if not (0 < init_opacity < 1):
            raise ValueError("init_opacity must be in (0, 1).")
        if init_scale <= 0:
            raise ValueError("init_scale must be > 0.")

        # The model always carries the full SH3 set; the active degree is
        # selected at render time (see 'render_full(..., sh_degree=...)').
        self.sh_degree = MAX_SH_DEGREE
        num_sh_coeffs = (MAX_SH_DEGREE + 1) ** 2  # K

        means = torch.from_numpy(points.astype(np.float32))

        nn_dist = _knn_rms_dist(points.astype(np.float64), k=init_scale_knn_k)
        scales_log = torch.from_numpy(np.log(nn_dist * init_scale).astype(np.float32))
        scales_log = scales_log[:, None].repeat(1, 3)  # isotropic init

        quats = torch.rand((n, 4), dtype=torch.float32)

        opac_logit = float(np.log(init_opacity / (1.0 - init_opacity)))
        opacities = torch.full((n,), opac_logit, dtype=torch.float32)

        rgb01 = colors_rgb_uint8.astype(np.float32) / 255.0  # (N, 3)
        sh0 = torch.from_numpy(_rgb_to_sh0(rgb01).astype(np.float32))[:, None, :]  # (N, 1, 3)
        shN = torch.zeros((n, num_sh_coeffs - 1, 3), dtype=torch.float32)         # (N, K-1, 3)

        self._params = nn.ParameterDict(
            {
                "means": nn.Parameter(means),
                "scales": nn.Parameter(scales_log),
                "quats": nn.Parameter(quats),
                "opacities": nn.Parameter(opacities),
                "sh0": nn.Parameter(sh0),
                "shN": nn.Parameter(shN),
            }
        )

    # ---- access ----------------------------------------------------------

    @property
    def params(self) -> nn.ParameterDict:
        """Raw, unconstrained parameters keyed by gsplat-strategy names."""
        return self._params

    @property
    def num_gaussians(self) -> int:
        return int(self._params["means"].shape[0])

    @property
    def means(self) -> torch.Tensor:
        return self._params["means"]

    @property
    def quats(self) -> torch.Tensor:
        return self._params["quats"]

    @property
    def sh0(self) -> torch.Tensor:
        return self._params["sh0"]

    @property
    def shN(self) -> torch.Tensor:
        return self._params["shN"]

    @property
    def scales(self) -> torch.Tensor:
        """Activated (positive) per-axis scales."""
        return torch.exp(self._params["scales"])

    @property
    def opacities(self) -> torch.Tensor:
        """Activated per-Gaussian opacities in (0, 1)."""
        return torch.sigmoid(self._params["opacities"])

    @property
    def sh_coeffs(self) -> torch.Tensor:
        """Concatenated SH coefficients with shape (N, K, 3)."""
        return torch.cat([self._params["sh0"], self._params["shN"]], dim=1)

    # ---- optimizers ------------------------------------------------------

    def make_optimizers(
        self,
        lr: GaussianLRConfig,
        scene_scale: float,
        eps: float = 1e-15,
    ) -> dict[str, torch.optim.Adam]:
        """Per-parameter Adam optimizers keyed by parameter name."""
        per_param_lr = {
            "means": lr.means * scene_scale,
            "quats": lr.quats,
            "scales": lr.scales,
            "opacities": lr.opacities,
            "sh0": lr.sh0,
            "shN": lr.shN,
        }
        return {
            name: torch.optim.Adam(
                [{"params": [self._params[name]], "lr": per_param_lr[name], "name": name}],
                eps=eps,
            )
            for name in PARAM_NAMES
        }

    # ---- checkpointing ---------------------------------------------------

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Resize parameters to match the checkpoint before delegating."""
        for name in PARAM_NAMES:
            sd_key = f"_params.{name}"
            if sd_key in state_dict:
                target = state_dict[sd_key]
                current = self._params[name]
                if tuple(target.shape) != tuple(current.shape):
                    self._params[name] = nn.Parameter(
                        torch.empty(
                            target.shape,
                            dtype=target.dtype,
                            device=current.device,
                        ),
                        requires_grad=current.requires_grad,
                    )
        return super().load_state_dict(state_dict, strict=strict, assign=assign)
