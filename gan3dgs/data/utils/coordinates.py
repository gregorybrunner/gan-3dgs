"""Coordinate-frame utilities.

'opengl_c2w_to_opencv_w2c' flips the camera frame from OpenGL (used by
nerfstudio-style 'transforms.json') to OpenCV (used by gsplat). The
world frame is preserved.
"""

from __future__ import annotations

import numpy as np


_OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)


def opengl_c2w_to_opencv_w2c(
    c2w_gl: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """OpenGL c2w (nerfstudio) -> (OpenCV w2c, OpenCV c2w).

    Both outputs are float64 4x4 matrices. The OpenCV c2w is returned
    alongside the inverse for callers that want camera centres without
    re-inverting.
    """
    c2w_cv = c2w_gl @ _OPENGL_TO_OPENCV
    return np.linalg.inv(c2w_cv), c2w_cv
