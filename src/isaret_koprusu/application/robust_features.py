"""Stable upper-body geometry and a fixed global/bone projection for all signs."""

import numpy as np

TRANSFORM = "upperbody-global-bones-v1"
PARENTS = (0, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19)


def robust_features(features):
    values = np.asarray(features, dtype=np.float32)
    if values.shape[-2:] != (32, 225) or not np.isfinite(values).all():
        raise ValueError("Kamera özellikleri sonlu32×225 biçiminde olmalı.")
    points = values.reshape(*values.shape[:-2], 32, 75, 3).copy()
    points[..., 1:11, :] = 0
    points[..., 17:33, :] = 0
    points[..., :33, 2] = (points[..., :33, 2] > 0.1).astype(np.float32)
    points[..., :, :2] = np.where(points[..., :, 2:3] > 0.1, points[..., :, :2], 0)
    return points.reshape(values.shape)


def geometry_projection():
    """Global coordinates plus within-hand bone vectors; no unstable palm division."""
    matrix = np.zeros((225, 450), np.float32)
    matrix[:, :225] = np.eye(225, dtype=np.float32)
    for start in (33, 54):
        for joint, parent in enumerate(PARENTS):
            for axis in range(3):
                target = 225 + (start + joint) * 3 + axis
                matrix[(start + joint) * 3 + axis, target] = 1
                if joint and axis < 2:
                    matrix[(start + parent) * 3 + axis, target] = -1
    return matrix
