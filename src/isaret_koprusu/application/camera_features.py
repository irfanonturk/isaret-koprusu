"""Deterministic camera-robust view of the existing 32x225 feature contract."""

import numpy as np

TRANSFORM = "upperbody-wrist-relative-v1"


def camera_features(features):
    """Keep hand location, normalize finger shape, omit off-camera body detail."""
    values = np.asarray(features, dtype=np.float32)
    if values.shape[-2:] != (32, 225) or not np.isfinite(values).all():
        raise ValueError("Kamera özellikleri sonlu 32×225 biçiminde olmalı.")
    points = values.reshape(*values.shape[:-2], 32, 75, 3).copy()
    points[..., 1:11, :] = 0  # Face detail varies with detector and signer.
    points[..., 17:33, :] = 0  # Pose finger estimates and lower body are not sign evidence.
    points[..., :33, 2] = (points[..., :33, 2] > 0.1).astype(np.float32)
    for start in (33, 54):
        hand = points[..., start : start + 21, :]
        visible = hand[..., 0, 2] > 0
        wrist = hand[..., :1, :2].copy()
        palm = np.linalg.norm(hand[..., 5, :2] - hand[..., 17, :2], axis=-1)
        # Retain absolute wrist position while separating shape from hand size.
        hand[..., 1:, :2] = (hand[..., 1:, :2] - wrist) / np.maximum(palm[..., None, None], 0.06)
        hand[...] = np.where(visible[..., None, None], hand, 0)
    return points.reshape(values.shape)
