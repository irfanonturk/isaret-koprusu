"""Shared source/camera feature contract for the submitted 2209-A protocol."""

from dataclasses import dataclass

import numpy as np

STEPS = 32
POINTS = 75
FEATURES = 225
CONTRACT = "autsl75-xy-visibility-32-v1"


@dataclass(frozen=True)
class PoseSequence:
    features: np.ndarray
    detected_frames: int


def validate_points(points, confidence):
    xy = np.asarray(points, dtype=np.float32)
    conf = np.asarray(confidence, dtype=np.float32)
    if xy.ndim != 3 or not 1 <= len(xy) <= 4096 or xy.shape[1:] != (75, 2):
        raise ValueError("Noktalar zaman × 75 × 2 biçiminde olmalı.")
    if conf.shape != xy.shape[:2] or not np.isfinite(xy).all() or not np.isfinite(conf).all():
        raise ValueError("Nokta ve görünürlük dizileri sonlu ve aynı uzunlukta olmalı.")
    if np.any(conf < 0) or np.any(conf > 1):
        raise ValueError("Görünürlük değerleri 0–1 aralığında olmalı.")
    if not np.isin(conf[:, 33:], [0, 1]).all():
        raise ValueError("El algılanma maskesi yalnızca 0 veya 1 olabilir.")
    return xy, conf


def prepare_pose(points, confidence):
    """Body 0:33, left 33:54, right 54:75; no learned test statistics."""
    xy, conf = validate_points(points, confidence)
    indices = np.rint(np.linspace(0, len(xy) - 1, STEPS)).astype(int)
    xy, conf = xy[indices], conf[indices]
    visible = conf > 0.1
    shoulders = visible[:, 11] & visible[:, 12]
    if not shoulders.any():
        raise ValueError("Geçerli omuz çifti bulunamadı. Omuzlarınızı kadraja alın.")
    center = np.median((xy[shoulders, 11] + xy[shoulders, 12]) / 2, axis=0)
    scale = float(np.median(np.linalg.norm(xy[shoulders, 11] - xy[shoulders, 12], axis=1)))
    if not np.isfinite(scale) or scale < 1e-6:
        raise ValueError("Omuz ölçeği geçersiz veya çok küçük.")
    normalized = (xy - center) / scale
    # Mask after normalization: absent hands must remain exact zeros.
    normalized[~visible] = 0
    sampled = np.concatenate([normalized, conf[:, :, None]], axis=-1)
    if not np.isfinite(sampled).all():
        raise ValueError("Normalize noktalar geçersiz.")
    return PoseSequence(
        sampled.reshape(STEPS, FEATURES).astype(np.float32),
        int((conf[:, 33:] > 0).any(axis=1).sum()),
    )


def camera_points(body, left, right):
    """Adapt detector values, preserving anatomical left/right and raw x/y units."""
    xy = np.zeros((75, 2), np.float32)
    conf = np.zeros(75, np.float32)
    if body is not None:
        if len(body) != 33:
            raise ValueError("Vücut noktası sayısı 33 olmalı.")
        for i, p in enumerate(body):
            xy[i] = p.x, p.y
            conf[i] = p.visibility
    for start, hand in ((33, left), (54, right)):
        if hand is not None:
            if len(hand) != 21:
                raise ValueError("El noktası sayısı 21 olmalı.")
            xy[start : start + 21] = [(p.x, p.y) for p in hand]
            conf[start : start + 21] = 1
    return xy, conf
