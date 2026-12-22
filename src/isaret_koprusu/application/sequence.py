"""Shared numerical preprocessing contract for training and inference."""

import numpy as np

from ..domain.feature_spec import DIM, STEPS, VERSION

__all__ = ["DIM", "STEPS", "VERSION", "resample", "quality"]


def resample(frames, times=None, steps=STEPS):
    values = np.asarray(frames, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != DIM or len(values) < 2:
        raise ValueError("En az iki geçerli özellik karesi gerekli.")
    if not np.isfinite(values).all():
        raise ValueError("Özellikler sonlu sayılar olmalı.")
    t = np.arange(len(values)) if times is None else np.asarray(times, dtype=float)
    if len(t) != len(values) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Zamanlar kesin artan ve karelerle aynı uzunlukta olmalı.")
    targets = np.linspace(t[0], t[-1], steps)
    return np.stack([np.interp(targets, t, values[:, i]) for i in range(DIM)], axis=1).astype(
        "float32"
    )


def quality(frames):
    values = np.asarray(frames)
    if values.ndim != 2 or len(values) == 0 or values.shape[1] != DIM:
        return 0.0
    return float(np.mean((values[:, -1] > 0.5) & (values[:, -3:-1].max(axis=1) > 0.5)))
