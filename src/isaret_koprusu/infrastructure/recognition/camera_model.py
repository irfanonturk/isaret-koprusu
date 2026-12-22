"""Versioned camera development model; frozen research artifacts stay separate."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ...application.camera_features import TRANSFORM, camera_features
from .research import ResearchModel


class CameraModel(ResearchModel):
    def __init__(self, directory: Path):
        bundle = json.loads((directory / "bundle.json").read_text(encoding="utf-8"))
        feature_file = Path(__file__).parents[2] / "application/camera_features.py"
        self.temperature = bundle.get("temperature", 1.0)
        if (
            bundle.get("feature_transform") != TRANSFORM
            or bundle.get("transform_sha256")
            != hashlib.sha256(feature_file.read_bytes()).hexdigest()
            or not isinstance(self.temperature, (int, float))
            or not np.isfinite(self.temperature)
            or not 0.5 <= self.temperature <= 4
        ):
            raise ValueError("Kamera modelinin özellik dönüşümü veya kalibrasyonu uyuşmuyor.")
        super().__init__(directory)

    def predict(self, features):
        values = super().predict(camera_features(features))
        if self.temperature == 1:
            return values
        logits = np.log(np.maximum(values, 1e-30)) / self.temperature
        calibrated = np.exp(logits - logits.max(axis=1, keepdims=True))
        return calibrated / calibrated.sum(axis=1, keepdims=True)
