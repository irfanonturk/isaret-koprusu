"""Local 50-word model with a separately learned outside-vocabulary output."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ...application.robust_features import TRANSFORM, robust_features
from ...domain.communication import ModelAssessment
from .research import ResearchModel


def assessment_from_probabilities(values, temperature, minimum_support):
    values = np.asarray(values, dtype=np.float64)
    if (
        values.shape != (1, 51)
        or not np.isfinite(values).all()
        or (values < 0).any()
        or not np.allclose(values.sum(1), 1, atol=1e-5)
    ):
        raise ValueError("Model olasılıkları geçersiz.")
    supported = float(values[0, :50].sum())
    logits = np.log(np.maximum(values[0, :50], 1e-30)) / temperature
    conditional = np.exp(logits - logits.max())
    conditional /= conditional.sum()
    return ModelAssessment(tuple(conditional.tolist()), supported, minimum_support)


class RobustCameraModel(ResearchModel):
    output_size = 51

    def __init__(self, directory: Path):
        bundle = json.loads((directory / "bundle.json").read_text(encoding="utf-8"))
        feature_file = Path(__file__).parents[2] / "application/robust_features.py"
        self.temperature = bundle.get("temperature")
        self.minimum_support = bundle.get("minimum_supported_score")
        if (
            bundle.get("feature_transform") != TRANSFORM
            or bundle.get("transform_sha256")
            != hashlib.sha256(feature_file.read_bytes()).hexdigest()
            or bundle.get("outside_output_index") != 50
            or not isinstance(self.temperature, (int, float))
            or not np.isfinite(self.temperature)
            or not 0.5 <= self.temperature <= 4
            or not isinstance(self.minimum_support, (int, float))
            or not np.isfinite(self.minimum_support)
            or not 0 < self.minimum_support < 1
        ):
            raise ValueError("Kamera modeli dönüşümü veya kapsam denetimi uyuşmuyor.")
        super().__init__(directory)

    def assess(self, features):
        raw = super().predict(robust_features(features))
        return assessment_from_probabilities(raw, self.temperature, self.minimum_support)

    def predict(self, features):
        return np.asarray([self.assess(features).probabilities])
