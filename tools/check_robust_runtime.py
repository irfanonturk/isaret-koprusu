"""Actual local model agrees with cached validation probabilities; no user media."""

import json
import time
from pathlib import Path

import numpy as np

from isaret_koprusu.infrastructure.recognition.bundle import active_model_directory
from isaret_koprusu.infrastructure.recognition.robust_model import (
    RobustCameraModel,
    assessment_from_probabilities,
)


def main():
    root = Path(__file__).resolve().parents[1]
    directory = active_model_directory(root)
    model = RobustCameraModel(directory)
    with np.load(root / "data/research/features.npz", allow_pickle=False) as data:
        mask = ~data["technical_validation"]
        features = data["X_validation"][mask]
        labels = data["y_validation"][mask]
    if directory.name == "camera_final":
        report_directory = root / "reports/camera_final"
        selection = json.loads((report_directory / "selection.json").read_text(encoding="utf-8"))
        name = selection["selected"]["run"]
        expected = np.load(report_directory / f"{name}_validation.npy", allow_pickle=False)
    else:
        report_directory = root / "reports/camera_robust_selection"
        expected = np.load(
            root / "reports/camera_robust/gru_42_validation_scores.npy", allow_pickle=False
        )
    selected = [np.flatnonzero(labels == i)[0] for i in range(50)]
    selected.extend(np.flatnonzero(labels < 0)[:10].tolist())
    latency = []
    for index in selected:
        started = time.perf_counter()
        actual = model.assess(features[index])
        latency.append((time.perf_counter() - started) * 1000)
        reference = assessment_from_probabilities(
            expected[index : index + 1], model.temperature, model.minimum_support
        )
        np.testing.assert_allclose(actual.probabilities, reference.probabilities, atol=2e-5)
        np.testing.assert_allclose(actual.supported_score, reference.supported_score, atol=2e-5)
    report = {
        "checked_examples": len(selected),
        "known_classes": 50,
        "outside_examples": 10,
        "cached_predictions_match": True,
        "model_profile": model.bundle["runtime_profile"],
        "ensemble_members": len(model.models),
        "inference_ms_median": float(np.median(latency)),
        "inference_ms_p95": float(np.percentile(latency, 95)),
        "physical_camera_opened": False,
    }
    output = report_directory / "runtime_check.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
