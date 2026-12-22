"""Validation-only coordinate audit; fixed weights/policy, no retraining or test use."""

import json
import os
from pathlib import Path

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np  # noqa: E402

from isaret_koprusu.application.policies import classification_metrics, decide  # noqa: E402
from isaret_koprusu.application.pose import prepare_pose  # noqa: E402
from isaret_koprusu.infrastructure.recognition.research import ResearchModel  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    cache = np.load(ROOT / "data/research/features.npz", allow_pickle=False)
    features = cache["X_validation"]
    truth, valid, detected = (
        cache[key] for key in ("y_validation", "valid_validation", "detected_validation")
    )
    model = ResearchModel(ROOT / "models/research")
    original = features.reshape(-1, 32, 75, 3)
    outputs, difference = {}, None
    for name in ("square_source", "landscape_uncorrected", "landscape_corrected"):
        transformed = np.zeros_like(features)
        for index, record in enumerate(original):
            if not valid[index]:
                continue
            xy, confidence = record[:, :, :2].copy(), record[:, :, 2]
            if name != "square_source":
                xy[:, :, 1] *= 4 / 3
            if name == "landscape_corrected":
                xy *= np.array([1, 3 / 4], np.float32)
            transformed[index] = prepare_pose(xy, confidence).features
        if name == "landscape_corrected":
            difference = float(np.max(np.abs(transformed[valid] - features[valid])))
        scores = np.concatenate(
            [
                model.model(batch, training=False).numpy()
                for batch in np.array_split(transformed, max(1, len(features) // 128))
            ]
        )
        prediction = decide(scores, detected, valid, model.policy)
        metrics = classification_metrics(truth, prediction)
        known = (truth >= 0) & valid
        ev = (truth == 8) & valid
        summary = {
            key: metrics[key]
            for key in (
                "known_samples",
                "coverage",
                "accepted_accuracy",
                "outside_acceptance",
                "macro_f1",
            )
        }
        summary["closed_known_accuracy"] = float((scores.argmax(1)[known] == truth[known]).mean())
        summary["ev_samples"] = int(ev.sum())
        summary["ev_closed_accuracy"] = float((scores.argmax(1)[ev] == truth[ev]).mean())
        outputs[name] = summary
        print(name, json.dumps(summary), flush=True)
    report = {
        "split": "validation_only",
        "test_used": False,
        "training_performed": False,
        "weights_sha256": model.bundle["model_sha256"],
        "policy": model.policy.to_dict(),
        "kind": "simulated aspect-ratio coordinate perturbation; not physical camera accuracy",
        "corrected_max_abs_feature_difference": difference,
        "metrics": outputs,
        "source_resolution": "512x512 (AUTSL owner documentation)",
        "source_url": "https://cvml.ankara.edu.tr/datasets/",
    }
    (ROOT / "reports/verification/camera-geometry-validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    assert difference < 1e-5, difference


if __name__ == "__main__":
    main()
