"""Evaluate a fixed camera release on source test signers; never select or retrain."""

import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np

from isaret_koprusu.application.camera_features import camera_features
from isaret_koprusu.application.policies import classification_metrics, decide
from isaret_koprusu.infrastructure.recognition.camera_model import CameraModel
from isaret_koprusu.training.research_data import file_hash, write_json
from isaret_koprusu.training.research_train import initialize_tensorflow


def main():
    root = Path(__file__).resolve().parents[1]
    report = root / "reports/camera_candidate"
    bundle_path = root / "models/camera_v2/bundle.json"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    identity = {
        "bundle_sha256": file_hash(bundle_path),
        "model_sha256": file_hash(bundle_path.parent / bundle["model"]),
        "selection_sha256": file_hash(report / "selection.json"),
        "features_sha256": file_hash(root / "data/research/features.npz"),
        "feature_transform_sha256": file_hash(
            root / "src/isaret_koprusu/application/camera_features.py"
        ),
        "policy": bundle["policy"],
        "temperature": bundle["temperature"],
    }
    lock = report / "test_release_lock.json"
    if lock.exists():
        if json.loads(lock.read_text(encoding="utf-8"))["identity"] != identity:
            raise ValueError("Bu test değerlendirmesine ait sürüm değişmiş; ayrı deney gerekir.")
    else:
        write_json(
            lock,
            {"identity": identity, "locked_before_test_read": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
        )
    tf = initialize_tensorflow()
    model = CameraModel(bundle_path.parent)
    with np.load(root / "data/research/features.npz", allow_pickle=False) as data:
        features, truth, visible, valid, samples = (
            data[key] for key in ("X_test", "y_test", "detected_test", "valid_test", "id_test")
        )

    @tf.function(input_signature=[tf.TensorSpec((None, 32, 225), tf.float32)])
    def forward(values):
        return model.model(values, training=False)

    raw = np.concatenate(
        [
            np.asarray(forward(camera_features(features[i : i + 128])))
            for i in range(0, len(features), 128)
        ]
    ).astype(np.float64)
    logits = np.log(np.maximum(raw, 1e-30)) / model.temperature
    scores = np.exp(logits - logits.max(1, keepdims=True))
    scores /= scores.sum(1, keepdims=True)
    for i in range(3):
        np.testing.assert_allclose(model.predict(features[i])[0], scores[i], atol=2e-5)
    predicted = decide(scores, visible, valid, model.policy)
    metrics = classification_metrics(truth, predicted)
    known = truth >= 0
    closed = scores.argmax(1)
    words = [c["word"] for c in bundle["classes"]]
    classes = []
    for index, word in enumerate(words):
        mask = truth == index
        classes.append(
            {
                "word": word,
                "samples": int(mask.sum()),
                "top1_correct": int((closed[mask] == index).sum()),
                "correct_accepted": int((predicted[mask] == index).sum()),
                "rejected": int((predicted[mask] < 0).sum()),
                "wrong_accepted": int(((predicted[mask] >= 0) & (predicted[mask] != index)).sum()),
            }
        )
    result = {
        "model": bundle["model"],
        "runtime_profile": bundle["runtime_profile"],
        "identity": identity,
        "source_test_only": True,
        "test_used_for_model_or_temperature_selection": False,
        "physical_camera_opened": False,
        "live_camera_accuracy_measured": False,
        "weights_or_thresholds_changed": False,
        "closed_known_accuracy": float((closed[known] == truth[known]).mean()),
        "metrics": metrics,
        "classes": classes,
        "limitation": "Same public source domain; source test had been evaluated for the historical baseline. Not a new external webcam cohort.",
    }
    write_json(report / "test_evaluation.json", result)
    with (report / "class_test.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(classes[0]))
        writer.writeheader()
        writer.writerows(classes)
    print(
        json.dumps(
            {
                "closed_known_accuracy": result["closed_known_accuracy"],
                **{
                    key: metrics[key]
                    for key in (
                        "known_samples",
                        "coverage",
                        "accepted_accuracy",
                        "outside_samples",
                        "outside_acceptance",
                        "macro_f1",
                    )
                },
                "focus_classes": [
                    c for c in classes if c["word"] in ("Ben", "Sen", "Biz", "Aile", "Çay", "Kitap")
                ],
                "classes_below_80pct_top1": sum(
                    c["top1_correct"] / c["samples"] < 0.8 for c in classes
                ),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
