"""Validation-derived numerical stress tests; no camera, new labels or model tuning."""

import csv
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np

from isaret_koprusu.application.robust_features import robust_features
from isaret_koprusu.infrastructure.recognition.bundle import (
    active_model_directory,
    read_model_bundle,
)
from isaret_koprusu.training.research_data import file_hash, write_json
from isaret_koprusu.training.research_train import initialize_tensorflow
from isaret_koprusu.training.robust_camera_select import evaluate


def variants(source):
    yield "original", source
    rng = np.random.default_rng(2209)
    points = source.reshape(-1, 32, 75, 3).copy()
    points[..., :2] += rng.normal(0, 0.005, points[..., :2].shape) * (points[..., 2:3] > 0.1)
    yield "landmark_jitter_0.005", points.reshape(source.shape)
    for degrees in (-5, 5):
        points = source.reshape(-1, 32, 75, 3).copy()
        angle = np.deg2rad(degrees)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        points[..., :2] = points[..., :2] @ rotation
        yield f"camera_roll_{degrees}_degrees", points.reshape(source.shape)
    for exponent in (0.8, 1.2):
        indices = np.rint(np.linspace(0, 1, 32) ** exponent * 31).astype(int)
        yield f"complete_time_warp_{exponent}", source[:, indices]
    indices = np.rint(np.linspace(0, 31, 12)).astype(int)
    yield (
        "twelve_steps_resampled_to_32",
        source[:, indices][:, np.rint(np.linspace(0, 11, 32)).astype(int)],
    )
    points = source.reshape(-1, 32, 75, 3).copy()
    points[:, 13:17, 33:] = 0
    yield "four_step_hand_gap", points.reshape(source.shape)
    points = source.reshape(-1, 32, 75, 3).copy()
    points[:, :, 33:] = 0
    yield "no_hands_quality_rejection", points.reshape(source.shape)


def main():
    root = Path(__file__).resolve().parents[1]
    directory = active_model_directory(root)
    if directory.name not in ("camera_final", "camera_v3"):
        raise ValueError("Robust kamera sürümü gerekli.")
    bundle, members = read_model_bundle(directory)
    with np.load(root / "data/research/features.npz", allow_pickle=False) as data:
        mask = ~data["technical_validation"]
        raw, labels = data["X_validation"][mask], data["y_validation"][mask]
    output = root / "reports/release"
    output.mkdir(exist_ok=True)
    tf = initialize_tensorflow()
    models = [
        tf.keras.models.load_model(directory / member["model"], compile=False, safe_mode=True)
        for member in members
    ]

    @tf.function(input_signature=[tf.TensorSpec((None, 32, 225), tf.float32)])
    def infer(features):
        return tf.add_n([model(features, training=False) for model in models]) / len(models)

    def predict(features):
        return np.concatenate(
            [np.asarray(infer(features[i : i + 128])) for i in range(0, len(features), 128)]
        )

    results, rows = {}, []
    for name, values in variants(raw):
        visible = (values.reshape(-1, 32, 75, 3)[:, :, 33:, 2] > 0).any(2).sum(1)
        features = robust_features(values)
        probabilities = predict(features)
        if not np.isfinite(probabilities).all() or not np.allclose(
            probabilities.sum(1), 1, atol=1e-5
        ):
            raise ValueError("Stres testinde geçersiz model çıktısı.")
        metrics, classes = evaluate(
            probabilities, labels, visible, bundle["temperature"], bundle["minimum_supported_score"]
        )
        if name == "no_hands_quality_rejection":
            assert metrics["coverage"] == 0 and metrics["outside_acceptance"] == 0
        for row in classes:
            rows.append({"variant": name, "word": bundle["classes"][row["index"]]["word"], **row})
        results[name] = metrics
        print("OFFLINE_STRESS", name, metrics, flush=True)
    with (output / "robustness_classes.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(
        output / "robustness.json",
        {
            "model_profile": bundle["runtime_profile"],
            "bundle_sha256": file_hash(directory / "bundle.json"),
            "variants": results,
            "classes": 50,
            "source": "official validation excluding technical fixtures, already used for selection",
            "independent_test_cohort": False,
            "stress_results_used_to_tune_model_or_policy": False,
            "physical_camera_opened": False,
            "linguistic_correctness_of_perturbed_signs_verified": False,
            "scope": "numerical stability and synthetic perturbations; not proof of novice/live-camera performance",
        },
    )


if __name__ == "__main__":
    main()
