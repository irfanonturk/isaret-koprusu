"""Locked evaluation after validation selection; never tunes on the reused test set."""

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np

from ..application.robust_features import robust_features
from ..infrastructure.recognition.bundle import read_model_bundle
from .research_data import file_hash, write_json
from .research_train import initialize_tensorflow
from .robust_camera_select import evaluate


def main(final=False):
    root = Path(__file__).resolve().parents[3]
    model_directory = root / ("models/camera_final" if final else "models/camera_v3")
    report = root / ("reports/camera_final" if final else "reports/camera_robust_selection")
    bundle, members = read_model_bundle(model_directory)
    model_path = model_directory / bundle["model"]
    if file_hash(model_path) != bundle["model_sha256"]:
        raise ValueError("Kilitlenecek model özeti farklı.")
    selection = report / "selection.json"
    if file_hash(selection) != bundle["validation_selection_sha256"]:
        raise ValueError("Doğrulama seçimi değişmiş.")
    lock = {
        "bundle_sha256": file_hash(model_directory / "bundle.json"),
        "model_sha256": file_hash(model_path),
        "selection_sha256": file_hash(selection),
        "features_sha256": file_hash(root / "data/research/features.npz"),
        "transform_sha256": file_hash(root / "src/isaret_koprusu/application/robust_features.py"),
        "test_used_for_selection": False,
        "benchmark_seen_for_previous_versions": True,
        "new_independent_external_cohort": False,
        "physical_camera_accuracy_measured": False,
    }
    if final:
        lock.update({"members": members, "evaluation_code_sha256": file_hash(Path(__file__))})
    path = report / "test_release_lock.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != lock:
        raise ValueError("Kilitli test modeli veya seçimi değiştirilmiş.")
    write_json(path, lock)
    if (report / "test_evaluation.json").exists():
        print("LOCKED_TEST_ALREADY_REPORTED")
        return
    with np.load(root / "data/research/features.npz", allow_pickle=False) as data:
        raw, labels = data["X_test"], data["y_test"]
    visible = (raw.reshape(-1, 32, 75, 3)[:, :, 33:, 2] > 0).any(2).sum(1)
    tf = initialize_tensorflow()
    models = [
        tf.keras.models.load_model(model_directory / member["model"], compile=False, safe_mode=True)
        for member in members
    ]
    features = robust_features(raw)

    @tf.function(input_signature=[tf.TensorSpec((None, 32, 225), tf.float32)])
    def run(batch):
        return tf.add_n([model(batch, training=False) for model in models]) / len(models)

    scores = np.concatenate(
        [np.asarray(run(features[i : i + 128])) for i in range(0, len(labels), 128)]
    )
    metrics, rows = evaluate(
        scores, labels, visible, bundle["temperature"], bundle["minimum_supported_score"]
    )
    for row in rows:
        row.update(
            {
                "id": bundle["classes"][row["index"]]["id"],
                "word": bundle["classes"][row["index"]]["word"],
            }
        )
    write_json(
        report / "test_evaluation.json",
        {
            "metrics": metrics,
            "classes": rows,
            "lock": lock,
            "known_samples": int((labels >= 0).sum()),
            "outside_samples": int((labels < 0).sum()),
        },
    )
    with (report / "test_classes.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("LOCKED_ROBUST_TEST", metrics, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    main(parser.parse_args().final)
