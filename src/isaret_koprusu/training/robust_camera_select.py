"""Validation-only calibration and all-word release gates for robust candidates."""

import csv
import json
import shutil
from pathlib import Path

import numpy as np

from ..application.policies import DecisionPolicy, classification_metrics, decide
from ..application.pose import CONTRACT
from ..application.robust_features import TRANSFORM
from .research_data import file_hash, write_json


def evaluate(raw, labels, visible, temperature, support):
    logits = np.log(np.maximum(raw[:, :50], 1e-30)) / temperature
    probabilities = np.exp(logits - logits.max(1, keepdims=True))
    probabilities /= probabilities.sum(1, keepdims=True)
    prediction = decide(
        probabilities, visible, np.ones(len(labels), bool), DecisionPolicy("C", 0.7, 0.05, 24)
    )
    prediction[raw[:, :50].sum(1) < support] = -1
    metrics = classification_metrics(labels, prediction)
    closed = probabilities.argmax(1)
    rows = []
    for index in range(50):
        mask = labels == index
        rows.append(
            {
                "index": index,
                "samples": int(mask.sum()),
                "top1": float((closed[mask] == index).mean()),
                "correct_accept": float((prediction[mask] == index).mean()),
                "wrong_accept": float(
                    ((prediction[mask] >= 0) & (prediction[mask] != index)).mean()
                ),
                "rejected": float((prediction[mask] < 0).mean()),
            }
        )
    compact = {
        key: metrics[key]
        for key in ("macro_f1", "coverage", "accepted_accuracy", "outside_acceptance", "accuracy")
    }
    compact["min_class_top1"] = min(row["top1"] for row in rows)
    compact["min_class_correct_accept"] = min(row["correct_accept"] for row in rows)
    return compact, rows


def main():
    root = Path(__file__).resolve().parents[3]
    source = root / "reports/camera_robust"
    output = root / "reports/camera_robust_selection"
    output.mkdir(exist_ok=True)
    protocol_path = source / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    original_source = root / "work/protocol_snapshots/robust_camera_train_before_attention.py"
    if (
        file_hash(original_source)
        != protocol["code_sha256"]["src/isaret_koprusu/training/robust_camera_train.py"]
    ):
        raise ValueError("İlk eğitim kodunun arşiv özeti uyuşmuyor.")
    feature_path = root / "src/isaret_koprusu/application/robust_features.py"
    if (
        file_hash(feature_path)
        != protocol["code_sha256"]["src/isaret_koprusu/application/robust_features.py"]
    ):
        raise ValueError("Özellik dönüşümü eğitimden sonra değişmiş.")
    with np.load(root / "data/research/features.npz", allow_pickle=False) as data:
        mask = ~data["technical_validation"]
        labels = data["y_validation"][mask]
        features = data["X_validation"][mask]
    visible = (features.reshape(-1, 32, 75, 3)[:, :, 33:, 2] > 0).any(2).sum(1)
    classes = json.loads((root / "models/research/bundle.json").read_text(encoding="utf-8"))[
        "classes"
    ]
    runs = sorted(source.glob("*_validation_scores.npy"))
    selection_protocol = {
        "selection": protocol["selection"],
        "deployment_gate": protocol["deployment_gate"],
        "temperatures": protocol["temperature_grid"],
        "supported_thresholds": protocol["supported_threshold_grid"],
        "validation_only": True,
        "test_used_for_selection": False,
        "candidates": {path.name: file_hash(path) for path in runs},
        "original_protocol_sha256": file_hash(protocol_path),
        "code_sha256": file_hash(Path(__file__)),
        "completed_runs": len(runs),
        "planned_runs": 6,
        "initial_experiment_stopped_for_nested_cv": True,
        "attention_cv_selection_finished": False,
    }
    lock = output / "protocol.json"
    if lock.exists() and json.loads(lock.read_text(encoding="utf-8")) != selection_protocol:
        raise ValueError("Doğrulama seçimi protokolü farklı; yeni sürüm klasörü gerekli.")
    write_json(lock, selection_protocol)
    trials = []
    for scores_path in runs:
        name = scores_path.name.removesuffix("_validation_scores.npy")
        metadata = json.loads((source / f"{name}.json").read_text(encoding="utf-8"))
        model_path = root / "models/camera_robust" / f"{name}.keras"
        if metadata["protocol_sha256"] != file_hash(protocol_path) or metadata[
            "model_sha256"
        ] != file_hash(model_path):
            raise ValueError("Aday model eğitim kaydıyla uyuşmuyor.")
        raw = np.load(scores_path, allow_pickle=False)
        if (
            raw.shape != (len(labels), 51)
            or not np.isfinite(raw).all()
            or not np.allclose(raw.sum(1), 1, atol=1e-5)
        ):
            raise ValueError("Doğrulama skorları geçersiz.")
        for temperature in protocol["temperature_grid"]:
            for support in protocol["supported_threshold_grid"]:
                metrics, rows = evaluate(raw, labels, visible, temperature, support)
                gate = protocol["deployment_gate"]
                passed = (
                    metrics["coverage"] >= gate["known_coverage_min"]
                    and (metrics["accepted_accuracy"] or 0) >= gate["known_accepted_accuracy_min"]
                    and metrics["outside_acceptance"] <= gate["outside_acceptance_max"]
                    and metrics["macro_f1"] >= gate["macro_f1_min"]
                    and metrics["min_class_top1"] >= gate["min_class_top1_min"]
                    and metrics["min_class_correct_accept"] >= gate["min_class_correct_accept_min"]
                )
                trials.append(
                    {
                        "run": name,
                        "temperature": temperature,
                        "minimum_supported_score": support,
                        "metrics": metrics,
                        "gate_passed": passed,
                        "classes": rows,
                    }
                )
    passing = [trial for trial in trials if trial["gate_passed"]]
    write_json(output / "trials.json", trials)
    if not passing:
        write_json(
            output / "selection.json",
            {"ready": False, "reason": "No candidate passed every all-word gate."},
        )
        print("NO_ROBUST_CANDIDATE_PASSED", flush=True)
        return
    chosen = max(
        passing,
        key=lambda t: (
            t["metrics"]["min_class_correct_accept"],
            t["metrics"]["macro_f1"],
            -t["metrics"]["outside_acceptance"],
        ),
    )
    for row in chosen["classes"]:
        row.update({"id": classes[row["index"]]["id"], "word": classes[row["index"]]["word"]})
    with (output / "validation_classes.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(chosen["classes"][0]))
        writer.writeheader()
        writer.writerows(chosen["classes"])
    write_json(
        output / "selection.json",
        {
            "ready": True,
            "selected": chosen,
            "source_validation_only": True,
            "camera_accuracy_measured": False,
            "cv_final_model": False,
        },
    )
    destination = root / "models/camera_v3"
    destination.mkdir(exist_ok=True)
    model_path = root / "models/camera_robust" / f"{chosen['run']}.keras"
    bundle = {
        "contract": CONTRACT,
        "input_shape": [32, 225],
        "classes": classes,
        "model": model_path.name,
        "model_sha256": file_hash(model_path),
        "feature_transform": TRANSFORM,
        "transform_sha256": file_hash(feature_path),
        "temperature": chosen["temperature"],
        "minimum_supported_score": chosen["minimum_supported_score"],
        "outside_output_index": 50,
        "policy": DecisionPolicy("C", 0.7, 0.05, 24).to_dict(),
        "runtime_profile": "camera-v3-global-bones-outside",
        "validation_selection_sha256": file_hash(output / "selection.json"),
        "source_training_protocol_sha256": file_hash(protocol_path),
        "attention": False,
        "nested_cv_final_model": False,
        "historical_test_already_seen_for_previous_versions": True,
        "physical_camera_accuracy_measured": False,
    }
    shutil.copy2(model_path, destination / model_path.name)
    write_json(destination / "bundle.json", bundle)
    print("ROBUST_CANDIDATE_STAGED", chosen["run"], chosen["metrics"], flush=True)


if __name__ == "__main__":
    main()
