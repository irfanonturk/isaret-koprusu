"""Inner-CV configuration selection, three seeded refits and validation-only release."""

import argparse
import json
import os
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np

from ..application.robust_features import robust_features
from .research_data import file_hash, write_json
from .research_train import initialize_tensorflow
from .robust_camera_cv import weights
from .robust_camera_select import evaluate
from .robust_camera_train import build_model, make_dataset


def choose_configuration(folds):
    if sorted(fold["fold"] for fold in folds) != list(range(1, 6)):
        raise ValueError("Beş dış kat tamamlanmamış.")
    counts = Counter()
    scores, configurations = defaultdict(list), {}
    for fold in folds:
        config = fold["selected_from_inner_only"]
        identifier = config["id"]
        if identifier in configurations and config != configurations[identifier]:
            raise ValueError("Katlar arasında aynı adlı konfigürasyon farklı.")
        counts[identifier] += 1
        scores[identifier].append(fold["inner_metrics"]["macro_f1"])
        configurations[identifier] = config
    chosen = max(counts, key=lambda key: (counts[key], np.mean(scores[key]), key))
    return configurations[chosen], dict(counts)


def passes_gate(metrics, baseline):
    return {
        "known_coverage": metrics["coverage"] >= baseline["coverage"],
        "known_correct_accept": metrics["accuracy"] >= baseline["accuracy"],
        "accepted_accuracy": (metrics["accepted_accuracy"] or 0) >= 0.98,
        "outside_acceptance": metrics["outside_acceptance"] <= baseline["outside_acceptance"],
        "macro_f1": metrics["macro_f1"] >= baseline["macro_f1"],
        "worst_class_top1": metrics["min_class_top1"] >= 0.65,
        "worst_class_correct_accept": metrics["min_class_correct_accept"]
        >= baseline["min_class_correct_accept"],
    }


def main(wait=False):
    root = Path(__file__).resolve().parents[3]
    cv_directory = root / "reports/camera_robust_cv_attention"
    summary_path = cv_directory / "summary.json"
    deadline, last = time.monotonic() + 7200, -1
    while not summary_path.is_file():
        if not wait or time.monotonic() >= deadline:
            raise ValueError("Çapraz doğrulama henüz tamamlanmadı.")
        count = len(list(cv_directory.glob("fold_[1-5].json")))
        if count != last:
            print(f"WAITING_GROUPED_CV {count}/5", flush=True)
            last = count
        time.sleep(5)
    cv = json.loads(summary_path.read_text(encoding="utf-8"))
    cv_protocol = json.loads((cv_directory / "protocol.json").read_text(encoding="utf-8"))
    for name, digest in cv_protocol["code_sha256"].items():
        if file_hash(root / name) != digest:
            raise ValueError("Çapraz doğrulama kodu değişmiş.")
    config, votes = choose_configuration(cv["folds"])
    train_path = root / "data/camera_robust/train.npz"
    if file_hash(train_path) != cv_protocol["dataset_sha256"]:
        raise ValueError("Çapraz doğrulama eğitim verisi değişmiş.")
    report = root / "reports/camera_final"
    models = root / "models/camera_final_candidates"
    report.mkdir(exist_ok=True)
    models.mkdir(exist_ok=True)
    baseline = json.loads(
        (root / "reports/camera_robust_selection/selection.json").read_text(encoding="utf-8")
    )["selected"]["metrics"]
    protocol = {
        "cv_summary_sha256": file_hash(summary_path),
        "configuration": config,
        "configuration_votes": votes,
        "configuration_selection": "most inner-selected winners; ties mean inner macroF1 then identifier; no outer metric used",
        "seeds": [42, 2026, 2209],
        "max_epochs": 80,
        "early_stopping": "official validation loss, patience12, restore best weights",
        "learning_rate_reduction": "official validation loss, patience5, factor0.5, min2e-5",
        "data_sha256": file_hash(train_path),
        "validation_cache_sha256": file_hash(root / "data/research/features.npz"),
        "validation_excludes_technical_fixtures": True,
        "baseline_selection_sha256": file_hash(
            root / "reports/camera_robust_selection/selection.json"
        ),
        "baseline_validation_metrics": baseline,
        "temperatures": [1.0, 1.25, 1.5, 2.0],
        "support_thresholds": [0.5, 0.65, 0.8, 0.9],
        "candidate_pool": "three completed seeds and their equal-probability ensemble",
        "selection": "passing gates; highest worst-class correct accept, macroF1, lower outside false accepts",
        "test_used_for_selection": False,
        "historical_test_seen_for_previous_versions": True,
        "outer_cv_performance_is_not_final_ensemble_performance": True,
        "physical_camera_used": False,
        "code_sha256": {
            name: file_hash(root / name)
            for name in (
                "src/isaret_koprusu/training/robust_finalize.py",
                "src/isaret_koprusu/training/robust_camera_train.py",
                "src/isaret_koprusu/training/robust_camera_select.py",
                "src/isaret_koprusu/application/robust_features.py",
            )
        },
    }
    path = report / "protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Son eğitim protokolü farklı; yeni deney dizini gerekli.")
    write_json(path, protocol)
    with np.load(train_path, allow_pickle=False) as data:
        train_x, train_y = robust_features(data["X"]), data["y"]
    with np.load(root / "data/research/features.npz", allow_pickle=False) as data:
        mask = ~data["technical_validation"]
        raw_validation, labels = data["X_validation"][mask], data["y_validation"][mask]
    validation_x = robust_features(raw_validation)
    visible = (raw_validation.reshape(-1, 32, 75, 3)[:, :, 33:, 2] > 0).any(2).sum(1)
    validation_y = np.where(labels < 0, 50, labels)
    validation_weights = np.where(labels < 0, 0.25, 1.0).astype(np.float32)
    train_weights = weights(train_y)
    tf = initialize_tensorflow()
    predictions = {}
    for seed in protocol["seeds"]:
        run = f"{config['family'].lower()}_{seed}"
        metadata_path, model_path = report / f"{run}.json", models / f"{run}.keras"
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if (
                metadata["model_sha256"] != file_hash(model_path)
                or metadata["protocol_sha256"] != file_hash(path)
                or metadata["validation_scores_sha256"]
                != file_hash(report / f"{run}_validation.npy")
            ):
                raise ValueError("Tamamlanmış son model kaydı uyuşmuyor.")
            values = np.load(report / f"{run}_validation.npy", allow_pickle=False)
            if (
                values.shape != (len(labels), 51)
                or not np.isfinite(values).all()
                or not np.allclose(values.sum(1), 1, atol=1e-5)
            ):
                raise ValueError("Tamamlanmış modelin doğrulama skorları geçersiz.")
            predictions[run] = values
            continue
        tf.keras.backend.clear_session()
        model = build_model(tf, config["family"], seed, attention=config["attention"])
        model.optimizer.learning_rate.assign(config["learning_rate"])
        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.Dropout):
                layer.rate = config["dropout"]
        began = time.perf_counter()

        class Progress(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                state = {
                    "run": run,
                    "epoch": epoch + 1,
                    "seconds": time.perf_counter() - began,
                    **(logs or {}),
                }
                write_json(report / "progress.json", state)
                if epoch % 5 == 0:
                    print("FINAL_EPOCH", json.dumps(state), flush=True)

        history = model.fit(
            make_dataset(tf, train_x, train_y, train_weights, seed, True),
            validation_data=make_dataset(tf, validation_x, validation_y, validation_weights, seed),
            epochs=protocol["max_epochs"],
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=12, restore_best_weights=True
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", patience=5, factor=0.5, min_lr=0.00002
                ),
                Progress(),
            ],
            verbose=0,
        )
        model.save(model_path)

        @tf.function(input_signature=[tf.TensorSpec((None, 32, 225), tf.float32)])
        def infer(batch):
            return model(batch, training=False)

        values = np.concatenate(
            [np.asarray(infer(validation_x[i : i + 128])) for i in range(0, len(labels), 128)]
        )
        predictions[run] = values
        np.save(report / f"{run}_validation.npy", values, allow_pickle=False)
        write_json(report / f"{run}_history.json", history.history)
        write_json(
            metadata_path,
            {
                "run": run,
                "seed": seed,
                "epochs": len(history.history["loss"]),
                "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
                "model_sha256": file_hash(model_path),
                "protocol_sha256": file_hash(path),
                "validation_scores_sha256": file_hash(report / f"{run}_validation.npy"),
                "training_seconds": time.perf_counter() - began,
            },
        )
        print("FINAL_TRAINED", run, flush=True)
    predictions["ensemble"] = np.mean(list(predictions.values()), axis=0)
    np.save(report / "ensemble_validation.npy", predictions["ensemble"], allow_pickle=False)
    trials = []
    for run, raw in predictions.items():
        for temperature in protocol["temperatures"]:
            for support in protocol["support_thresholds"]:
                metrics, classes = evaluate(raw, labels, visible, temperature, support)
                conditions = passes_gate(metrics, baseline)
                trials.append(
                    {
                        "run": run,
                        "temperature": temperature,
                        "minimum_supported_score": support,
                        "metrics": metrics,
                        "classes": classes,
                        "gates": conditions,
                        "passed": all(conditions.values()),
                    }
                )
    write_json(report / "trials.json", trials)
    passing = [trial for trial in trials if trial["passed"]]
    if not passing:
        write_json(
            report / "selection.json",
            {
                "ready": False,
                "kept_runtime": "camera_v3",
                "reason": "No candidate passed every validation-only improvement gate.",
            },
        )
        print("FINAL_KEPT_CAMERA_V3", flush=True)
        return
    chosen = max(
        passing,
        key=lambda trial: (
            trial["metrics"]["min_class_correct_accept"],
            trial["metrics"]["macro_f1"],
            -trial["metrics"]["outside_acceptance"],
        ),
    )
    write_json(
        report / "selection.json",
        {"ready": True, "selected": chosen, "test_used_for_selection": False},
    )
    member_names = list(predictions)[:-1] if chosen["run"] == "ensemble" else [chosen["run"]]
    members = [
        {"model": f"{name}.keras", "model_sha256": file_hash(models / f"{name}.keras")}
        for name in member_names
    ]
    bundle = json.loads((root / "models/camera_v3/bundle.json").read_text(encoding="utf-8"))
    bundle.update(members[0])
    if len(members) > 1:
        bundle["members"] = members
    bundle.update(
        {
            "temperature": chosen["temperature"],
            "minimum_supported_score": chosen["minimum_supported_score"],
            "runtime_profile": f"camera-final-{config['family'].lower()}-attention-{config['attention']}-members-{len(members)}",
            "attention": config["attention"],
            "nested_cv_final_model": True,
            "validation_selection_sha256": file_hash(report / "selection.json"),
            "source_training_protocol_sha256": file_hash(path),
        }
    )
    destination = root / "models/camera_final"
    destination.mkdir(exist_ok=True)
    for member in members:
        shutil.copy2(models / member["model"], destination / member["model"])
    write_json(destination / "bundle.json", bundle)
    print("FINAL_BUNDLE_READY", chosen["run"], chosen["metrics"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-for-cv", action="store_true")
    main(parser.parse_args().wait_for_cv)
