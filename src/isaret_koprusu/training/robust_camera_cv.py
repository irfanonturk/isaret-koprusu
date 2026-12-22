"""Five outer signer folds, inner-only hyperparameter tuning, held-out predictions."""

import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np

from ..application.policies import DecisionPolicy, classification_metrics, decide
from ..application.robust_features import robust_features
from .grouped_validation import person_folds
from .research_data import file_hash, write_json
from .research_train import initialize_tensorflow
from .robust_camera_train import build_model, make_dataset


def weights(labels):
    counts = np.bincount(labels, minlength=51)
    if (counts == 0).any():
        raise ValueError("Kat eğitiminde eksik sınıf var.")
    values = np.concatenate(
        [counts[:50].sum() / (50 * counts[:50]), [counts[:50].sum() / (2 * counts[50])]]
    )
    return values[labels].astype(np.float32)


def conditional_metrics(raw, truth, visible):
    supported = 1 - raw[:, 50]
    scores = raw[:, :50] / np.maximum(raw[:, :50].sum(1, keepdims=True), 1e-20)
    result = decide(scores, visible, np.ones(len(truth), bool), DecisionPolicy("C", 0.7, 0.05, 24))
    result[supported < 0.65] = -1
    known = truth < 50
    metric = classification_metrics(np.where(known, truth, -1), result)
    return {
        k: metric[k]
        for k in ("macro_f1", "coverage", "accepted_accuracy", "outside_acceptance", "accuracy")
    }


def main(include_attention=False):
    root = Path(__file__).resolve().parents[3]
    name = "camera_robust_cv_attention" if include_attention else "camera_robust_cv"
    report = root / "reports" / name
    checkpoints = root / "models" / name
    report.mkdir(exist_ok=True)
    checkpoints.mkdir(exist_ok=True)
    path = root / "data/camera_robust/train.npz"
    with np.load(path, allow_pickle=False) as data:
        features, labels, people = robust_features(data["X"]), data["y"], data["signer"]
    visible = (features.reshape(-1, 32, 75, 3)[:, :, 33:, 2] > 0).any(2).sum(1)
    folds = person_folds(people, 5)
    configs = [
        {
            "id": f"{kind.lower()}_{rate}"
            + ("_attention" if include_attention and rate == 0.0005 else ""),
            "family": kind,
            "learning_rate": rate,
            "dropout": dropout,
            "attention": include_attention and rate == 0.0005,
        }
        for kind in ("GRU", "LSTM")
        for rate, dropout in ((0.001, 0.3), (0.0005, 0.2))
    ]
    protocol = {
        "dataset_sha256": file_hash(path),
        "outer_folds": 5,
        "group_unit": "signer; every row from a person remains together",
        "inner_validation": "disjoint people drawn only from the outer training partition",
        "test_people_used_for_hyperparameter_selection": False,
        "official_validation_or_test_used": False,
        "configs": configs,
        "attention_search": include_attention,
        "comparison_scope": "joint configuration search; attention effects are not isolated from learning-rate/dropout changes",
        "initial_budget_epochs": 8,
        "promoted_trials_per_fold": 2,
        "maximum_inner_epochs": 28,
        "inner_early_stopping_patience": 5,
        "inner_selection": "macroF1 including outside false accepts and known rejects",
        "outer_refit": "selected configuration, fixed inner best epoch, full outer training people; no outer early stopping",
        "training_only_class_weights": True,
        "split_people": [
            {
                "train": np.unique(people[f.train]).tolist(),
                "validation": np.unique(people[f.validation]).tolist(),
                "test": list(f.test_people),
            }
            for f in folds
        ],
        "code_sha256": {
            name: file_hash(root / name)
            for name in (
                "src/isaret_koprusu/training/grouped_validation.py",
                "src/isaret_koprusu/training/robust_camera_cv.py",
                "src/isaret_koprusu/training/robust_camera_train.py",
            )
        },
    }
    protocol_path = report / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Çapraz doğrulama protokolü değişmiş.")
    write_json(protocol_path, protocol)
    tf = initialize_tensorflow()

    def infer(model, values):
        @tf.function(input_signature=[tf.TensorSpec((None, 32, 225), tf.float32)])
        def run(batch):
            return model(batch, training=False)

        return np.concatenate(
            [np.asarray(run(values[i : i + 128])) for i in range(0, len(values), 128)]
        )

    def configured(config, seed):
        model = build_model(tf, config["family"], seed, attention=config.get("attention", False))
        model.optimizer.learning_rate.assign(config["learning_rate"])
        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.Dropout):
                layer.rate = config["dropout"]
        return model

    all_oof = np.zeros((len(labels), 51), np.float32)
    reports = []
    for number, fold in enumerate(folds, 1):
        final_path = report / f"fold_{number}.json"
        oof_path = report / f"fold_{number}_scores.npy"
        if final_path.exists():
            reports.append(json.loads(final_path.read_text(encoding="utf-8")))
            all_oof[fold.test] = np.load(oof_path, allow_pickle=False)
            continue
        inner = []
        for config in configs:
            checkpoint = checkpoints / f"fold_{number}_{config['id']}.keras"
            trial_path = report / f"fold_{number}_{config['id']}.json"
            if trial_path.exists():
                inner.append(json.loads(trial_path.read_text(encoding="utf-8")))
                continue
            tf.keras.backend.clear_session()
            model = configured(config, 2209 + number)
            began = time.perf_counter()
            history = model.fit(
                make_dataset(
                    tf,
                    features[fold.train],
                    labels[fold.train],
                    weights(labels[fold.train]),
                    2209 + number,
                    True,
                ),
                validation_data=make_dataset(
                    tf,
                    features[fold.validation],
                    labels[fold.validation],
                    np.where(labels[fold.validation] == 50, 0.25, 1).astype(np.float32),
                    2209,
                ),
                epochs=8,
                verbose=0,
            )
            scores = infer(model, features[fold.validation])
            metric = conditional_metrics(scores, labels[fold.validation], visible[fold.validation])
            model.save(checkpoint)
            trial = {
                "config": config,
                "metrics": metric,
                "epochs": 8,
                "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
                "seconds": time.perf_counter() - began,
                "val_loss": history.history["val_loss"],
                "model_sha256": file_hash(checkpoint),
                "stage": "screening",
            }
            write_json(trial_path, trial)
            inner.append(trial)
            print("CV_SCREEN", number, config["id"], metric, flush=True)
        promotion_path = report / f"fold_{number}_promotion.json"
        if promotion_path.exists():
            promotion_ids = json.loads(promotion_path.read_text(encoding="utf-8"))
        else:
            promotion_ids = [
                t["config"]["id"]
                for t in sorted(
                    inner,
                    key=lambda t: (t["metrics"]["macro_f1"], -min(t["val_loss"])),
                    reverse=True,
                )[:2]
            ]
            write_json(promotion_path, promotion_ids)
        promoted = [t for t in inner if t["config"]["id"] in promotion_ids]
        for trial in promoted:
            config = trial["config"]
            trial_path = report / f"fold_{number}_{config['id']}.json"
            checkpoint = checkpoints / f"fold_{number}_{config['id']}.keras"
            if trial["stage"] == "promoted":
                continue
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(2209 + number)
            model = tf.keras.models.load_model(checkpoint, compile=True, safe_mode=True)
            history = model.fit(
                make_dataset(
                    tf,
                    features[fold.train],
                    labels[fold.train],
                    weights(labels[fold.train]),
                    2209 + number,
                    True,
                ),
                validation_data=make_dataset(
                    tf,
                    features[fold.validation],
                    labels[fold.validation],
                    np.where(labels[fold.validation] == 50, 0.25, 1).astype(np.float32),
                    2209,
                ),
                initial_epoch=8,
                epochs=28,
                callbacks=[
                    tf.keras.callbacks.EarlyStopping(
                        monitor="val_loss", patience=5, restore_best_weights=True
                    ),
                    tf.keras.callbacks.ReduceLROnPlateau(
                        monitor="val_loss", patience=4, factor=0.5, min_lr=0.00002
                    ),
                ],
                verbose=0,
            )
            scores = infer(model, features[fold.validation])
            trial["metrics"] = conditional_metrics(
                scores, labels[fold.validation], visible[fold.validation]
            )
            trial["best_epoch"] = 8 + int(np.argmin(history.history["val_loss"])) + 1
            trial["epochs"] = 8 + len(history.history["val_loss"])
            trial["stage"] = "promoted"
            model.save(checkpoint)
            trial["model_sha256"] = file_hash(checkpoint)
            write_json(trial_path, trial)
            print("CV_TUNED", number, config["id"], trial["metrics"], flush=True)
        selected = max(promoted, key=lambda t: t["metrics"]["macro_f1"])
        config = selected["config"]
        outer_train = np.concatenate([fold.train, fold.validation])
        tf.keras.backend.clear_session()
        model = configured(config, 3209 + number)
        model.fit(
            make_dataset(
                tf,
                features[outer_train],
                labels[outer_train],
                weights(labels[outer_train]),
                3209 + number,
                True,
            ),
            epochs=selected["best_epoch"],
            verbose=0,
        )
        scores = infer(model, features[fold.test])
        all_oof[fold.test] = scores
        np.save(oof_path, scores, allow_pickle=False)
        fold_report = {
            "fold": number,
            "test_people": list(fold.test_people),
            "selected_from_inner_only": config,
            "inner_best_epoch": selected["best_epoch"],
            "inner_metrics": selected["metrics"],
            "outer_metrics": conditional_metrics(scores, labels[fold.test], visible[fold.test]),
            "outer_samples": len(fold.test),
            "selection_used_outer_test": False,
        }
        write_json(final_path, fold_report)
        reports.append(fold_report)
        print("CV_OUTER_DONE", number, fold_report["outer_metrics"], flush=True)
    np.save(report / "out_of_fold_scores.npy", all_oof, allow_pickle=False)
    write_json(
        report / "summary.json",
        {
            "folds": reports,
            "out_of_fold_metrics": conditional_metrics(all_oof, labels, visible),
            "official_test_used": False,
            "physical_camera_accuracy_measured": False,
        },
    )
    print("GROUPED_CV_DONE", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--include-attention", action="store_true")
    main(parser.parse_args().include_attention)
