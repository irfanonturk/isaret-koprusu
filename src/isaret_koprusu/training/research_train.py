"""Six from-scratch runs. Freeze selection and policies before any test inference."""

import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np

from ..application.policies import DecisionPolicy, classification_metrics, decide, select_policy
from ..application.pose import CONTRACT
from .research_data import file_hash, write_json

SEEDS = (42, 2026, 2209)


def initialize_tensorflow():
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.experimental.enable_op_determinism()
    return tf


def build_model(tf, kind, seed):
    tf.keras.utils.set_random_seed(seed)
    layer = tf.keras.layers.GRU if kind == "GRU" else tf.keras.layers.LSTM
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(32, 225)),
            tf.keras.layers.Dense(64, activation="relu"),
            layer(64),
            tf.keras.layers.Dropout(0.20),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(50, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def batched_scores(model, features):
    return np.concatenate(
        [
            np.asarray(model(features[i : i + 128], training=False))
            for i in range(0, len(features), 128)
        ]
    )


def latency(tf, model, sample):
    @tf.function(input_signature=[tf.TensorSpec((1, 32, 225), tf.float32)])
    def infer(x):
        return model(x, training=False)

    for _ in range(10):
        infer(sample).numpy()
    durations = []
    for _ in range(100):
        start = time.perf_counter_ns()
        infer(sample).numpy()
        durations.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "median_ms": float(np.median(durations)),
        "p95_ms": float(np.percentile(durations, 95)),
        "warmups": 10,
        "calls": 100,
        "model_only": True,
    }


def dataset(tf, x, y, batch, seed, training=False):
    data = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        data = data.shuffle(len(y), seed=seed, reshuffle_each_iteration=True)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    options.threading.max_intra_op_parallelism = 2
    options.experimental_deterministic = True
    return data.batch(batch).with_options(options).prefetch(1)


def train(root: Path):
    tf = initialize_tensorflow()
    cache = root / "data/research"
    out = root / "models/research"
    report = root / "reports/research"
    out.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    integrity = json.loads((cache / "cache_integrity.json").read_text(encoding="utf-8"))
    for name, key in (
        ("features.npz", "features_sha256"),
        ("manifest.json", "manifest_sha256"),
        ("scope.json", "scope_sha256"),
    ):
        if file_hash(cache / name) != integrity[key]:
            raise ValueError(f"Kilitli veri değişmiş: {name}")
    protocol = {
        "contract": CONTRACT,
        "data_integrity": integrity,
        "seeds": list(SEEDS),
        "families": ["GRU", "LSTM"],
        "batch_size": 32,
        "max_epochs": 80,
        "early_stopping_patience": 12,
        "checkpoint_monitor": "val_loss",
        "learning_rate": 0.001,
        "selection_split": "validation",
        "family_selection": "mean validation macro-F1, ties validation model-only latency",
        "member_selection": "highest validation macro-F1 within selected family",
        "test_used_for_selection": False,
        "tensorflow": tf.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "architecture": {
            "time_dense": 64,
            "recurrent": 64,
            "dropout": 0.20,
            "dense": 32,
            "classes": 50,
        },
        "code_sha256": {
            name: file_hash(root / name)
            for name in (
                "src/isaret_koprusu/application/pose.py",
                "src/isaret_koprusu/application/policies.py",
                "src/isaret_koprusu/training/research_train.py",
            )
        },
    }
    if (report / "selection_before_test.json").exists():
        old = json.loads((report / "selection_before_test.json").read_text(encoding="utf-8"))
        if old["protocol"] != protocol:
            raise ValueError(
                "Önceki kilitli deney farklı; test sonuçları üzerinden yeniden ayar yapılamaz."
            )
        print("SELECTION_ALREADY_FROZEN", flush=True)
        return
    write_json(report / "protocol.json", protocol)
    # npz is lazy: this phase never accesses X_test/y_test or computes test predictions.
    with np.load(cache / "features.npz", allow_pickle=False) as data:
        train_mask = data["valid_train"] & (data["y_train"] >= 0)
        x_train, y_train = data["X_train"][train_mask], data["y_train"][train_mask]
        val_mask = ~data["technical_validation"]
        xv, yv = data["X_validation"][val_mask], data["y_validation"][val_mask]
        vv, hv = data["valid_validation"][val_mask], data["detected_validation"][val_mask]
    assert set(y_train) == set(range(50))
    fit_val = (yv >= 0) & vv
    known_val = yv >= 0
    runs = []
    for kind in ("GRU", "LSTM"):
        for seed in SEEDS:
            run_id = f"{kind.lower()}_{seed}"
            result_path = report / f"{run_id}.json"
            model_path = out / f"{run_id}.keras"
            if result_path.exists():
                result = json.loads(result_path.read_text(encoding="utf-8"))
                if (
                    result["data_integrity"] != integrity
                    or file_hash(model_path) != result["model_sha256"]
                ):
                    raise ValueError("Devam edilecek model/veri özeti uyuşmuyor.")
                runs.append(result)
                continue
            tf.keras.backend.clear_session()
            model = build_model(tf, kind, seed)

            class Progress(tf.keras.callbacks.Callback):
                def on_epoch_end(self, epoch, logs=None):
                    value = {
                        "run": run_id,
                        "epoch": epoch + 1,
                        **{k: round(float(v), 5) for k, v in (logs or {}).items()},
                    }
                    print(json.dumps(value), flush=True)
                    write_json(report / "progress.json", value)

            start = time.monotonic()
            history = model.fit(
                dataset(tf, x_train, y_train, 32, seed, True),
                validation_data=dataset(tf, xv[fit_val], yv[fit_val], 32, seed),
                epochs=80,
                verbose=0,
                callbacks=[
                    Progress(),
                    tf.keras.callbacks.EarlyStopping(
                        monitor="val_loss", patience=12, restore_best_weights=True
                    ),
                    tf.keras.callbacks.ModelCheckpoint(
                        model_path, monitor="val_loss", save_best_only=True
                    ),
                    tf.keras.callbacks.CSVLogger(report / f"{run_id}_history.csv"),
                ],
            )
            duration = time.monotonic() - start
            restored = tf.keras.models.load_model(model_path, compile=False, safe_mode=True)
            scores = batched_scores(restored, xv)
            differences = float(np.abs(batched_scores(model, xv[:16]) - scores[:16]).max())
            if differences > 1e-6:
                raise ValueError("Kaydedilen ve yeniden yüklenen model farklı sonuç üretti.")
            predicted = decide(scores[known_val], hv[known_val], vv[known_val], DecisionPolicy("A"))
            metrics = classification_metrics(yv[known_val], predicted)
            result = {
                "id": run_id,
                "kind": kind,
                "seed": seed,
                "data_integrity": integrity,
                "epochs": len(history.history["loss"]),
                "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
                "seconds": duration,
                "parameters": model.count_params(),
                "model_sha256": file_hash(model_path),
                "save_reload_max_difference": differences,
                "validation": metrics,
                "validation_latency": latency(tf, restored, xv[fit_val][:1]),
            }
            write_json(result_path, result)
            np.save(report / f"{run_id}_validation_scores.npy", scores, allow_pickle=False)
            runs.append(result)
            print(f"TRAINED {run_id}: validation macro-F1={metrics['macro_f1']:.4f}", flush=True)
    means = {
        kind: {
            "macro_f1": float(
                np.mean([v["validation"]["macro_f1"] for v in runs if v["kind"] == kind])
            ),
            "latency_ms": float(
                np.mean([v["validation_latency"]["median_ms"] for v in runs if v["kind"] == kind])
            ),
        }
        for kind in ("GRU", "LSTM")
    }
    family = max(means, key=lambda k: (means[k]["macro_f1"], -means[k]["latency_ms"]))
    selected = max(
        (v for v in runs if v["kind"] == family), key=lambda v: v["validation"]["macro_f1"]
    )
    policies = {}
    for run in runs:
        scores = np.load(report / f"{run['id']}_validation_scores.npy", allow_pickle=False)
        policies[run["id"]] = {
            "A": {"policy": DecisionPolicy("A").to_dict(), "feasible": True},
            "B": select_policy(scores, yv, hv, vv, "B"),
            "C": select_policy(scores, yv, hv, vv, "C"),
        }
    frozen = {
        "protocol": protocol,
        "runs": runs,
        "family_means": means,
        "selected": selected["id"],
        "policies": policies,
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "test_inference_performed": False,
    }
    write_json(report / "selection_before_test.json", frozen)
    scope = json.loads((cache / "scope.json").read_text(encoding="utf-8"))
    bundle = {
        "version": "1.0.0",
        "contract": CONTRACT,
        "input_shape": [32, 225],
        "classes": scope["classes"],
        "model": selected["id"] + ".keras",
        "model_sha256": selected["model_sha256"],
        "selection_sha256": file_hash(report / "selection_before_test.json"),
        "policy": policies[selected["id"]]["C"]["policy"],
        "policy_validation_constraint_met": policies[selected["id"]]["C"]["feasible"],
        "source": scope["source_revision"],
        "scope_sha256": integrity["scope_sha256"],
        "runtime_network": False,
    }
    write_json(out / "bundle.json", bundle)
    print("SIX_MODELS_AND_POLICIES_FROZEN", flush=True)


if __name__ == "__main__":
    train(Path(__file__).resolve().parents[3])
