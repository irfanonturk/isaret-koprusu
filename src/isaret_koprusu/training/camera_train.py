"""Separate development experiment; never reads test arrays or changes frozen runs."""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import hashlib
import json
import time
from itertools import product
from pathlib import Path

import numpy as np

from ..application.camera_features import TRANSFORM, camera_features
from ..application.policies import DecisionPolicy, classification_metrics, decide
from .research_data import file_hash
from .research_train import build_model, dataset, initialize_tensorflow


def main():
    root = Path(__file__).resolve().parents[3]
    out = root / "models/camera_candidate"
    report = root / "reports/camera_candidate"
    out.mkdir(exist_ok=True)
    report.mkdir(exist_ok=True)
    integrity = json.loads(
        (root / "data/research/cache_integrity.json").read_text(encoding="utf-8")
    )
    for filename, field in (
        ("features.npz", "features_sha256"),
        ("manifest.json", "manifest_sha256"),
        ("scope.json", "scope_sha256"),
    ):
        if file_hash(root / "data/research" / filename) != integrity[field]:
            raise ValueError("Donmuş eğitim verisi değişmiş; ayrı veri sürümü gerekir.")
    tf = initialize_tensorflow()
    with np.load(root / "data/research/features.npz", allow_pickle=False) as z:
        mask = z["valid_train"] & (z["y_train"] >= 0)
        x = z["X_train"][mask]
        y = z["y_train"][mask]
        v = ~z["technical_validation"]
        xv = z["X_validation"][v]
        yv = z["y_validation"][v]
        vv = z["valid_validation"][v]
        hv = z["detected_validation"][v]
    known = (yv >= 0) & vv
    rng = np.random.default_rng(20261204)

    def augment(raw):
        batch = raw.reshape(-1, 32, 75, 3).copy()
        for a in batch:
            mode = rng.choice(["crop", "hold", "full"], p=[0.5, 0.15, 0.35])
            if mode == "crop":
                length = int(rng.integers(16, 33))
                start = int(rng.integers(0, 33 - length))
                a[:] = a[np.rint(np.linspace(start, start + length - 1, 32)).astype(int)]
            elif mode == "hold":
                # A short central segment, not a semantic label-dependent override.
                start = int(rng.integers(10, 19))
                length = int(rng.integers(1, 6))
                a[:] = a[np.rint(np.linspace(start, start + length - 1, 32)).astype(int)]
            angle = rng.uniform(-0.10, 0.10)
            rotation = np.array(
                [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], np.float32
            )
            a[:, :, :2] = a[:, :, :2] @ rotation * rng.uniform(0.9, 1.1) + rng.normal(
                0, 0.025, (1, 1, 2)
            )
            a[:, :, :2] += rng.normal(0, 0.003, a[:, :, :2].shape)
            a[a[:, :, 2] <= 0.1, :2] = 0
            # Simulate a brief tracker interruption without dropping whole signs.
            if rng.random() < 0.2:
                first = int(rng.integers(0, 30))
                a[first : first + 2, 33:] = 0
        return batch.reshape(raw.shape)

    xa = np.concatenate([camera_features(x), camera_features(augment(x))])
    ya = np.tile(y, 2)
    val = camera_features(xv)
    challenges = {
        "source": xv.copy(),
        "held_middle": np.repeat(xv.reshape(-1, 32, 75, 3)[:, 16:17], 32, axis=1).reshape(
            -1, 32, 225
        ),
        "short_middle": xv[:, np.rint(np.linspace(8, 23, 32)).astype(int)].copy(),
    }
    lower = xv.reshape(-1, 32, 75, 3).copy()
    lower[:, :, 17:33] = 0
    challenges["upperbody_only"] = lower.reshape(-1, 32, 225)
    bundle = json.loads((root / "models/research/bundle.json").read_text(encoding="utf-8"))
    classes = bundle["classes"]

    def scores(model, features):
        return np.concatenate(
            [
                np.asarray(model(features[i : i + 128], training=False))
                for i in range(0, len(features), 128)
            ]
        )

    for kind, seed in product(("LSTM", "GRU"), (42, 2026, 2209)):
        run_id = f"{kind.lower()}_{seed}"
        if (report / f"{run_id}.json").exists():
            previous = json.loads((report / f"{run_id}.json").read_text(encoding="utf-8"))
            if file_hash(out / f"{run_id}.keras") != previous["model_sha256"]:
                raise ValueError("Devam edilecek kamera modeli özeti uyuşmuyor.")
            continue
        tf.keras.backend.clear_session()
        model = build_model(tf, kind, seed)

        class Progress(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                if epoch % 5 == 0:
                    print(run_id, epoch + 1, logs, flush=True)

        began = time.perf_counter()
        hist = model.fit(
            dataset(tf, xa, ya, 128, seed, True),
            validation_data=dataset(tf, val[known], yv[known], 128, seed),
            epochs=80,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=12, restore_best_weights=True
                ),
                Progress(),
            ],
            verbose=0,
        )
        model_path = out / f"{run_id}.keras"
        model.save(model_path)
        results = {}
        policy = DecisionPolicy(**bundle["policy"])
        for name, raw in challenges.items():
            s = scores(model, camera_features(raw))
            pred = decide(s, hv, vv, policy)
            m = classification_metrics(yv, pred)
            r = {
                k: m[k]
                for k in (
                    "coverage",
                    "accepted_accuracy",
                    "outside_acceptance",
                    "macro_f1",
                    "accuracy",
                )
            }
            r["closed_accuracy"] = float((s.argmax(1)[known] == yv[known]).mean())
            for key in ("ev", "cay", "yatak"):
                idx = next(c["index"] for c in classes if c["id"] == key)
                mask = (yv == idx) & vv
                r[key] = {
                    "n": int(mask.sum()),
                    "closed_correct": int((s.argmax(1)[mask] == idx).sum()),
                    "accepted_correct": int((pred[mask] == idx).sum()),
                }
            results[name] = r
            print(run_id, name, json.dumps(r), flush=True)
        result = {
            "run_id": run_id,
            "kind": kind,
            "seed": seed,
            "transform": TRANSFORM,
            "validation_only": True,
            "test_used": False,
            "physical_camera_used": False,
            "frozen_research_modified": False,
            "epochs": len(hist.history["loss"]),
            "training_seconds": time.perf_counter() - began,
            "training_records": len(x),
            "augmented_records": len(xa),
            "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "results": results,
        }
        (report / f"{run_id}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (report / f"{run_id}_history.json").write_text(json.dumps(hist.history), encoding="utf-8")
    print("CANDIDATE_TRAINING_DONE", flush=True)


if __name__ == "__main__":
    main()
