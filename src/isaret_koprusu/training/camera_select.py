"""Validation-only gate, fixed before candidate metrics; no deployment mutation."""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

from ..application.camera_features import camera_features
from ..application.policies import DecisionPolicy, classification_metrics, decide
from .research_data import file_hash
from .research_train import initialize_tensorflow


def main():
    root = Path(__file__).resolve().parents[3]
    report = root / "reports/camera_candidate"
    protocol = json.loads((report / "protocol.json").read_text())
    baseline = json.loads((root / "models/research/bundle.json").read_text(encoding="utf-8"))
    policy = DecisionPolicy(**baseline["policy"])
    tf = initialize_tensorflow()
    with np.load(root / "data/research/features.npz", allow_pickle=False) as data:
        mask = ~data["technical_validation"]
        x = data["X_validation"][mask]
        y = data["y_validation"][mask]
        h = data["detected_validation"][mask]
        valid = data["valid_validation"][mask]
    known = (y >= 0) & valid
    held = np.repeat(x.reshape(-1, 32, 75, 3)[:, 16:17], 32, axis=1).reshape(-1, 32, 225)
    variants = {
        "source": x,
        "held_middle": held,
        "short_middle": x[:, np.rint(np.linspace(8, 23, 32)).astype(int)],
    }

    def infer(model, features):
        @tf.function(input_signature=[tf.TensorSpec((None, 32, 225), tf.float32)])
        def forward(batch):
            return model(batch, training=False)

        return np.concatenate(
            [np.asarray(forward(features[i : i + 128])) for i in range(0, len(features), 128)]
        )

    results = []
    for kind, seed in product(("lstm", "gru"), (42, 2026, 2209)):
        run = f"{kind}_{seed}"
        metadata = json.loads((report / f"{run}.json").read_text(encoding="utf-8"))
        if file_hash(root / f"models/camera_candidate/{run}.keras") != metadata["model_sha256"]:
            raise ValueError("Seçilecek kamera modelinin özeti uyuşmuyor.")
        model = tf.keras.models.load_model(
            root / f"models/camera_candidate/{run}.keras", compile=False, safe_mode=True
        )
        scores = {key: infer(model, camera_features(raw)) for key, raw in variants.items()}
        np.savez_compressed(report / f"{run}_validation_scores.npz", **scores)
        for temperature in protocol["optional_temperature_grid"]:
            values = {}
            for name, s in scores.items():
                logits = np.log(np.maximum(s.astype(np.float64), 1e-30)) / temperature
                p = np.exp(logits - logits.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
                pred = decide(p, h, valid, policy)
                m = classification_metrics(y, pred)
                r = {
                    k: m[k]
                    for k in (
                        "coverage",
                        "accepted_accuracy",
                        "outside_acceptance",
                        "accuracy",
                        "macro_f1",
                    )
                }
                r["closed_accuracy"] = float((p.argmax(1)[known] == y[known]).mean())
                for key in ("ev", "cay", "yatak"):
                    idx = next(c["index"] for c in baseline["classes"] if c["id"] == key)
                    subset = (y == idx) & valid
                    r[key] = {
                        "n": int(subset.sum()),
                        "closed_correct": int((p.argmax(1)[subset] == idx).sum()),
                        "accepted_correct": int((pred[subset] == idx).sum()),
                    }
                values[name] = r
            source, hold = values["source"], values["held_middle"]
            gate = protocol["promotion_gate"]
            conditions = {
                "source_closed_accuracy": source["closed_accuracy"]
                >= gate["source_closed_accuracy_minimum"],
                "source_coverage": source["coverage"] >= gate["source_known_coverage_minimum"],
                "source_accepted_accuracy": (source["accepted_accuracy"] or 0)
                >= gate["source_accepted_accuracy_minimum"],
                "source_outside_acceptance": source["outside_acceptance"]
                <= gate["source_outside_acceptance_maximum"],
                "held_ev": hold["ev"]["closed_correct"] >= gate["held_ev_closed_correct_minimum"],
                "held_cay": hold["cay"]["closed_correct"]
                >= gate["held_cay_closed_correct_minimum"],
                "held_all": hold["closed_accuracy"] >= gate["held_all_closed_accuracy_minimum"],
            }
            results.append(
                {
                    "run": run,
                    "temperature": temperature,
                    "passes_gate": all(conditions.values()),
                    "conditions": conditions,
                    "validation": values,
                }
            )
        print(run, json.dumps(results[-7:]), flush=True)
    passing = [r for r in results if r["passes_gate"]]
    selected = (
        min(
            passing,
            key=lambda r: (
                r["validation"]["source"]["outside_acceptance"],
                -r["validation"]["source"]["closed_accuracy"],
            ),
        )
        if passing
        else None
    )
    value = {
        "test_used": False,
        "live_accuracy_measured": False,
        "protocol_sha256": hashlib.sha256((report / "protocol.json").read_bytes()).hexdigest(),
        "selected": selected,
        "candidates": results,
    }
    (report / "selection.json").write_text(json.dumps(value, indent=2), encoding="utf-8")
    print("SELECTED", json.dumps(selected), flush=True)


if __name__ == "__main__":
    main()
