import hashlib
import json

import numpy as np

from ..domain.feature_spec import DIM, STEPS, VERSION
from .dataset import load_data
from .lstm import build_model


def train(args):
    import tensorflow as tf
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score

    x, y, splits, labels = load_data(args.features)
    if args.output.exists():
        raise ValueError("Model klasörü zaten var; yeni bir --output seç.")
    tf.keras.utils.set_random_seed(42)
    indices = np.array([labels.index(label) for label in y])
    tr, va = splits == "train", splits == "val"
    baseline = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    baseline.fit(x[tr].reshape(tr.sum(), -1), indices[tr])
    baseline_prediction = baseline.predict(x[va].reshape(va.sum(), -1))
    model = build_model(len(labels))
    model.fit(
        x[tr],
        indices[tr],
        validation_data=(x[va], indices[va]),
        epochs=args.epochs,
        batch_size=16,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=8, restore_best_weights=True
            )
        ],
        verbose=2,
    )
    prediction = np.argmax(model(x[va], training=False), axis=1)
    metrics = {
        "validation_accuracy": float(accuracy_score(indices[va], prediction)),
        "validation_macro_f1": float(
            f1_score(indices[va], prediction, average="macro", zero_division=0)
        ),
        "baseline_validation_accuracy": float(accuracy_score(indices[va], baseline_prediction)),
        "baseline_validation_macro_f1": float(
            f1_score(indices[va], baseline_prediction, average="macro", zero_division=0)
        ),
    }
    args.output.mkdir(parents=True)
    model.save(args.output / "model.keras")
    info = {
        "features": VERSION,
        "dim": DIM,
        "steps": STEPS,
        "backend": "lstm",
        "labels": labels,
        "threshold": 0.8,
        "threshold_note": "Heuristic; not calibrated; not an unknown-sign guarantee.",
        "metrics": metrics,
        "source_feature_sha256": hashlib.sha256(args.features.read_bytes()).hexdigest(),
    }
    (args.output / "metadata.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))
