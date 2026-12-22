"""All 50 words, balanced training, outside examples and label-preserving augmentation."""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import json
import time
from itertools import product
from pathlib import Path

import numpy as np

from ..application.robust_features import TRANSFORM, geometry_projection, robust_features
from .research_data import file_hash, write_json
from .research_train import initialize_tensorflow
from .robust_camera_data import prepare


def build_model(tf, kind, seed, attention=False):
    tf.keras.utils.set_random_seed(seed)
    source = tf.keras.Input((32, 225))
    geometry = tf.keras.layers.Dense(
        450,
        use_bias=False,
        trainable=False,
        kernel_initializer=tf.keras.initializers.Constant(geometry_projection()),
        name="global_and_bone_geometry",
    )(source)
    value = tf.keras.layers.Dense(
        96, activation="relu", kernel_regularizer=tf.keras.regularizers.L2(1e-4)
    )(geometry)
    value = tf.keras.layers.LayerNormalization()(value)
    value = tf.keras.layers.SpatialDropout1D(0.15)(value)
    recurrent = tf.keras.layers.GRU if kind == "GRU" else tf.keras.layers.LSTM
    value = tf.keras.layers.Bidirectional(
        recurrent(64, return_sequences=True, kernel_regularizer=tf.keras.regularizers.L2(1e-4))
    )(value)
    if attention:
        attended = tf.keras.layers.MultiHeadAttention(
            num_heads=2, key_dim=32, dropout=0.1, name="temporal_self_attention"
        )(value, value)
        value = tf.keras.layers.LayerNormalization()(tf.keras.layers.Add()([value, attended]))
    value = tf.keras.layers.Concatenate()(
        [
            tf.keras.layers.GlobalAveragePooling1D()(value),
            tf.keras.layers.GlobalMaxPooling1D()(value),
        ]
    )
    value = tf.keras.layers.Dense(
        96, activation="relu", kernel_regularizer=tf.keras.regularizers.L2(1e-4)
    )(value)
    value = tf.keras.layers.Dropout(0.3)(value)
    output = tf.keras.layers.Dense(51, activation="softmax")(value)
    model = tf.keras.Model(source, output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def augment(tf, features):
    points = tf.reshape(features, (32, 75, 3))
    # Preserve both endpoints and the whole motion; never assign a sign to a frozen midpoint.
    exponent = tf.random.uniform((), 0.75, 1.3)
    positions = tf.cast(tf.round(tf.pow(tf.linspace(0.0, 1.0, 32), exponent) * 31), tf.int32)
    points = tf.gather(points, positions)
    xy, confidence = points[:, :, :2], points[:, :, 2:3]
    angle = tf.random.uniform((), -0.08, 0.08)
    rotation = tf.stack([[tf.cos(angle), -tf.sin(angle)], [tf.sin(angle), tf.cos(angle)]])
    xy = tf.linalg.matmul(xy, rotation) * tf.random.uniform((1, 1, 2), 0.94, 1.06)
    xy = xy * tf.random.uniform((), 0.9, 1.1) + tf.random.uniform((1, 1, 2), -0.025, 0.025)
    body = xy[:, :33]
    hands = []
    for start in (33, 54):
        hand = xy[:, start : start + 21]
        wrist = hand[:, :1]
        hand = wrist + (hand - wrist) * tf.random.uniform((), 0.88, 1.12)
        hands.append(hand)
    xy = tf.concat([body, *hands], axis=1)
    xy += tf.random.normal((32, 75, 2), stddev=0.0025)
    xy = tf.where(confidence > 0.1, xy, 0.0)
    value = tf.concat([xy, confidence], axis=-1)
    # Occasional two-frame tracker gap. No mirror, reversal or invented finger shape.
    first = tf.random.uniform((), 0, 30, dtype=tf.int32)
    gap = (tf.range(32) >= first) & (tf.range(32) < first + 2)
    gap = gap & (tf.random.uniform(()) < 0.15)
    mask = gap[:, None, None] & (tf.range(75)[None, :, None] >= 33)
    return tf.reshape(tf.where(mask, 0.0, value), (32, 225))


def make_dataset(tf, features, labels, weights, seed, training=False):
    data = tf.data.Dataset.from_tensor_slices((features, labels, weights))
    if training:
        data = data.shuffle(len(labels), seed=seed, reshuffle_each_iteration=True)
        data = data.map(lambda x, y, w: (augment(tf, x), y, w), num_parallel_calls=1)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    options.threading.max_intra_op_parallelism = 2
    options.experimental_deterministic = True
    return data.batch(128).with_options(options).prefetch(1)


def main():
    root = Path(__file__).resolve().parents[3]
    train_path = prepare(root)
    output = root / "models/camera_robust"
    report = root / "reports/camera_robust"
    output.mkdir(exist_ok=True)
    report.mkdir(exist_ok=True)
    with np.load(train_path, allow_pickle=False) as data:
        train_x, train_y = robust_features(data["X"]), data["y"]
    with np.load(root / "data/research/features.npz", allow_pickle=False) as cache:
        mask = ~cache["technical_validation"]
        val_x = robust_features(cache["X_validation"][mask])
        val_y = np.maximum(cache["y_validation"][mask], -1)
        val_y = np.where(val_y < 0, 50, val_y)
    counts = np.bincount(train_y, minlength=51)
    class_weights = np.concatenate(
        [counts[:50].sum() / (50 * counts[:50]), [counts[:50].sum() / (2 * counts[50])]]
    )
    train_weights = class_weights[train_y].astype(np.float32)
    val_weights = np.where(val_y == 50, 0.25, 1.0).astype(np.float32)
    protocol = {
        "transform": TRANSFORM,
        "words": 50,
        "outputs": 51,
        "outside_output": "outside selected vocabulary, trained from official outside TRAIN records",
        "families": ["GRU", "LSTM"],
        "seeds": [42, 2026, 2209],
        "data_sha256": file_hash(train_path),
        "known_training_records": int((train_y < 50).sum()),
        "outside_training_records": int((train_y == 50).sum()),
        "class_counts": counts.tolist(),
        "class_weights": class_weights.tolist(),
        "validation_excludes_technical_fixtures": True,
        "test_used_for_selection": False,
        "augmentation": "on-the-fly, complete monotonic time warp, small camera geometry/size/noise, brief tracker gap; no static midpoint, mirror, reversal or finger reshaping",
        "loss": "sparse categorical crossentropy, training-count weights",
        "optimizer": "Adam lr0.001 clipnorm1",
        "l2": 0.0001,
        "spatial_dropout": 0.15,
        "dropout": 0.3,
        "batch": 128,
        "early_stopping": "validation loss, patience12, restore best weights",
        "max_epochs": 80,
        "projection": "fixed non-trainable global coordinates plus anatomical hand-bone vectors",
        "pooling": "bidirectional recurrent sequences, temporal average and maximum",
        "temperature_grid": [1.0, 1.25, 1.5, 2.0],
        "supported_threshold_grid": [0.5, 0.65, 0.8, 0.9],
        "deployment_gate": {
            "known_coverage_min": 0.80,
            "known_accepted_accuracy_min": 0.90,
            "outside_acceptance_max": 0.34596,
            "macro_f1_min": 0.5848,
            "min_class_top1_min": 0.65,
            "min_class_correct_accept_min": 0.4,
        },
        "selection": "passing candidates: maximum worst-class correct-accept rate; ties macroF1 then lower outside acceptance",
        "code_sha256": {
            name: file_hash(root / name)
            for name in (
                "src/isaret_koprusu/application/robust_features.py",
                "src/isaret_koprusu/training/robust_camera_train.py",
            )
        },
        "historical_source_test_seen_for_previous_versions": True,
        "physical_camera_used": False,
        "general_live_accuracy_claim": False,
    }
    protocol_path = report / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Kilitli robust deneme protokolü farklı.")
    write_json(protocol_path, protocol)
    tf = initialize_tensorflow()
    for family, seed in product(protocol["families"], protocol["seeds"]):
        run = f"{family.lower()}_{seed}"
        result_path = report / f"{run}.json"
        model_path = output / f"{run}.keras"
        if result_path.exists():
            previous = json.loads(result_path.read_text(encoding="utf-8"))
            if file_hash(model_path) != previous["model_sha256"]:
                raise ValueError("Devam edilecek model özeti uyuşmuyor.")
            continue
        tf.keras.backend.clear_session()
        model = build_model(tf, family, seed)

        class Progress(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                if epoch % 5 == 0:
                    print(run, epoch + 1, logs, flush=True)
                write_json(
                    report / "progress.json", {"run": run, "epoch": epoch + 1, **(logs or {})}
                )

        began = time.perf_counter()
        history = model.fit(
            make_dataset(tf, train_x, train_y, train_weights, seed, True),
            validation_data=make_dataset(tf, val_x, val_y, val_weights, seed),
            epochs=80,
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
        def predict(x):
            return model(x, training=False)

        scores = np.concatenate(
            [np.asarray(predict(val_x[i : i + 128])) for i in range(0, len(val_x), 128)]
        )
        np.save(report / f"{run}_validation_scores.npy", scores, allow_pickle=False)
        write_json(
            result_path,
            {
                "run": run,
                "family": family,
                "seed": seed,
                "epochs": len(history.history["loss"]),
                "training_seconds": time.perf_counter() - began,
                "model_sha256": file_hash(model_path),
                "protocol_sha256": file_hash(protocol_path),
                "parameters": model.count_params(),
                "test_used": False,
            },
        )
        write_json(report / f"{run}_history.json", history.history)
        print("TRAINED", run, flush=True)
    print("ROBUST_MODELS_READY", flush=True)


if __name__ == "__main__":
    main()
