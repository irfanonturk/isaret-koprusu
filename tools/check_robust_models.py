"""Offline architecture smoke check, including attention save/load; no camera/network."""

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from isaret_koprusu.application.robust_features import robust_features
from isaret_koprusu.infrastructure.recognition.robust_model import (
    RobustCameraModel,
    assessment_from_probabilities,
)
from isaret_koprusu.training.research_train import initialize_tensorflow
from isaret_koprusu.training.robust_camera_train import build_model


def main():
    tf = initialize_tensorflow()
    rng = np.random.default_rng(2209)
    features = rng.normal(0, 0.1, (4, 32, 225)).astype(np.float32)
    labels = np.array([0, 1, 49, 50])
    with tempfile.TemporaryDirectory() as directory:
        for family in ("GRU", "LSTM"):
            for attention in (False, True):
                tf.keras.backend.clear_session()
                model = build_model(tf, family, 42, attention=attention)
                loss = model.train_on_batch(features, labels)
                assert np.isfinite(loss).all(), (family, attention, loss)
                before = np.asarray(model(features, training=False))
                assert before.shape == (4, 51)
                assert np.isfinite(before).all()
                np.testing.assert_allclose(before.sum(1), 1, atol=1e-6)
                path = Path(directory) / f"{family}_{attention}.keras"
                model.save(path)
                restored = tf.keras.models.load_model(path, compile=False, safe_mode=True)
                np.testing.assert_allclose(
                    np.asarray(restored(features, training=False)), before, atol=1e-6
                )
                print(f"PASS {family} attention={attention}: forward, backprop, save/load")
        root = Path(__file__).resolve().parents[1]
        bundle = json.loads((root / "models/camera_v3/bundle.json").read_text(encoding="utf-8"))
        members, originals = [], []
        for seed in (42, 2026, 2209):
            model = build_model(tf, "GRU", seed, attention=True)
            path = Path(directory) / f"gru_{seed}.keras"
            model.save(path)
            originals.append(model)
            members.append(
                {"model": path.name, "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            )
        bundle.update(members[0])
        bundle["members"] = members
        (Path(directory) / "bundle.json").write_text(json.dumps(bundle), encoding="utf-8")
        restored = RobustCameraModel(Path(directory))
        prepared = robust_features(features[:1])
        average = np.mean(
            [np.asarray(model(prepared, training=False)) for model in originals], axis=0
        )
        expected = assessment_from_probabilities(
            average, restored.temperature, restored.minimum_support
        )
        actual = restored.assess(features[0])
        np.testing.assert_allclose(actual.probabilities, expected.probabilities, atol=2e-6)
        np.testing.assert_allclose(actual.supported_score, expected.supported_score, atol=2e-6)
        print("PASS three-seed ensemble: actual loader matches independent probability mean")


if __name__ == "__main__":
    main()
