"""Versioned feature/calibration behavior without TensorFlow or hardware."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_camera_features import sequence
from test_research import FakeExtractor, FakeModel, scores

from isaret_koprusu.application.camera_features import camera_features
from isaret_koprusu.infrastructure.recognition.camera_model import CameraModel
from isaret_koprusu.infrastructure.recognition.research import ResearchModel, ResearchRecognizer


class CameraModelTests(unittest.TestCase):
    def test_prediction_uses_exact_training_transform(self):
        model = object.__new__(CameraModel)
        model.temperature = 1
        values = sequence().reshape(32, 225)
        with patch.object(ResearchModel, "predict", return_value=scores([8])) as predict:
            actual = model.predict(values)
            np.testing.assert_array_equal(predict.call_args.args[0], camera_features(values))
            self.assertEqual(actual.argmax(), 8)

    def test_temperature_preserves_rank_and_valid_distribution(self):
        model = object.__new__(CameraModel)
        model.temperature = 2
        with patch.object(ResearchModel, "predict", return_value=scores([8])):
            actual = model.predict(sequence().reshape(32, 225))
        self.assertEqual(actual.argmax(), 8)
        self.assertLess(actual.max(), 0.9)
        self.assertTrue(np.isfinite(actual).all())
        self.assertAlmostEqual(float(actual.sum()), 1)

    def test_wrong_transform_or_hash_fails_before_tensorflow_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "bundle.json").write_text(json.dumps({"feature_transform": "wrong"}))
            with (
                self.assertRaisesRegex(ValueError, "dönüşümü"),
                patch.object(ResearchModel, "__init__") as load,
            ):
                CameraModel(path)
            load.assert_not_called()

    def test_active_profile_distinguishes_new_camera_model_from_frozen_research(self):
        model = FakeModel()
        model.bundle = {
            "model": "lstm_42.keras",
            "runtime_profile": "camera-v2",
            "feature_transform": "upperbody-wrist-relative-v1",
        }
        recognizer = ResearchRecognizer(model, FakeExtractor())
        self.assertEqual(recognizer.profile()["version"], "camera-v2")
        recognizer.recognize([None] * 32)
        self.assertEqual(recognizer.diagnostics()["model_profile"]["version"], "camera-v2")
