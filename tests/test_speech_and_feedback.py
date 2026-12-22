"""Optional speech input lifecycle and preservation of actual rejection causes."""

import time
import unittest
from unittest.mock import patch

import numpy as np
from test_research import FakeExtractor, FakeModel

from isaret_koprusu.application.learning import PracticeService
from isaret_koprusu.application.policies import DecisionPolicy
from isaret_koprusu.application.runtime import LocalRuntime
from isaret_koprusu.infrastructure.recognition.research import ResearchRecognizer


class Transcriber:
    def __init__(self):
        self.closed = 0

    def transcribe(self, pcm, rate):
        return "ben"

    def close(self):
        self.closed += 1


class SpeechAndFeedbackTests(unittest.TestCase):
    def test_diagnostics_exposes_only_quality_counts_and_expires(self):
        recognizer = ResearchRecognizer(FakeModel(), FakeExtractor())
        self.assertEqual(recognizer.diagnostics(), {"available": False})
        with patch(
            "isaret_koprusu.infrastructure.recognition.research.time.monotonic", return_value=100
        ):
            recognizer.recognize([None] * 32)
            diagnostic = recognizer.diagnostics()
            self.assertTrue(diagnostic["available"])
            self.assertEqual(
                set(diagnostic),
                {
                    "available",
                    "captured_frames",
                    "sampled_steps",
                    "shoulders_visible_steps",
                    "left_hand_steps",
                    "right_hand_steps",
                    "hand_steps",
                    "score",
                    "margin",
                    "reason",
                    "accepted",
                    "policy",
                    "model_profile",
                    "supported_score",
                    "minimum_supported_score",
                },
            )
            self.assertEqual(
                set(diagnostic["model_profile"]), {"model", "version", "feature_transform"}
            )
            diagnostic["score"] = -1
            self.assertGreaterEqual(recognizer.diagnostics()["score"], 0)
        with patch(
            "isaret_koprusu.infrastructure.recognition.research.time.monotonic", return_value=281
        ):
            self.assertEqual(recognizer.diagnostics(), {"available": False})
        recognizer.close()
        self.assertEqual(recognizer.diagnostics(), {"available": False})

    def wait(self, runtime):
        for _ in range(100):
            if runtime.status().get("transcription") in ("ready", "error"):
                return runtime.status()
            time.sleep(0.01)
        self.fail("Speech loading did not settle")

    def test_optional_transcriber_is_separate_from_tts_and_closes_once(self):
        transcriber = Transcriber()
        runtime = LocalRuntime(lambda: object(), lambda: object(), lambda: transcriber)
        runtime.start()
        self.assertEqual(self.wait(runtime)["transcription"], "ready")
        self.assertEqual(runtime.transcribe(bytes(16000), 16000), "ben")
        runtime.close()
        runtime.close()
        self.assertEqual(transcriber.closed, 1)
        self.assertEqual(runtime.status()["transcription"], "closed")

    def test_failed_transcriber_does_not_disable_sign_or_voice(self):
        def fail():
            raise RuntimeError("Missing local model")

        runtime = LocalRuntime(lambda: object(), lambda: object(), fail)
        runtime.start()
        status = self.wait(runtime)
        self.assertEqual(status["transcription"], "error")
        self.assertEqual(status["sign"], "ready")
        self.assertEqual(status["speech"], "ready")
        with self.assertRaises(RuntimeError):
            runtime.transcribe(bytes(16000), 16000)
        runtime.close()

    def test_practice_preserves_shoulder_rejection_instead_of_generic_uncertainty(self):
        recognizer = ResearchRecognizer(FakeModel(), FakeExtractor(False))
        result = PracticeService(recognizer).evaluate("ben", [None] * 32)
        self.assertEqual(result.outcome, "visibility")
        self.assertEqual(result.recognition.rejection_reason, "pose")
        self.assertIn("Omuz", result.message)
        self.assertFalse(result.recognition.quality.model_evaluated)
        recognizer.close()

    def test_practice_distinguishes_low_score_from_close_candidates(self):
        class LowScore(FakeModel):
            def predict(self, features):
                return np.full((1, 50), 0.02)

        class LowMargin(FakeModel):
            policy = DecisionPolicy("C", 0.45, 0.1, 16)

            def predict(self, features):
                values = np.full((1, 50), 0.03 / 48)
                values[0, :2] = [0.49, 0.48]
                return values

        for model, expected in ((LowScore(), "score"), (LowMargin(), "margin")):
            recognizer = ResearchRecognizer(model, FakeExtractor())
            result = PracticeService(recognizer).evaluate("ben", [None] * 32)
            self.assertEqual(result.recognition.rejection_reason, expected)
            self.assertEqual(result.message, result.recognition.message)
            self.assertTrue(result.recognition.quality.model_evaluated)
            self.assertEqual(result.recognition.quality.minimum_score, model.policy.score)
            recognizer.close()
