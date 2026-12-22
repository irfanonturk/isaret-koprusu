"""Unknown-output gating does not force a nearest known word, without real ML."""

import unittest

import numpy as np
from test_research import FakeExtractor, FakeModel

from isaret_koprusu.infrastructure.recognition.research import ResearchRecognizer
from isaret_koprusu.infrastructure.recognition.robust_model import assessment_from_probabilities


class SupportModel(FakeModel):
    def __init__(self, supported):
        self.supported = supported

    def assess(self, features):
        raw = np.zeros((1, 51))
        raw[0, 0] = self.supported
        raw[0, 50] = 1 - self.supported
        return assessment_from_probabilities(raw, 1, 0.65)


class RobustRecognitionTests(unittest.TestCase):
    def test_conditional_high_score_cannot_hide_the_unknown_probability(self):
        recognizer = ResearchRecognizer(SupportModel(0.2), FakeExtractor())
        result = recognizer.recognize([object()] * 32)
        self.assertIsNone(result.word)
        self.assertEqual(result.rejection_reason, "outside_vocabulary")
        self.assertGreater(result.score, 0.99)
        self.assertAlmostEqual(result.quality.supported_score, 0.2)
        self.assertAlmostEqual(result.quality.minimum_supported_score, 0.65)
        recognizer.close()

    def test_supported_result_still_uses_shared_policy(self):
        recognizer = ResearchRecognizer(SupportModel(0.9), FakeExtractor())
        result = recognizer.recognize([object()] * 32)
        self.assertEqual(result.word, "Ben")
        self.assertIsNone(result.rejection_reason)
        recognizer.close()

    def test_malformed_probabilities_fail_closed(self):
        for values in (np.zeros((1, 51)), np.ones((1, 50)), np.full((1, 51), np.nan)):
            with self.subTest():
                with self.assertRaises(ValueError):
                    assessment_from_probabilities(values, 1, 0.65)


if __name__ == "__main__":
    unittest.main()
