"""Report-specific feature, policy, inference and lifecycle behavior without hardware."""

import pickle
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from isaret_koprusu.application.confirmation import CandidateConfirmation
from isaret_koprusu.application.policies import (
    DecisionPolicy,
    classification_metrics,
    decide,
    select_policy,
)
from isaret_koprusu.application.pose import prepare_pose
from isaret_koprusu.application.runtime import LocalRuntime
from isaret_koprusu.infrastructure.datasets.numeric_pose import read_numeric_pose
from isaret_koprusu.infrastructure.recognition.research import ResearchRecognizer
from isaret_koprusu.training.contract_checks import fixture, run_contract_checks


def scores(top, value=0.9):
    result = np.full((len(top), 50), (1 - value) / 49)
    result[np.arange(len(top)), top] = value
    return result


class ContractTests(unittest.TestCase):
    def test_ten_fixed_source_camera_contracts(self):
        result = run_contract_checks()
        self.assertEqual(len(result["cases"]), 10)
        self.assertTrue(result["passed"], result)

    def test_sampling_before_detection_preserves_the_contract(self):
        points, confidence = fixture()
        indices = np.rint(np.linspace(0, len(points) - 1, 32)).astype(int)
        np.testing.assert_array_equal(
            prepare_pose(points, confidence).features,
            prepare_pose(points[indices], confidence[indices]).features,
        )

    def test_nonfinite_empty_bad_mask_and_tiny_scale_are_rejected(self):
        points, conf = fixture()
        for bad_points, bad_conf in (
            (points * np.nan, conf),
            (points[:0], conf[:0]),
            (points, conf * 0.5),
        ):
            with self.subTest():
                with self.assertRaises(ValueError):
                    prepare_pose(bad_points, bad_conf)
        points[:, 12] = points[:, 11] + 1e-8
        with self.assertRaises(ValueError):
            prepare_pose(points, conf)

    def test_numeric_reader_blocks_arbitrary_pickle_globals(self):
        with self.assertRaises(pickle.UnpicklingError):
            read_numeric_pose(pickle.dumps(eval))

    def test_translation_and_positive_scale_invariance(self):
        points, conf = fixture()
        np.testing.assert_allclose(
            prepare_pose(points, conf).features,
            prepare_pose(points * 2 + 5, conf).features,
            atol=4e-6,
        )


class PolicyTests(unittest.TestCase):
    def test_a_common_rejection_b_score_and_c_visibility(self):
        values = scores([0, 1, 2])
        np.testing.assert_array_equal(
            decide(values, [32, 0, 32], [True, True, False], DecisionPolicy("A")), [0, 1, -1]
        )
        np.testing.assert_array_equal(
            decide(values, [32, 0, 32], [True, True, False], DecisionPolicy("C", 0.5, 0.1, 16)),
            [0, -1, -1],
        )
        self.assertEqual(decide(scores([0], 0.4), [32], [True], DecisionPolicy("B", 0.5))[0], -1)

    def test_invalid_model_scores_fail_closed(self):
        for values in (np.zeros((1, 50)), np.ones((1, 49)), scores([0]) * np.nan):
            with self.subTest():
                with self.assertRaises(ValueError):
                    decide(values, [32], [True], DecisionPolicy("A"))

    def test_counts_include_known_rejection_and_outside_false_positive(self):
        result = classification_metrics([0, 1, -1, -1], [0, -1, 0, -1])
        self.assertEqual(result["coverage"], 0.5)
        self.assertEqual(result["accepted_accuracy"], 1)
        self.assertEqual(result["outside_acceptance"], 0.5)
        self.assertAlmostEqual(result["class_f1"][0], 2 / 3)
        self.assertEqual(result["confusion_matrix_with_reject"][1][50], 1)

    def test_validation_constraint_prioritizes_outside_acceptance(self):
        result = select_policy(
            np.concatenate([scores([0] * 10, 0.8), scores([0] * 10, 0.55)]),
            np.array([0] * 10 + [-1] * 10),
            np.full(20, 32),
            np.ones(20, bool),
            "B",
        )
        self.assertTrue(result["feasible"])
        self.assertEqual(result["metrics"]["coverage"], 1)
        self.assertEqual(result["metrics"]["outside_acceptance"], 0)

    def test_unmet_constraint_is_not_reported_as_achieved(self):
        result = select_policy(
            scores([0] * 5, 0.1), np.zeros(5, int), np.full(5, 32), np.ones(5, bool), "C"
        )
        self.assertFalse(result["feasible"])
        self.assertIsNone(result["metrics"]["accepted_accuracy"])


class ConfirmationTests(unittest.TestCase):
    def test_expired_replaced_cancelled_and_double_confirmations_fail(self):
        now = [0.0]
        service = CandidateConfirmation(clock=lambda: now[0])
        old = service.offer("Ben")
        new = service.offer("Sen")
        with self.assertRaises(ValueError):
            service.confirm(old)
        self.assertEqual(service.confirm(new), "Sen")
        with self.assertRaises(ValueError):
            service.confirm(new)
        token = service.offer("Ben")
        now[0] = 121
        with self.assertRaises(ValueError):
            service.confirm(token)
        token = service.offer("Ben")
        service.clear()
        with self.assertRaises(ValueError):
            service.confirm(token)

    def test_concurrent_confirmation_consumes_once(self):
        service = CandidateConfirmation()
        token = service.offer("Ben")

        def confirm(_):
            try:
                return service.confirm(token)
            except ValueError:
                return None

        with ThreadPoolExecutor(8) as pool:
            self.assertEqual(list(pool.map(confirm, range(8))).count("Ben"), 1)


class FakeModel:
    policy = DecisionPolicy("C", 0.5, 0.1, 16)

    def predict(self, features):
        return scores([0])


class FakeExtractor:
    def __init__(self, shoulders=True):
        self.closed = 0
        self.shoulders = shoulders

    def extract(self, frame):
        points, conf = fixture()
        if not self.shoulders:
            conf[:, 11:13] = 0
        return points[0], conf[0], ()

    def close(self):
        self.closed += 1

    def track(self, frame):
        return self.extract(frame)[2]


class RuntimeTests(unittest.TestCase):
    def test_real_recognition_orchestration_rejects_bad_shoulders(self):
        extractor = FakeExtractor(False)
        recognizer = ResearchRecognizer(FakeModel(), extractor)
        result = recognizer.recognize([None] * 32)
        self.assertIsNone(result.word)
        self.assertIn("omuz", result.message)
        recognizer.close()

    def test_recognition_and_idempotent_close(self):
        extractor = FakeExtractor()
        recognizer = ResearchRecognizer(FakeModel(), extractor)
        result = recognizer.recognize([None] * 80)
        self.assertEqual(result.word, "Ben")
        self.assertEqual(result.detected_frames, 32)
        recognizer.close()
        recognizer.close()
        self.assertEqual(extractor.closed, 1)
        with self.assertRaises(RuntimeError):
            recognizer.track(None)

    def test_close_during_model_loading_releases_late_resource(self):
        entered, release = threading.Event(), threading.Event()
        resource = FakeExtractor()

        def factory():
            entered.set()
            release.wait(3)
            return resource

        runtime = LocalRuntime(factory, lambda: None)
        runtime.start()
        self.assertTrue(entered.wait(3))
        runtime.close()
        release.set()
        runtime._thread.join(3)
        self.assertEqual(resource.closed, 1)
        self.assertEqual(runtime.status()["sign"], "closed")


if __name__ == "__main__":
    unittest.main()
