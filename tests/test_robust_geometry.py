"""Geometry and cross-validation boundaries without neural networks or cameras."""

import unittest

import numpy as np

from isaret_koprusu.application.robust_features import geometry_projection, robust_features
from isaret_koprusu.training.grouped_validation import person_folds


class RobustGeometryTests(unittest.TestCase):
    def test_projection_preserves_global_location_and_computes_bones(self):
        raw = np.zeros((32, 225), np.float32)
        raw[:, 33 * 3 : 33 * 3 + 3] = [0.2, 0.3, 1]
        raw[:, 34 * 3 : 34 * 3 + 3] = [0.25, 0.35, 1]
        projected = raw @ geometry_projection()
        np.testing.assert_array_equal(projected[:, :225], raw)
        np.testing.assert_allclose(
            projected[:, 225 + 34 * 3 : 225 + 34 * 3 + 3],
            np.tile([0.05, 0.05, 1], (32, 1)),
            atol=1e-6,
        )

    def test_degenerate_palm_does_not_amplify_coordinates(self):
        raw = np.zeros((32, 75, 3), np.float32)
        raw[:, 33:54] = [0.01, 0.02, 1]
        raw[:, 41, :2] = [0.04, 0.05]
        before = raw.copy()
        actual = robust_features(raw.reshape(32, 225)).reshape(32, 75, 3)
        np.testing.assert_array_equal(actual[:, 33:], raw[:, 33:])
        np.testing.assert_array_equal(raw, before)

    def test_person_folds_never_mix_people_and_each_row_is_tested_once(self):
        people = np.repeat([f"signer{i}" for i in range(31)], 6)
        counts = np.zeros(len(people), int)
        for fold in person_folds(people):
            a, b, c = (set(people[indices]) for indices in (fold.train, fold.validation, fold.test))
            self.assertFalse(a & b or a & c or b & c)
            self.assertEqual(len(fold.train) + len(fold.validation) + len(fold.test), len(people))
            counts[fold.test] += 1
        np.testing.assert_array_equal(counts, 1)

    def test_person_split_is_reproducible_and_insufficient_groups_fail(self):
        people = np.repeat(np.arange(10), 3)
        for first, second in zip(person_folds(people), person_folds(people)):
            np.testing.assert_array_equal(first.test, second.test)
        with self.assertRaises(ValueError):
            person_folds(np.arange(4), 5)
