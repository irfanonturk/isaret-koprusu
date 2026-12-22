"""Hand location/shape stay separate without relying on camera-invisible body parts."""

import unittest

import numpy as np

from isaret_koprusu.application.camera_features import camera_features


def sequence():
    values = np.zeros((32, 75, 3), np.float32)
    values[:, :, 2] = 1
    values[:, 0, :2] = [0, -0.6]
    values[:, 11, :2] = [0.5, 0]
    values[:, 12, :2] = [-0.5, 0]
    for start in (33, 54):
        values[:, start : start + 21, 0] = np.linspace(-0.1, 0.1, 21)
        values[:, start : start + 21, 1] = np.linspace(0, 0.3, 21)
    return values


class CameraFeaturesTests(unittest.TestCase):
    def test_hand_shape_is_size_invariant_but_wrist_location_is_retained(self):
        a = sequence()
        b = a.copy()
        for start in (33, 54):
            wrist = b[:, start : start + 1, :2].copy()
            b[:, start : start + 21, :2] = (b[:, start : start + 21, :2] - wrist) * 1.5 + wrist
        original = camera_features(a.reshape(32, 225)).reshape(32, 75, 3)
        resized = camera_features(b.reshape(32, 225)).reshape(32, 75, 3)
        np.testing.assert_allclose(original, resized, atol=2e-6)
        b[:, 33:54, :2] += [0.2, 0.1]
        moved = camera_features(b.reshape(32, 225)).reshape(32, 75, 3)
        np.testing.assert_allclose(moved[:, 34:54], original[:, 34:54], atol=2e-6)
        np.testing.assert_allclose(moved[:, 33, :2], original[:, 33, :2] + [0.2, 0.1])

    def test_absent_hands_stay_zero_without_fabricating_evidence(self):
        a = sequence()
        a[:, 33:] = 0
        actual = camera_features(a.reshape(32, 225)).reshape(32, 75, 3)
        np.testing.assert_array_equal(actual[:, 33:], 0)
        self.assertTrue(np.isfinite(actual).all())

    def test_offscreen_body_detail_does_not_change_features(self):
        a = sequence()
        b = a.copy()
        b[:, 1:11] = 42
        b[:, 17:33] = 99
        np.testing.assert_array_equal(
            camera_features(a.reshape(32, 225)), camera_features(b.reshape(32, 225))
        )

    def test_batch_matches_individual_transform_without_mutating_input(self):
        source = sequence().reshape(32, 225)
        before = source.copy()
        batch = np.stack([source, source])
        transformed = camera_features(batch)
        np.testing.assert_array_equal(transformed[0], camera_features(source))
        np.testing.assert_array_equal(source, before)

    def test_invalid_dimensions_and_nonfinite_values_are_rejected(self):
        for invalid in (np.zeros((16, 225)), np.zeros((32, 224)), np.full((32, 225), np.nan)):
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                camera_features(invalid)
