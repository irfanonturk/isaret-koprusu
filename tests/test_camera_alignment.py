"""Frame geometry and anatomical hand association without camera or native models."""

import unittest
from itertools import permutations
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np

from isaret_koprusu.application.pose import prepare_pose
from isaret_koprusu.infrastructure.vision.research_pose import ResearchPoseExtractor


def body(left=(0.6, 0.5), right=(0.4, 0.5), left_visibility=0.99, right_visibility=0.99):
    points = [NS(x=0.5, y=0.5, visibility=0.99) for _ in range(33)]
    points[11], points[12] = NS(x=0.65, y=0.3, visibility=0.99), NS(x=0.35, y=0.3, visibility=0.99)
    points[15], points[16] = (
        NS(x=left[0], y=left[1], visibility=left_visibility),
        NS(x=right[0], y=right[1], visibility=right_visibility),
    )
    return points


def detection(x, side, score=0.9):
    return [NS(x=x, y=0.5, z=0) for _ in range(21)], [NS(category_name=side, score=score)]


def extractor(pose, detections):
    instance = object.__new__(ResearchPoseExtractor)
    instance.closed = False
    instance.mp = NS(Image=lambda **args: args["data"], ImageFormat=NS(SRGB=1))
    instance.body = Mock()
    instance.body.detect.return_value = NS(pose_landmarks=[pose])
    instance.hands = Mock()
    instance.hands.detect.return_value = NS(
        hand_landmarks=[x[0] for x in detections], handedness=[x[1] for x in detections]
    )
    return instance


class CameraAlignmentTests(unittest.TestCase):
    def test_landscape_and_portrait_preserve_square_source_geometry(self):
        results = []
        for height, width in ((480, 480), (480, 640), (640, 480), (360, 640)):
            pose = body()
            detections = [detection(0.6, "Left"), detection(0.4, "Right")]
            for landmark in [*pose, *detections[0][0], *detections[1][0]]:
                side = min(height, width)
                landmark.x = (landmark.x * side + (width - side) / 2) / width
                landmark.y = (landmark.y * side + (height - side) / 2) / height
            instance = extractor(pose, detections)
            points, confidence, observations = instance.extract(
                np.zeros((height, width, 3), np.uint8)
            )
            results.append(prepare_pose([points] * 32, [confidence] * 32).features)
            # Rendering/overlay coordinates remain normalized to the original frame.
            self.assertAlmostEqual(observations[0].landmarks[0][1], detections[0][0][0].y)
        for features in results[1:]:
            np.testing.assert_allclose(features, results[0], atol=1e-6)

    def test_close_hands_cannot_overwrite_each_other(self):
        instance = extractor(body(), [detection(0.49, "Left", 0.8), detection(0.48, "Right", 0.95)])
        points, confidence, observations = instance.extract(np.zeros((480, 480, 3), np.uint8))
        self.assertTrue((confidence[33:] == 1).all())
        self.assertEqual(len(observations), 2)
        self.assertAlmostEqual(points[33, 0], 0.49)
        self.assertAlmostEqual(points[54, 0], 0.48)

    def test_crossed_hands_follow_anatomical_wrists_not_screen_order(self):
        for detections in permutations([detection(0.28, "Right"), detection(0.72, "Left")]):
            instance = extractor(body(left=(0.28, 0.5), right=(0.72, 0.5)), detections)
            points, _, _ = instance.extract(np.zeros((480, 480, 3), np.uint8))
            self.assertAlmostEqual(points[33, 0], 0.28)
            self.assertAlmostEqual(points[54, 0], 0.72)

    def test_one_visible_wrist_anchors_two_hands(self):
        instance = extractor(
            body(right_visibility=0.1), [detection(0.6, "Right"), detection(0.4, "Left")]
        )
        points, confidence, _ = instance.extract(np.zeros((480, 480, 3), np.uint8))
        self.assertTrue((confidence[33:] == 1).all())
        self.assertAlmostEqual(points[33, 0], 0.6)
        self.assertAlmostEqual(points[54, 0], 0.4)
