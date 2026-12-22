"""Preview acceleration must not run body inference or alter clip extraction."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from isaret_koprusu.infrastructure.vision.research_pose import ResearchPoseExtractor


class PreviewTrackingTests(unittest.TestCase):
    def build(self):
        extractor = object.__new__(ResearchPoseExtractor)
        extractor.closed = False
        extractor._last_timestamp = -1
        extractor.mp = SimpleNamespace(Image=Mock(), ImageFormat=SimpleNamespace(SRGB=1))
        point = SimpleNamespace(x=0.2, y=0.3, z=0.01)
        result = SimpleNamespace(
            hand_landmarks=[[point] * 21],
            handedness=[[SimpleNamespace(category_name="Left")]],
        )
        extractor._preview = Mock()
        extractor._preview.detect_for_video.return_value = result
        extractor.body, extractor.hands = Mock(), Mock()
        return extractor

    def test_preview_uses_only_temporal_hand_detector_with_increasing_timestamps(self):
        extractor = self.build()
        with patch(
            "isaret_koprusu.infrastructure.vision.research_pose.time.monotonic_ns",
            side_effect=[7_000_000, 7_000_000, 6_000_000],
        ):
            for _ in range(3):
                observations = extractor.track(np.zeros((24, 32, 3), np.uint8))
                self.assertEqual(observations[0].side, "Left")
                self.assertEqual(len(observations[0].landmarks), 21)
        self.assertEqual(
            [call.args[1] for call in extractor._preview.detect_for_video.call_args_list], [7, 8, 9]
        )
        extractor.body.detect.assert_not_called()
        extractor.hands.detect.assert_not_called()

    def test_all_native_resources_close_once_even_if_another_close_fails(self):
        extractor = self.build()
        extractor.hands.close.side_effect = RuntimeError("close failure")
        with self.assertRaises(RuntimeError):
            extractor.close()
        extractor.close()
        for resource in (extractor.hands, extractor.body, extractor._preview):
            resource.close.assert_called_once()
        with self.assertRaises(RuntimeError):
            extractor.track(None)

    def test_preview_reports_empty_hands_without_inventing_points(self):
        extractor = self.build()
        extractor._preview.detect_for_video.return_value = SimpleNamespace(
            hand_landmarks=[], handedness=[]
        )
        self.assertEqual(extractor.track(np.zeros((24, 32, 3), np.uint8)), ())


if __name__ == "__main__":
    unittest.main()
