"""The hands seen in preview must remain attached to the same captured image."""

import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

from fastapi.testclient import TestClient
from test_camera_alignment import body, extractor
from test_research import FakeModel
from test_research_integration import MemoryVoice, frame

from isaret_koprusu.application.communication import CommunicationService
from isaret_koprusu.application.runtime import LocalRuntime
from isaret_koprusu.application.tracking_frames import TrackingFrames
from isaret_koprusu.domain.communication import HandObservation
from isaret_koprusu.infrastructure.recognition.research import ResearchRecognizer
from isaret_koprusu.presentation.web.api import create_app


class TrackingFramesTests(unittest.TestCase):
    def test_exact_image_binding_expiry_and_single_use(self):
        now = [0.0]
        cache = TrackingFrames(ttl=20, clock=lambda: now[0])
        identifier = cache.offer("frame", ())
        with self.assertRaises(ValueError):
            cache.consume(["different image"], [identifier])
        self.assertEqual(cache.consume(["frame"], [identifier]), [()])
        with self.assertRaises(ValueError):
            cache.consume(["frame"], [identifier])
        identifier = cache.offer("frame", ())
        now[0] = 21
        cache.prune()
        self.assertFalse(cache._entries)
        with self.assertRaises(ValueError):
            cache.consume(["frame"], [identifier])

    def test_capacity_cancel_and_duplicate_ids_are_bounded(self):
        cache = TrackingFrames(capacity=2)
        first = cache.offer("first", ())
        second = cache.offer("second", ())
        cache.offer("third", ())
        self.assertEqual(len(cache._entries), 2)
        with self.assertRaises(ValueError):
            cache.consume(["first"], [first])
        with self.assertRaises(ValueError):
            cache.consume(["second", "second"], [second, second])
        cache.clear()
        self.assertFalse(cache._entries)

    def test_concurrent_consumption_cannot_reuse_observations(self):
        cache = TrackingFrames()
        identifier = cache.offer("frame", ())

        def consume(_):
            try:
                cache.consume(["frame"], [identifier])
                return True
            except ValueError:
                return False

        with ThreadPoolExecutor(8) as pool:
            self.assertEqual(sum(pool.map(consume, range(8))), 1)

    def test_preview_hands_reach_both_recognition_and_practice_without_redetection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "index.html").write_text("test")
            adapter = extractor(body(), [])
            hands = tuple(
                HandObservation(side, ((x, 0.5, 0),) * 21)
                for side, x in (("Left", 0.6), ("Right", 0.4))
            )
            adapter.track = lambda image: hands
            adapter.close = Mock()
            adapter.hands.detect.side_effect = AssertionError(
                "Preview hands must not be redetected"
            )
            voice = MemoryVoice()
            runtime = LocalRuntime(lambda: ResearchRecognizer(FakeModel(), adapter), voice.probe)
            service = CommunicationService(runtime, runtime, voice, runtime)
            app = create_app(service, runtime, root)
            with TestClient(app, base_url="http://127.0.0.1:8765") as client:
                bootstrap = client.get("/api/bootstrap").json()
                headers = {"X-Local-Token": bootstrap["token"]}
                for _ in range(100):
                    if runtime.status()["sign"] == "ready":
                        break
                    time.sleep(0.01)
                encoded = frame(0)
                for path in ("/api/recognize", "/api/practice/ben"):
                    identifiers = [
                        client.post("/api/track", headers=headers, json={"frame": encoded}).json()[
                            "packet_id"
                        ]
                        for _ in range(8)
                    ]
                    payload = {"frames": [encoded] * 8, "tracking_ids": identifiers}
                    response = client.post(path, headers=headers, json=payload)
                    self.assertEqual(response.status_code, 200, response.text)
                    result = response.json().get("recognition", response.json())
                    self.assertEqual(result["quality"]["left_hand_steps"], 32)
                    self.assertEqual(result["quality"]["right_hand_steps"], 32)
                    self.assertEqual(result["word"], "Ben")
                    self.assertEqual(
                        client.post(path, headers=headers, json=payload).status_code, 422
                    )
                adapter.hands.detect.assert_not_called()
                self.assertEqual(adapter.body.detect.call_count, 64)
