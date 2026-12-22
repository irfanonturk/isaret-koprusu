"""Bounded malformed-input, concurrency and recovery checks without hardware."""

import base64
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from test_research import FakeExtractor, FakeModel
from test_research_integration import MemoryVoice, frame

from isaret_koprusu.application.communication import CommunicationService
from isaret_koprusu.application.runtime import LocalRuntime
from isaret_koprusu.infrastructure.recognition.research import ResearchRecognizer
from isaret_koprusu.presentation.web.api import create_app


class ApiResilienceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        (root / "index.html").write_text("<h1>Test</h1>")
        voice = MemoryVoice()
        self.runtime = LocalRuntime(
            lambda: ResearchRecognizer(FakeModel(), FakeExtractor()), voice.probe
        )
        service = CommunicationService(self.runtime, None, voice, self.runtime)
        self.client = TestClient(
            create_app(service, self.runtime, root),
            base_url="http://127.0.0.1:8765",
            raise_server_exceptions=False,
        )
        self.client.__enter__()
        self.token = self.client.get("/api/bootstrap").json()["token"]
        self.headers = {"X-Local-Token": self.token}
        for _ in range(100):
            if self.runtime.status()["sign"] == "ready":
                break
            time.sleep(0.01)

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp.cleanup()

    def test_non_ascii_header_bytes_fail_closed_without_server_error(self):
        for name in (b"host", b"origin", b"x-local-token"):
            for value in (b"\xff", "İ".encode(), b"\x00", b"x" * 10000):
                with self.subTest(name=name, value=value[:8]):
                    response = self.client.get(
                        "/api/status",
                        headers=[(b"x-local-token", self.token.encode()), (name, value)],
                    )
                    self.assertIn(response.status_code, (400, 403))

    def test_malformed_json_and_boundary_inputs_do_not_break_next_valid_request(self):
        for content in (
            b"",
            b"{",
            b"null",
            b"[]",
            b'{"frames":true}',
            b'{"frames":[null]}',
            b"NaN",
        ):
            with self.subTest(content=content):
                response = self.client.post(
                    "/api/recognize",
                    headers={**self.headers, "Content-Type": "application/json"},
                    content=content,
                )
                self.assertEqual(response.status_code, 422)
        for count in (0, 1, 7, 81, 100):
            response = self.client.post(
                "/api/recognize", headers=self.headers, json={"frames": [frame(180)] * count}
            )
            self.assertEqual(response.status_code, 422)
        self.assertEqual(self.client.get("/api/status", headers=self.headers).status_code, 200)

    def test_image_decoder_rejects_oversized_dimensions_and_invalid_encodings(self):
        _, image = cv2.imencode(".png", np.zeros((1000, 1000, 3), np.uint8))
        for encoded in (
            "bad!",
            "",
            "İ",
            base64.b64encode(b"not an image").decode(),
            base64.b64encode(image).decode(),
            "A" * 200001,
        ):
            response = self.client.post("/api/track", headers=self.headers, json={"frame": encoded})
            self.assertEqual(response.status_code, 422)
        self.assertEqual(
            self.client.post(
                "/api/track", headers=self.headers, json={"frame": frame(180)}
            ).status_code,
            200,
        )

    def test_concurrent_clips_leave_only_one_current_confirmable_candidate(self):
        payload = {"frames": [frame(180)] * 32}
        with ThreadPoolExecutor(8) as pool:
            results = list(
                pool.map(
                    lambda _: self.client.post(
                        "/api/recognize", headers=self.headers, json=payload
                    ),
                    range(24),
                )
            )
        self.assertTrue(all(result.status_code == 200 for result in results))
        accepted = 0
        for response in results:
            token = response.json()["candidate_id"]
            if token:
                confirmed = self.client.post(
                    "/api/confirm", headers=self.headers, json={"candidate_id": token}
                )
                self.assertIn(confirmed.status_code, (200, 422))
                accepted += confirmed.status_code == 200
        self.assertEqual(accepted, 1)

    def test_fifty_confirm_cancel_and_sound_cycles_do_not_reuse_candidates(self):
        payload = {"frames": [frame(180)] * 8}
        for cycle in range(50):
            with self.subTest(cycle=cycle):
                candidate = self.client.post(
                    "/api/recognize", headers=self.headers, json=payload
                ).json()["candidate_id"]
                if cycle % 2:
                    self.client.post("/api/cancel", headers=self.headers)
                    expected = 422
                else:
                    expected = 200
                response = self.client.post(
                    "/api/confirm", headers=self.headers, json={"candidate_id": candidate}
                )
                self.assertEqual(response.status_code, expected)
                self.assertEqual(
                    self.client.post(
                        "/api/speak", headers=self.headers, json={"text": "Ben"}
                    ).status_code,
                    200,
                )

    def test_text_limits_and_nonexistent_practice_target_fail_without_effect(self):
        for text in ("", " " * 3, "x" * 601):
            self.assertEqual(
                self.client.post(
                    "/api/speak", headers=self.headers, json={"text": text}
                ).status_code,
                422,
            )
        self.assertEqual(
            self.client.post(
                "/api/practice/not-in-scope",
                headers=self.headers,
                json={"frames": [frame(180)] * 8},
            ).status_code,
            422,
        )


if __name__ == "__main__":
    unittest.main()
