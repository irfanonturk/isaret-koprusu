"""Full API/media/decision/approval lifecycles using real adapters and hardware-free ports."""

import base64
import io
import tempfile
import time
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import cv2
import numpy as np
from fastapi.testclient import TestClient
from test_research import FakeExtractor, FakeModel

from isaret_koprusu.application.communication import CommunicationService
from isaret_koprusu.application.runtime import LocalRuntime
from isaret_koprusu.infrastructure.recognition.research import ResearchRecognizer
from isaret_koprusu.presentation.web.api import create_app


class ImageExtractor(FakeExtractor):
    def extract(self, frame):
        points, confidence, observed = super().extract(frame)
        if not frame.any():
            confidence[:] = 0
        return points, confidence, observed


class MemoryVoice:
    def __init__(self, available=True):
        self.calls = []
        self.available = available
        self.closed = 0

    def probe(self):
        if not self.available:
            raise RuntimeError("Türkçe ses bulunamadı; metin kullanılabilir.")
        return self

    def synthesize(self, text):
        if not self.available:
            raise RuntimeError("Yerel ses kullanılamıyor.")
        self.calls.append(text)
        stream = io.BytesIO()
        with wave.open(stream, "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(16000)
            output.writeframes(bytes(3200))
        return stream.getvalue()

    def close(self):
        self.closed += 1


def frame(value):
    _, encoded = cv2.imencode(".jpg", np.full((64, 64, 3), value, np.uint8))
    return base64.b64encode(encoded.tobytes()).decode()


class ResearchIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "index.html").write_text("<h1>İşaret Köprüsü</h1>", encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def build(self, available=True):
        extractor = ImageExtractor()
        recognizer = ResearchRecognizer(FakeModel(), extractor)
        voice = MemoryVoice(available)
        runtime = LocalRuntime(lambda: recognizer, voice.probe)
        service = CommunicationService(runtime, None, voice, runtime)
        app = create_app(service, runtime, self.root, research=self.root)
        return app, runtime, extractor, voice

    def connect(self, client):
        headers = {"X-Local-Token": client.get("/api/bootstrap").json()["token"]}
        for _ in range(100):
            status = client.get("/api/status", headers=headers).json()
            if status["sign"] == "ready" and status["speech"] in ("ready", "error"):
                return headers, status
            time.sleep(0.01)
        self.fail("Runtime did not finish loading")

    def test_ten_complete_start_cancel_recognize_confirm_voice_close_lifecycles(self):
        for cycle in range(10):
            with self.subTest(cycle=cycle):
                app, runtime, extractor, voice = self.build()
                with TestClient(app, base_url="http://127.0.0.1:8765") as client:
                    headers, _ = self.connect(client)
                    empty = client.post(
                        "/api/recognize", headers=headers, json={"frames": [frame(0)] * 8}
                    )
                    self.assertEqual(empty.status_code, 200)
                    self.assertIsNone(empty.json()["word"])
                    self.assertIsNone(empty.json()["candidate_id"])
                    result = client.post(
                        "/api/recognize", headers=headers, json={"frames": [frame(180)] * 32}
                    ).json()
                    self.assertEqual(result["word"], "Ben")
                    client.post("/api/cancel", headers=headers)
                    self.assertEqual(
                        client.post(
                            "/api/confirm",
                            headers=headers,
                            json={"candidate_id": result["candidate_id"]},
                        ).status_code,
                        422,
                    )
                    result = client.post(
                        "/api/recognize", headers=headers, json={"frames": [frame(180)] * 32}
                    ).json()
                    confirmed = client.post(
                        "/api/confirm",
                        headers=headers,
                        json={"candidate_id": result["candidate_id"]},
                    )
                    self.assertEqual(confirmed.json()["word"], "Ben")
                    self.assertEqual(
                        client.post(
                            "/api/confirm",
                            headers=headers,
                            json={"candidate_id": result["candidate_id"]},
                        ).status_code,
                        422,
                    )
                    sound = client.post(
                        "/api/speak", headers=headers, json={"text": confirmed.json()["word"]}
                    )
                    self.assertEqual(sound.status_code, 200)
                    with wave.open(io.BytesIO(sound.content)) as recording:
                        self.assertEqual(recording.getframerate(), 16000)
                    self.assertEqual(voice.calls, ["Ben"])
                self.assertEqual(runtime.status()["sign"], "closed")
                self.assertEqual(extractor.closed, 1)
                self.assertEqual(voice.closed, 1)

    def test_missing_voice_keeps_recognition_available(self):
        app, runtime, extractor, voice = self.build(False)
        with TestClient(app, base_url="http://127.0.0.1:8765") as client:
            headers, status = self.connect(client)
            self.assertEqual(status["speech"], "error")
            result = client.post(
                "/api/recognize", headers=headers, json={"frames": [frame(180)] * 32}
            )
            self.assertEqual(result.json()["word"], "Ben")
            self.assertEqual(
                client.post("/api/speak", headers=headers, json={"text": "Ben"}).status_code, 503
            )
        self.assertEqual(extractor.closed, 1)

    def test_research_mode_keeps_avatar_outside_research_catalog(self):
        app, *_ = self.build()
        with TestClient(app, base_url="http://127.0.0.1:8765") as client:
            data = client.get("/api/bootstrap").json()
            self.assertTrue(data["research_mode"])
            self.assertEqual(data["phrases"], [])
            headers = {"X-Local-Token": data["token"]}
            sketches = client.get("/api/experimental/phrases", headers=headers).json()
            self.assertEqual(len(sketches["phrases"]), 54)
            self.assertFalse(sketches["verified"])
            self.assertFalse(sketches["included_in_research_evaluation"])

    def test_cancel_during_recognition_cannot_restore_pending_candidate(self):
        app, runtime, *_ = self.build()
        entered, release = Event(), Event()
        with TestClient(app, base_url="http://127.0.0.1:8765") as client:
            headers, _ = self.connect(client)
            original = runtime._sign.recognize

            def slow(frames):
                entered.set()
                release.wait(3)
                return original(frames)

            runtime._sign.recognize = slow
            with ThreadPoolExecutor(1) as executor:
                future = executor.submit(
                    client.post,
                    "/api/recognize",
                    headers=headers,
                    json={"frames": [frame(180)] * 32},
                )
                try:
                    self.assertTrue(entered.wait(3))
                    self.assertEqual(client.post("/api/cancel", headers=headers).status_code, 200)
                finally:
                    release.set()
                result = future.result(timeout=5)
            self.assertEqual(result.status_code, 200)
            self.assertIsNone(result.json()["candidate_id"])


if __name__ == "__main__":
    unittest.main()
