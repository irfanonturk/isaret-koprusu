"""Local API boundary and product flows with injected in-memory adapters."""

import base64
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from isaret_koprusu.application.communication import CommunicationService
from isaret_koprusu.domain.communication import ClipResult, HandObservation, TrackingResult
from isaret_koprusu.domain.vocabulary import PHRASES, WORDS, find_phrase
from isaret_koprusu.presentation.web.api import create_app


class FakeRuntime:
    def start(self):
        pass

    def close(self):
        pass

    def status(self):
        return {"sign": "ready", "speech": "ready", "sign_error": "", "speech_error": ""}

    def recognize(self, frames):
        return ClipResult(None, 0, "No hand")

    def track(self, frame):
        return TrackingResult((HandObservation("Left", ((0.5, 0.5, 0.0),) * 21),), 12.0)

    def transcribe(self, pcm, sample_rate):
        return "teşekkür ederim"


class FakeVoice:
    def synthesize(self, text):
        return b"RIFF-test-wave"


class WebTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        (root / "index.html").write_text("<h1>İşaret Köprüsü</h1>", encoding="utf-8")
        (root / "assets").mkdir()
        (root / "assets/test-worker.mjs").write_text("export const ready = true;", encoding="utf-8")
        runtime = FakeRuntime()
        service = CommunicationService(runtime, runtime, FakeVoice(), runtime)
        self.app = create_app(service, runtime, root)
        self.client = TestClient(self.app, base_url="http://127.0.0.1:8765")
        self.client.__enter__()
        response = self.client.get("/api/bootstrap")
        self.headers = {"X-Local-Token": response.json()["token"]}

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp.cleanup()

    def test_catalog_scope_and_unverified_animation_status_are_explicit(self):
        data = self.client.get("/api/bootstrap").json()
        self.assertEqual(len(data["words"]), 50)
        self.assertEqual(len(data["phrases"]), 54)
        self.assertFalse(data["avatar_verified"])
        self.assertTrue(all(not p["verified"] for p in data["phrases"]))
        self.assertEqual(len(data["lessons"]), 50)
        self.assertFalse(data["reference"]["available"])
        self.assertTrue(all(not lesson["expert_verified"] for lesson in data["lessons"]))

    def test_tracking_returns_joint_observations_not_a_sign_prediction(self):
        import cv2
        import numpy as np

        _, encoded = cv2.imencode(".jpg", np.zeros((64, 64, 3), dtype=np.uint8))
        frame = base64.b64encode(encoded.tobytes()).decode()
        self.assertEqual(self.client.post("/api/track", json={"frame": frame}).status_code, 403)
        response = self.client.post("/api/track", headers=self.headers, json={"frame": frame})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()["hands"][0]["landmarks"]), 21)
        self.assertNotIn("word", response.json())

    def test_practice_uses_full_recognition_and_rejects_unknown_target(self):
        import cv2
        import numpy as np

        _, encoded = cv2.imencode(".jpg", np.zeros((64, 64, 3), dtype=np.uint8))
        frame = base64.b64encode(encoded.tobytes()).decode()
        response = self.client.post(
            "/api/practice/ben", headers=self.headers, json={"frames": [frame] * 16}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["outcome"], "visibility")
        self.assertIsNone(response.json()["recognition"]["word"])
        self.assertEqual(
            self.client.post(
                "/api/practice/unsupported", headers=self.headers, json={"frames": [frame] * 16}
            ).status_code,
            422,
        )

    def test_missing_reference_has_actionable_error_without_network_fetch(self):
        response = self.client.get("/reference/dictionary.pdf")
        self.assertEqual(response.status_code, 503)
        self.assertIn("Yerel", response.json()["detail"])

    def test_pdf_module_worker_is_javascript_even_on_windows_registry(self):
        response = self.client.get("/assets/test-worker.mjs")
        self.assertEqual(response.status_code, 200)
        self.assertIn("javascript", response.headers["content-type"])
        self.assertEqual(response.headers["x-content-type-options"], "nosniff")

    def test_requires_local_token_before_processing_media(self):
        self.assertEqual(self.client.post("/api/speak", json={"text": "Merhaba"}).status_code, 403)
        self.assertEqual(
            self.client.post(
                "/api/speak", json={"text": "Merhaba"}, headers=self.headers
            ).status_code,
            200,
        )

    def test_foreign_origin_and_dns_rebinding_host_are_rejected(self):
        self.assertEqual(
            self.client.get(
                "/api/bootstrap", headers={"Origin": "https://example.com"}
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.get("/api/bootstrap", headers={"Host": "example.com:8765"}).status_code, 403
        )

    def test_phrase_matching_does_not_invent_unsupported_translation(self):
        match = self.client.post(
            "/api/phrase", headers=self.headers, json={"text": "TEŞEKKÜR EDERİM!"}
        ).json()["phrase"]
        self.assertEqual(match["id"], "tesekkur")
        self.assertFalse(match["verified"])
        missing = self.client.post(
            "/api/phrase", headers=self.headers, json={"text": "Yarın akşam sinemaya gidelim."}
        ).json()["phrase"]
        self.assertIsNone(missing)

    def test_microphone_uses_local_pcm_and_returns_text(self):
        pcm = base64.b64encode(bytes(3200)).decode()
        response = self.client.post(
            "/api/transcribe", headers=self.headers, json={"pcm": pcm, "sample_rate": 16000}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["text"], "teşekkür ederim")
        self.assertEqual(response.json()["phrase"]["id"], "tesekkur")
        self.assertTrue(response.json()["needs_confirmation"])

    def test_invalid_audio_is_rejected_without_echoing_payload(self):
        response = self.client.post(
            "/api/transcribe",
            headers=self.headers,
            json={"pcm": "bad-base64", "sample_rate": 16000},
        )
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("bad-base64", response.text)
        response = self.client.post(
            "/api/transcribe", headers=self.headers, json={"pcm": "", "sample_rate": 44100}
        )
        self.assertEqual(response.status_code, 422)

    def test_speech_is_wave_response_and_empty_text_is_not_synthesized(self):
        response = self.client.post("/api/speak", headers=self.headers, json={"text": "Merhaba"})
        self.assertEqual(response.headers["content-type"], "audio/wav")
        self.assertTrue(response.content.startswith(b"RIFF"))
        self.assertEqual(
            self.client.post("/api/speak", headers=self.headers, json={"text": "   "}).status_code,
            422,
        )

    def test_malformed_images_do_not_reach_recognizer(self):
        response = self.client.post(
            "/api/recognize", headers=self.headers, json={"frames": ["invalid"] * 8}
        )
        self.assertEqual(response.status_code, 422)

    def test_request_size_and_browser_security_headers(self):
        response = self.client.post(
            "/api/speak",
            headers={**self.headers, "Content-Length": "6000000"},
            json={"text": "Merhaba"},
        )
        self.assertEqual(response.status_code, 413)
        response = self.client.get("/")
        self.assertIn("default-src 'self'", response.headers["content-security-policy"])
        self.assertEqual(response.headers["cache-control"], "no-store")

    def test_shutdown_requires_token_and_calls_only_registered_server(self):
        called = []
        self.app.state.request_shutdown = lambda: called.append(True)
        self.assertEqual(self.client.post("/api/shutdown", json={}).status_code, 403)
        response = self.client.post("/api/shutdown", json={}, headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(called, [True])


class CommunicationTests(unittest.TestCase):
    def test_phrase_normalization_and_limits(self):
        self.assertEqual(len(WORDS), 50)
        self.assertEqual(len(PHRASES), 54)
        self.assertEqual(find_phrase("HAYIR").id, "hayir")
        self.assertEqual(find_phrase("i\u0307yi").id, "iyi")
        self.assertEqual(find_phrase("hoşça kalın").id, "hoscakal")
        service = CommunicationService(FakeRuntime(), FakeRuntime(), FakeVoice())
        with self.assertRaises(ValueError):
            service.recognize([])
        with self.assertRaises(ValueError):
            service.transcribe(bytes(1601), 16000)
        with self.assertRaises(ValueError):
            service.speak("x" * 601)


if __name__ == "__main__":
    unittest.main()
