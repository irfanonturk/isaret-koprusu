"""Behavioral checks with in-memory substitutes; no camera, network, or speech device."""

import time
import unittest
from threading import Event

from isaret_koprusu.application.events import SessionChannel, SessionEvent
from isaret_koprusu.application.session import RecognitionSession
from isaret_koprusu.application.text import SpeakText, TextComposition
from isaret_koprusu.config import CaptureSettings
from isaret_koprusu.domain.entities import Prediction


class FakeCamera:
    def __init__(self, fail=False):
        self.opened = False
        self.closed = False
        self.fail = fail
        self.tick = Event()

    def open(self):
        self.opened = True

    def read(self):
        self.tick.wait(0.002)
        if self.fail:
            raise RuntimeError("test capture failure")
        return "frame"

    def close(self):
        self.closed = True


class FakeExtractor:
    closed = False

    def extract(self, frame):
        return [1.0] * 99, []

    def close(self):
        self.closed = True


class FakeRenderer:
    def render(self, frame, points):
        return frame


class FakeRecognizer:
    def __init__(self):
        self.calls = 0

    def predict(self, frames, times):
        self.calls += 1
        return Prediction("Merhaba", 0.95, "test result")


class ApplicationTests(unittest.TestCase):
    def test_confirmed_word_can_only_be_consumed_once(self):
        text = TextComposition()
        text.replace("Merhaba")
        text.offer(Prediction("yardım", 0.9, ""))
        self.assertEqual(text.accept(), "Merhaba yardım")
        self.assertEqual(text.accept(), "Merhaba yardım")
        text.offer(Prediction(None, 0, "rejected"))
        self.assertEqual(text.accept(), "Merhaba yardım")

    def test_user_edits_and_unicode_are_preserved(self):
        text = TextComposition()
        text.replace("Teşekkür ederim\n")
        text.offer(Prediction("görüşürüz", 0.9, ""))
        self.assertEqual(text.accept(), "Teşekkür ederim\ngörüşürüz")
        self.assertEqual(text.remove_last(), "Teşekkür ederim")

    def test_empty_text_never_reaches_speech_device(self):
        class Output:
            received = []

            def speak(self, text, callback):
                self.received.append(text)
                callback("done")

        output = Output()
        service = SpeakText(output)
        messages = []
        self.assertFalse(service.execute(" \n ", messages.append))
        self.assertTrue(service.execute(" Merhaba ", messages.append))
        self.assertEqual(output.received, ["Merhaba"])
        self.assertEqual(messages, ["done"])

    def test_preview_pressure_does_not_drop_result_or_error(self):
        channel = SessionChannel()
        for i in range(1000):
            channel.preview(i)
        result = SessionEvent("prediction", Prediction("Merhaba", 0.9, ""))
        channel.publish(result)
        channel.publish(SessionEvent("error", "test"))
        self.assertEqual(channel.take_preview(), 999)
        self.assertIsNone(channel.take_preview())
        self.assertEqual([e.kind for e in channel.drain()], ["prediction", "error"])


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.sessions = []

    def tearDown(self):
        for session in self.sessions:
            session.stop()
            self.assertTrue(session.wait())

    def make_session(self, camera=None, extractor=None, recognizer=None):
        camera = camera or FakeCamera()
        extractor = extractor or FakeExtractor()
        session = RecognitionSession(
            lambda: camera,
            lambda: extractor,
            lambda: recognizer,
            FakeRenderer(),
            CaptureSettings(min_frames=2, min_seconds=0.001, max_seconds=0.1),
        )
        self.sessions.append(session)
        return session, camera, extractor

    def event(self, session, kind, timeout=2):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for event in session.drain_events():
                if event.kind == kind:
                    return event
            time.sleep(0.005)
        self.fail(f"No {kind} event")

    def test_construction_is_lazy_and_missing_model_disables_recognition(self):
        session, camera, extractor = self.make_session()
        self.assertFalse(camera.opened)
        self.assertFalse(session.running)
        self.assertFalse(session.begin())
        self.assertTrue(session.start())
        self.assertFalse(self.event(session, "ready").value)
        self.assertFalse(session.begin())
        session.stop()
        self.assertTrue(session.wait())
        self.assertTrue(camera.closed)
        self.assertTrue(extractor.closed)

    def test_capture_error_releases_both_resources(self):
        session, camera, extractor = self.make_session(camera=FakeCamera(fail=True))
        session.start()
        self.assertIn("test capture failure", self.event(session, "error").value)
        self.assertTrue(session.wait())
        self.assertTrue(camera.closed)
        self.assertTrue(extractor.closed)

    def test_extractor_initialization_failure_still_closes_camera(self):
        camera = FakeCamera()

        def fail():
            raise RuntimeError("bad model")

        session = RecognitionSession(
            lambda: camera, fail, lambda: None, FakeRenderer(), CaptureSettings()
        )
        self.sessions.append(session)
        session.start()
        self.event(session, "error")
        self.assertTrue(session.wait())
        self.assertTrue(camera.closed)
        self.assertFalse(camera.opened)

    def test_long_capture_auto_finishes_once(self):
        recognizer = FakeRecognizer()
        session, _, _ = self.make_session(recognizer=recognizer)
        session.start()
        self.event(session, "ready")
        self.assertTrue(session.begin())
        self.assertFalse(session.begin())
        prediction = self.event(session, "prediction").value
        self.assertEqual(prediction.label, "Merhaba")
        self.assertEqual(recognizer.calls, 1)
        session.stop()
        self.assertTrue(session.wait())

    def test_restart_does_not_replay_previous_session_events(self):
        session, _, _ = self.make_session()
        session.start()
        self.event(session, "ready")
        session.stop()
        self.assertTrue(session.wait())
        # Do not consume the old stopped event: start must replace its channel.
        session.start()
        self.assertFalse(self.event(session, "ready").value)
        self.assertFalse(session.stop_requested)


if __name__ == "__main__":
    unittest.main()
