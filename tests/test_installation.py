"""Preflight failures are actionable without loading ML, opening devices or network."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from isaret_koprusu.application.pose import CONTRACT
from isaret_koprusu.domain.vocabulary import WORDS
from isaret_koprusu.infrastructure.installation import installation_issues


class InstallationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        for directory in ("frontend/dist/assets", "models/research", "references"):
            (self.root / directory).mkdir(parents=True)
        for filename in (
            "models/hand_landmarker.task",
            "models/pose_landmarker_lite.task",
            "references/meb_tid_2015.pdf",
            "frontend/dist/assets/app.js",
            "frontend/dist/assets/app.css",
            "models/research/gru_42.keras",
        ):
            (self.root / filename).write_bytes(b"fixture")
        (self.root / "frontend/dist/index.html").write_text(
            '<script src="/assets/app.js"></script><link href="/assets/app.css" rel="stylesheet">',
            encoding="utf-8",
        )
        digest = hashlib.sha256(b"fixture").hexdigest()
        bundle = {
            "contract": CONTRACT,
            "input_shape": [32, 225],
            "classes": [{"id": identifier} for identifier in WORDS],
            "model": "gru_42.keras",
            "model_sha256": digest,
            "policy": {"name": "C", "score": 0.7, "margin": 0.05, "min_hand_frames": 24},
        }
        self.write_json("models/research/bundle.json", bundle)
        for filename in ("lesson_crops.json", "lesson_entries.json"):
            lessons = {
                identifier: [0.1, 0.1, 0.5, 0.5]
                if filename == "lesson_crops.json"
                else {"panels": [{"crop": [0.1, 0.1, 0.5, 0.5]}]}
                for identifier in WORDS
            }
            self.write_json(f"references/{filename}", {"source_sha256": digest, "lessons": lessons})
        clips = {
            identifier: {
                "id": identifier,
                "dimensions": 2,
                "nose_height": 0.6,
                "duration_ms": 3200,
                "has_hands": [True, True],
                "points": [[[0, 0]] * 46] * 64,
            }
            for identifier in WORDS
        }
        self.write_json("references/avatar_motions.json", {"version": 1, "clips": clips})
        self.write_json(
            "references/avatar_motion_sources.json",
            {
                "library_sha256": hashlib.sha256(
                    (self.root / "references/avatar_motions.json").read_bytes()
                ).hexdigest()
            },
        )

    def write_json(self, filename, value):
        (self.root / filename).write_text(json.dumps(value), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def inspect(self, has_module=lambda _: True):
        return installation_issues(self.root, has_module)

    def test_complete_fixture_passes_without_inference(self):
        self.assertEqual(self.inspect(), [])

    def test_missing_python_dependency_is_named(self):
        issues = self.inspect(lambda name: name != "tensorflow")
        self.assertEqual(issues, ["Python paketi eksik: tensorflow"])

    def test_missing_asset_and_corrupted_source_are_reported(self):
        (self.root / "frontend/dist/assets/app.js").unlink()
        with (self.root / "references/avatar_motions.json").open("a") as stream:
            stream.write(" ")
        issues = self.inspect()
        self.assertTrue(any("/assets/app.js" in issue for issue in issues))
        self.assertTrue(any("bütünlük" in issue for issue in issues))

    def test_invalid_entry_and_wrong_pdf_hash_fail(self):
        self.write_json(
            "references/lesson_entries.json",
            {"source_sha256": hashlib.sha256(b"fixture").hexdigest(), "lessons": {}},
        )
        (self.root / "references/meb_tid_2015.pdf").write_bytes(b"changed")
        self.assertTrue(any("Sözlük referansı" in issue for issue in self.inspect()))

    def test_invalid_utf8_frontend_is_an_issue_not_an_uncaught_exception(self):
        (self.root / "frontend/dist/index.html").write_bytes(b"\xff")
        self.assertTrue(any("başlangıç dosyası" in issue for issue in self.inspect()))
