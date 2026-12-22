"""Source asset boundary and complete avatar vocabulary, without ML or hardware."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from isaret_koprusu.domain.vocabulary import PHRASES, WORDS, find_phrase
from isaret_koprusu.infrastructure.avatar.motions import LocalAvatarMotions


class AvatarMotionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "avatar_motions.json"

    def tearDown(self):
        self.directory.cleanup()

    def write(self, malformed=False):
        clips = {
            key: {
                "id": key,
                "dimensions": 2,
                "nose_height": 0.6,
                "has_hands": [True, True],
                "points": [[[0, 0]] * 46] * 64,
            }
            for key in WORDS
        }
        if malformed:
            clips["ben"]["points"] = [[[float("inf"), 0]] * 46] * 64
        self.path.write_text(json.dumps({"version": 1, "clips": clips}), encoding="utf-8")
        self.path.with_name("avatar_motion_sources.json").write_text(
            json.dumps({"library_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest()}),
            encoding="utf-8",
        )

    def test_all_fifty_words_and_four_previous_expressions_have_unambiguous_aliases(self):
        self.assertEqual(len(PHRASES), 54)
        self.assertEqual({p.id for p in PHRASES if p.motion.startswith("tid_")}, set(WORDS))
        for identifier, word in WORDS.items():
            with self.subTest(word=word):
                self.assertEqual(find_phrase(word).id, identifier)
                self.assertFalse(find_phrase(word).verified)
        aliases = [alias for phrase in PHRASES for alias in phrase.aliases]
        self.assertEqual(len(aliases), len(set(aliases)))
        self.assertEqual(find_phrase("abi").id, "agabey")
        self.assertEqual(find_phrase("teşekkür ederim").id, "tesekkur")
        self.assertIsNone(find_phrase("bugün her şeyi konuşalım"))

    def test_verified_numeric_asset_can_be_reused(self):
        self.write()
        library = LocalAvatarMotions(self.path)
        self.assertEqual(library.get("ben")["id"], "ben")
        self.assertEqual(len(library.get("yok")["points"]), 64)

    def test_changed_asset_is_rejected_before_returning_motion(self):
        self.write()
        self.path.write_text(self.path.read_text() + " ", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "bütünlük"):
            LocalAvatarMotions(self.path).get("ben")

    def test_nonfinite_source_coordinates_are_rejected(self):
        self.write(malformed=True)
        with self.assertRaisesRegex(RuntimeError, "nokta"):
            LocalAvatarMotions(self.path).get("ben")

    def test_missing_file_and_unknown_word_do_not_return_generic_motion(self):
        library = LocalAvatarMotions(self.path)
        with self.assertRaises(RuntimeError):
            library.get("ben")
        with self.assertRaises(ValueError):
            library.get("../model")

    def test_missing_source_manifest_returns_actionable_error(self):
        self.write()
        self.path.with_name("avatar_motion_sources.json").unlink()
        with self.assertRaisesRegex(RuntimeError, "kaynak dosyası"):
            LocalAvatarMotions(self.path).get("ben")
