"""Offline release selection and artifact integrity without TensorFlow or devices."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from isaret_koprusu.application.pose import CONTRACT
from isaret_koprusu.domain.vocabulary import WORDS
from isaret_koprusu.infrastructure.recognition.bundle import (
    active_model_directory,
    read_model_bundle,
)
from isaret_koprusu.training.robust_finalize import choose_configuration, passes_gate


class ModelBundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def write(self, name="research", seeds=(42,)):
        directory = self.root / "models" / name
        directory.mkdir(parents=True, exist_ok=True)
        members = []
        for seed in seeds:
            filename = f"gru_{seed}.keras"
            payload = str(seed).encode()
            (directory / filename).write_bytes(payload)
            members.append({"model": filename, "model_sha256": hashlib.sha256(payload).hexdigest()})
        bundle = {
            "contract": CONTRACT,
            "input_shape": [32, 225],
            "classes": [{"id": identifier} for identifier in WORDS],
            **members[0],
            "policy": {"name": "C", "score": 0.7, "margin": 0.05, "min_hand_frames": 24},
        }
        if len(members) > 1:
            bundle["members"] = members
        (directory / "bundle.json").write_text(json.dumps(bundle), encoding="utf-8")
        return directory, bundle

    def test_single_and_three_seed_bundles_verify_every_weight(self):
        for seeds in ((42,), (42, 2026, 2209)):
            directory, _ = self.write(seeds=seeds)
            _, members = read_model_bundle(directory)
            self.assertEqual(len(members), len(seeds))
            (directory / members[-1]["model"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "özeti"):
                read_model_bundle(directory)

    def test_corrupt_preferred_bundle_never_silently_falls_back(self):
        self.write()
        directory, _ = self.write("camera_v3")
        (directory / "gru_42.keras").unlink()
        self.assertEqual(active_model_directory(self.root), directory)
        with self.assertRaises(OSError):
            read_model_bundle(directory)

    def test_uncommitted_final_directory_does_not_override_ready_runtime(self):
        directory, _ = self.write("camera_v3")
        (self.root / "models/camera_final").mkdir()
        self.assertEqual(active_model_directory(self.root), directory)

    def test_path_traversal_duplicate_members_and_invalid_policy_fail(self):
        for field in ("traversal", "duplicate", "nan", "class_order"):
            directory, bundle = self.write(seeds=(42, 2026, 2209))
            if field == "traversal":
                bundle["model"] = "../gru_42.keras"
                bundle["members"][0]["model"] = bundle["model"]
            elif field == "duplicate":
                bundle["members"][2] = bundle["members"][1]
            elif field == "nan":
                bundle["policy"]["score"] = float("nan")
            else:
                bundle["classes"].reverse()
            (directory / "bundle.json").write_text(json.dumps(bundle), encoding="utf-8")
            with self.subTest(case=field), self.assertRaises(ValueError):
                read_model_bundle(directory)


class FinalSelectionTests(unittest.TestCase):
    def test_outer_test_scores_cannot_choose_the_configuration(self):
        folds = [
            {
                "fold": n,
                "selected_from_inner_only": {"id": "gru" if n <= 3 else "lstm"},
                "inner_metrics": {"macro_f1": 0.7},
                "outer_metrics": {"macro_f1": 0 if n <= 3 else 1},
            }
            for n in range(1, 6)
        ]
        selected, counts = choose_configuration(folds)
        self.assertEqual(selected["id"], "gru")
        self.assertEqual(counts, {"gru": 3, "lstm": 2})
        for fold in folds:
            fold["outer_metrics"] = {"macro_f1": 999}
        self.assertEqual(choose_configuration(folds)[0], selected)

    def test_incomplete_cv_cannot_start_final_selection(self):
        with self.assertRaises(ValueError):
            choose_configuration([])

    def test_high_mean_accuracy_cannot_hide_a_bad_word_or_outside_gate(self):
        baseline = {
            "coverage": 0.85,
            "accuracy": 0.84,
            "outside_acceptance": 0.065,
            "macro_f1": 0.82,
            "min_class_correct_accept": 0.6,
        }
        metric = {**baseline, "accepted_accuracy": 0.99, "min_class_top1": 0.75}
        self.assertTrue(all(passes_gate(metric, baseline).values()))
        for change in (
            {"min_class_correct_accept": 0.59},
            {"outside_acceptance": 0.07},
            {"accepted_accuracy": 0.97},
        ):
            self.assertFalse(all(passes_gate({**metric, **change}, baseline).values()))
