import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline import load_data
from tid.features import DIM, STEPS, VERSION, quality, resample
from tid.model import Recognizer
from tools.check_manifest import validate


class FeatureTests(unittest.TestCase):
    def test_time_resampling_preserves_endpoints(self):
        x = np.stack([np.zeros(DIM), np.ones(DIM) * 2, np.ones(DIM) * 10])
        y = resample(x, [0, 2, 10], steps=11)
        np.testing.assert_allclose(y[:, 0], np.arange(11))
        self.assertEqual(y.shape, (11, DIM))

    def test_invalid_sequence_rejected(self):
        for x, times in [
            (np.zeros((2, DIM)), [0, 0]),
            (np.zeros((2, DIM - 1)), [0, 1]),
            (np.full((2, DIM), np.nan), [0, 1]),
        ]:
            with self.assertRaises(ValueError):
                resample(x, times)

    def test_quality_requires_hands_and_shoulders(self):
        x = np.zeros((10, DIM))
        x[:, -3] = 1
        self.assertEqual(quality(x), 0)
        x[:5, -1] = 1
        self.assertEqual(quality(x), 0.5)

    def test_metadata_contract_fails_before_loading_weights(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "metadata.json").write_text(json.dumps({"features": "wrong"}))
            with self.assertRaises(ValueError):
                Recognizer(d)

    def test_feature_split_leakage_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "fixture.npz")
            np.savez(
                p,
                x=np.zeros((6, STEPS, DIM)),
                labels=["a", "b"] * 3,
                splits=["train"] * 2 + ["val"] * 2 + ["test"] * 2,
                signers=["s1"] * 2 + ["s2"] * 2 + ["s3"] * 2,
                hashes=list("123456"),
                version=VERSION,
            )
            self.assertEqual(len(load_data(p)[0]), 6)
            np.savez(
                p,
                x=np.zeros((6, STEPS, DIM)),
                labels=["a", "b"] * 3,
                splits=["train"] * 2 + ["val"] * 2 + ["test"] * 2,
                signers=["s1"] * 4 + ["s3"] * 2,
                hashes=list("123456"),
                version=VERSION,
            )
            with self.assertRaisesRegex(ValueError, "sızıntısı"):
                load_data(p)

    def test_manifest_signer_leakage(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("a", "b", "c"):
                Path(d, name).touch()
            p = Path(d, "manifest.csv")
            p.write_text(
                "path,label,signer,split\na,k,s1,train\nb,k,s1,val\nc,k,s3,test\n", encoding="utf-8"
            )
            errors, _ = validate(p)
            self.assertTrue(any("sızıntısı" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
