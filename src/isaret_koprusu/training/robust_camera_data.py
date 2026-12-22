"""Known words and signer-balanced outside examples from official TRAIN only."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from ..application.pose import prepare_pose
from ..infrastructure.datasets.numeric_pose import read_numeric_pose
from .research_data import file_hash, write_json


def prepare(root: Path):
    output = root / "data/camera_robust"
    output.mkdir(exist_ok=True)
    integrity = json.loads(
        (root / "data/research/cache_integrity.json").read_text(encoding="utf-8")
    )
    for filename, field in (
        ("features.npz", "features_sha256"),
        ("manifest.json", "manifest_sha256"),
        ("scope.json", "scope_sha256"),
    ):
        if file_hash(root / "data/research" / filename) != integrity[field]:
            raise ValueError("Kaynak özellik önbelleği değişmiş.")
    target = output / "train.npz"
    manifest_path = output / "manifest.json"
    if target.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            file_hash(target) == manifest["cache_sha256"]
            and manifest["source_integrity"] == integrity
        ):
            return target
        raise ValueError("Robust eğitim önbelleği veya kaynağı değişmiş.")
    scope = json.loads((root / "data/research/scope.json").read_text(encoding="utf-8"))
    known = {c["source_class"] for c in scope["classes"]}
    with (root / "data/autsl/train_labels.csv").open(encoding="utf-8-sig") as stream:
        labels = list(csv.reader(stream))
    groups = defaultdict(list)
    for sample, label in labels:
        if int(label) not in known:
            groups[(int(label), sample.split("_")[0])].append(sample)
    rng = np.random.default_rng(20261205)
    chosen = [
        (int(label), signer, str(rng.choice(sorted(samples))))
        for (label, signer), samples in sorted(groups.items())
    ]
    features, ids, people, records = [], [], [], []
    archive_path = root / "data/autsl/AUTSL.zip"
    if file_hash(archive_path) != scope["archive_sha256"]:
        raise ValueError("Kaynak arşiv özeti değişmiş.")
    with ZipFile(archive_path) as archive:
        for index, (label, signer, sample) in enumerate(chosen):
            member = f"train_poses/{sample}_color.pkl"
            info = archive.getinfo(member)
            if info.file_size > 8_000_000:
                raise ValueError("Sayısal kayıt boyutu geçersiz.")
            payload = archive.read(info)
            xy, confidence = read_numeric_pose(payload)
            value = prepare_pose(xy, confidence)
            features.append(value.features)
            ids.append(sample)
            people.append(signer)
            records.append(
                {"sample": sample, "signer": signer, "source_class": label, "member": member}
            )
            if (index + 1) % 1000 == 0:
                print("OUTSIDE_TRAIN", index + 1, len(chosen), flush=True)
    with np.load(root / "data/research/features.npz", allow_pickle=False) as cache:
        valid = cache["valid_train"] & (cache["y_train"] >= 0)
        positive = cache["X_train"][valid]
        x = np.concatenate([positive, np.stack(features)])
        y = np.concatenate([cache["y_train"][valid], np.full(len(features), 50, np.int32)])
        sample_ids = np.concatenate([cache["id_train"][valid], np.array(ids)])
        signers = np.concatenate([cache["signer_train"][valid], np.array(people)])
    np.savez_compressed(target, X=x, y=y, sample=sample_ids, signer=signers)
    write_json(
        manifest_path,
        {
            "source_integrity": integrity,
            "cache_sha256": file_hash(target),
            "training_split": "official train only",
            "test_used": False,
            "known_samples": len(positive),
            "outside_samples": len(features),
            "outside_selection": "one seeded sample per outside class per available training signer",
            "outside_records": records,
        },
    )
    return target


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parents[3])
