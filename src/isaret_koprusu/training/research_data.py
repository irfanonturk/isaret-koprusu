"""Freeze the 50-class scope, official signer splits and numeric feature cache."""

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from ..application.pose import CONTRACT, prepare_pose
from ..domain.learning import LESSONS
from ..domain.vocabulary import WORDS
from ..infrastructure.datasets.numeric_pose import read_numeric_pose


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    temp.replace(path)


def prepare(root: Path):
    data = root / "data/autsl"
    cache = root / "data/research"
    cache.mkdir(parents=True, exist_ok=True)
    provenance = json.loads((data / "sources.json").read_text(encoding="utf-8"))
    source = next(x for x in provenance["sources"] if x["file"] == "AUTSL.zip")
    if file_hash(data / "AUTSL.zip") != source["sha256"]:
        raise ValueError("Veri arşivi indirme kaydından farklı.")
    with (data / "SignList_ClassId_TR_EN.csv").open(encoding="utf-8-sig") as stream:
        labels = {row["TR"]: int(row["ClassId"]) for row in csv.DictReader(stream)}
    ids = {labels[word]: i for i, word in enumerate(WORDS)}
    scope = {
        "contract": CONTRACT,
        "source_revision": provenance["source_revision"],
        "archive_sha256": source["sha256"],
        "selection": "Fixed everyday communication vocabulary before any model fitting or test predictions. No performance-based class replacement.",
        "classes": [
            {
                "index": i,
                "id": word,
                "word": display,
                "source_class": labels[word],
                "reference_page": next(lesson.pdf_page for lesson in LESSONS if lesson.id == word),
            }
            for i, (word, display) in enumerate(WORDS.items())
        ],
    }
    scope_path = cache / "scope.json"
    if scope_path.exists() and json.loads(scope_path.read_text(encoding="utf-8")) != scope:
        raise ValueError("Kilitli kelime kapsamı değiştirilemez; ayrı deney sürümü gerekir.")
    write_json(scope_path, scope)
    split_rows = {}
    people = {}
    for split, expected in (("train", 28142), ("validation", 4418), ("test", 3742)):
        with (data / f"{split}_labels.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.reader(stream))
        assert len(rows) == expected and len({row[0] for row in rows}) == expected
        assert all(re.fullmatch(r"signer\d+_sample\d+", row[0]) for row in rows)
        assert {int(row[1]) for row in rows} == set(range(226))
        split_rows[split] = rows
        people[split] = sorted({row[0].split("_")[0] for row in rows})
    assert [len(people[s]) for s in ("train", "validation", "test")] == [31, 6, 6]
    assert all(
        not (set(people[a]) & set(people[b]))
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))
    )
    arrays, records, stats = {}, [], {}
    technical_ids = sorted(row[0] for row in split_rows["validation"] if int(row[1]) in ids)[:5]
    with ZipFile(data / "AUTSL.zip") as archive:
        for split, folder in (
            ("train", "train_poses"),
            ("validation", "val_poses"),
            ("test", "test_poses"),
        ):
            samples = [row for row in split_rows[split] if split != "train" or int(row[1]) in ids]
            x = np.zeros((len(samples), 32, 225), np.float32)
            y = np.array([ids.get(int(row[1]), -1) for row in samples], np.int32)
            valid = np.zeros(len(samples), bool)
            detected = np.zeros(len(samples), np.int32)
            sample_ids = np.array([row[0] for row in samples])
            for i, (sample, source_id) in enumerate(samples):
                member = f"{folder}/{sample}_color.pkl"
                record = {
                    "split": split,
                    "sample": sample,
                    "signer": sample.split("_")[0],
                    "source_class": int(source_id),
                    "class": int(y[i]),
                    "member": member,
                }
                try:
                    info = archive.getinfo(member)
                    if info.file_size > 8_000_000:
                        raise ValueError("Nokta dosyası boyut sınırını aşıyor.")
                    payload = archive.read(info)  # ZIP checks CRC before returning bytes.
                    record["sha256"] = hashlib.sha256(payload).hexdigest()
                    points, confidence = read_numeric_pose(payload)
                    prepared = prepare_pose(points, confidence)
                    x[i], detected[i], valid[i] = prepared.features, prepared.detected_frames, True
                    record.update(
                        frames=len(points), detected_frames=prepared.detected_frames, valid=True
                    )
                except (ValueError, KeyError) as exc:
                    record.update(valid=False, reason=str(exc))
                records.append(record)
                if (i + 1) % 1000 == 0:
                    print(f"PREPARE {split} {i + 1}/{len(samples)}", flush=True)
            for key, value in {
                "X": x,
                "y": y,
                "valid": valid,
                "detected": detected,
                "id": sample_ids,
                "signer": np.array([s.split("_")[0] for s in sample_ids]),
            }.items():
                arrays[f"{key}_{split}"] = value
            arrays[f"technical_{split}"] = np.isin(sample_ids, technical_ids)
            stats[split] = {
                "source_records": len(split_rows[split]),
                "cached_records": len(samples),
                "selected_records": int((y >= 0).sum()),
                "outside_records": int((y < 0).sum()),
                "valid": int(valid.sum()),
                "invalid": int((~valid).sum()),
                "class_counts": dict(
                    sorted(Counter(int(source_id) for _, source_id in samples).items())
                ),
            }
            assert all(
                sum(int(source_id) == wanted for _, source_id in samples) > 0 for wanted in ids
            )
    target = cache / "features.npz"
    np.savez_compressed(target, **arrays)
    manifest = {
        "scope_sha256": file_hash(scope_path),
        "contract": CONTRACT,
        "official_signers": people,
        "statistics": stats,
        "technical_validation_ids": technical_ids,
        "invalid_protocol": "Exclude invalid training records; retain invalid validation/test records as common-input rejection. Technical validation fixtures are held out from validation fitting and threshold selection.",
        "records": records,
    }
    write_json(cache / "manifest.json", manifest)
    write_json(
        cache / "cache_integrity.json",
        {
            "features_sha256": file_hash(target),
            "manifest_sha256": file_hash(cache / "manifest.json"),
            "scope_sha256": file_hash(scope_path),
        },
    )
    print(json.dumps(stats, ensure_ascii=False), flush=True)
    print("FEATURE_CACHE_READY", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    prepare(parser.parse_args().root)
