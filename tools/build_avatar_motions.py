"""Build local avatar clips from training-only AUTSL/OpenHands numeric records.

No model fitting, test-split motion selection, source videos or recovered 3D depth.
"""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

from isaret_koprusu.infrastructure.datasets.numeric_pose import read_numeric_pose

ROOT = Path(__file__).resolve().parents[1]
JOINTS = [13, 14, 15, 16, *range(33, 75)]
STEPS = 64


def interpolate(values, known, count=STEPS):
    if not known.any():
        return np.zeros((count, *values.shape[1:]), np.float32)
    target = np.linspace(0, len(values) - 1, count)
    flat = values.reshape(len(values), -1)
    result = np.stack(
        [np.interp(target, np.flatnonzero(known), column[known]) for column in flat.T], axis=1
    )
    # A small symmetric filter reduces detector jitter without changing timing or direction.
    padded = np.pad(result, ((1, 1), (0, 0)), mode="edge")
    result = 0.2 * padded[:-2] + 0.6 * padded[1:-1] + 0.2 * padded[2:]
    return result.reshape(count, *values.shape[1:]).astype(np.float32)


def main():
    scope_path = ROOT / "data/research/scope.json"
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "data/research/manifest.json").read_text(encoding="utf-8"))
    records = {row["sample"]: row for row in manifest["records"] if row["split"] == "train"}
    cache = np.load(ROOT / "data/research/features.npz", allow_pickle=False)
    features = cache["X_train"].reshape(-1, 32, 75, 3)
    clips, provenance = {}, {}
    with zipfile.ZipFile(ROOT / "data/autsl/AUTSL.zip") as archive:
        for item in scope["classes"]:
            indices = np.flatnonzero((cache["y_train"] == item["index"]) & cache["valid_train"])

            def quality(index):
                value = features[index]
                coverage = [(value[:, start, 2] > 0).mean() for start in (33, 54)]
                body = float(value[:, 13:17, 2].mean())
                disagreement = []
                jitter = []
                for start, wrist in ((33, 15), (54, 16)):
                    valid = value[:, start, 2] > 0
                    if valid.sum() > 3:
                        disagreement.append(
                            float(
                                np.median(
                                    np.linalg.norm(
                                        value[valid, start, :2] - value[valid, wrist, :2], axis=1
                                    )
                                )
                            )
                        )
                        consecutive = valid[1:] & valid[:-1]
                        if consecutive.any():
                            jitter.append(
                                float(
                                    np.percentile(
                                        np.linalg.norm(
                                            np.diff(value[:, start : start + 21, :2], axis=0)[
                                                consecutive
                                            ],
                                            axis=2,
                                        ),
                                        90,
                                    )
                                )
                            )
                return (
                    2 * max(coverage) + min(coverage) + body - sum(disagreement) - 0.2 * sum(jitter)
                )

            chosen = max(indices, key=quality)
            sample = str(cache["id_train"][chosen])
            record = records[sample]
            if record["class"] != item["index"] or record["source_class"] != item["source_class"]:
                raise ValueError("Source class mapping mismatch")
            payload = archive.read(record["member"])
            if hashlib.sha256(payload).hexdigest() != record["sha256"]:
                raise ValueError("Source numeric record hash mismatch")
            xy, confidence = read_numeric_pose(payload)
            shoulders = (confidence[:, 11] > 0.5) & (confidence[:, 12] > 0.5)
            center = np.median((xy[shoulders, 11] + xy[shoulders, 12]) / 2, axis=0)
            scale = float(np.median(np.linalg.norm(xy[shoulders, 11] - xy[shoulders, 12], axis=1)))
            points = (xy - center) / scale
            motion = np.zeros((STEPS, 46, 2), np.float32)
            for target, joint in enumerate(JOINTS[:4]):
                motion[:, target] = interpolate(points[:, joint], confidence[:, joint] > 0.5)
            present = []
            for offset, start, wrist in ((4, 33, 15), (25, 54, 16)):
                valid = (confidence[:, start : start + 21] > 0).all(axis=1)
                present.append(bool(valid.any()))
                if valid.any():
                    motion[:, offset : offset + 21] = interpolate(
                        points[:, start : start + 21], valid
                    )
                else:
                    motion[:, offset : offset + 21] = motion[:, [2 if wrist == 15 else 3]]
            nose = points[confidence[:, 0] > 0.5, 0, 1]
            if not np.isfinite(motion).all() or np.abs(motion).max() > 6:
                raise ValueError(f"Avatar coordinates out of bounds: {item['id']}")
            clips[item["id"]] = {
                "id": item["id"],
                "duration_ms": 3200,
                "points": np.round(motion.astype(np.float64), 4).tolist(),
                "has_hands": present,
                "nose_height": round(float(np.clip(-np.median(nose), 0.35, 1.1)), 4),
                "source_sample": sample,
                "source_class": item["source_class"],
                "dimensions": 2,
                "verified": False,
            }
            provenance[item["id"]] = {**record, "selection_quality": round(quality(chosen), 5)}
    target = ROOT / "references/avatar_motions.json"
    document = {
        "version": 1,
        "coordinates": "shoulder-normalized-xy",
        "joint_order": JOINTS,
        "clips": clips,
    }
    target.write_text(
        json.dumps(document, separators=(",", ":"), ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    source = {
        "library_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "scope_sha256": hashlib.sha256(scope_path.read_bytes()).hexdigest(),
        "archive_sha256": scope["archive_sha256"],
        "selection_split": "train",
        "test_used": False,
        "selection": "Highest hand/body visibility with wrist agreement and detector-jitter penalties; no classifier scores",
        "depth": "Source contains x/y only. Avatar depth and orientation are approximate, not measured 3D motion.",
        "rights": "AUTSL academic/non-commercial research restrictions and citation requirements apply. No redistribution authorization inferred.",
        "dataset": "https://cvml.ankara.edu.tr/datasets/",
        "archive": "https://zenodo.org/records/6674324",
        "records": provenance,
    }
    (target.with_name("avatar_motion_sources.json")).write_text(
        json.dumps(source, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Built {len(clips)} distinct training-source avatar clips, {target.stat().st_size} bytes"
    )


if __name__ == "__main__":
    main()
