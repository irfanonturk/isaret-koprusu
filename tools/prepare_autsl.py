"""Build a manifest from authorized AUTSL RGB videos and official CSV labels."""

import argparse
import csv
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--classes", required=True, type=Path, help="ClassId,TR sütunları olan resmî CSV"
    )
    parser.add_argument("--select", nargs="+", required=True, help="Seçilecek sınıf ID değerleri")
    parser.add_argument("--output", type=Path, default=Path("data/manifest.csv"))
    for split in ("train", "val", "test"):
        parser.add_argument(f"--{split}-videos", required=True, type=Path)
        parser.add_argument(f"--{split}-labels", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Çıktı zaten var; başka bir --output seç.")
    with args.classes.open(encoding="utf-8-sig", newline="") as handle:
        classes = {row["ClassId"].strip(): row["TR"].strip() for row in csv.DictReader(handle)}
    selected = set(args.select)
    if not 2 <= len(selected) <= 30 or not selected.issubset(classes):
        parser.error("Resmî sınıflardan 2–30 farklı ID seçilmeli.")
    if len({classes[k] for k in selected}) != len(selected):
        parser.error("Seçilen etiket adları benzersiz olmalı.")
    rows = []
    for split in ("train", "val", "test"):
        video_root = getattr(args, f"{split}_videos")
        if not video_root.is_dir():
            parser.error(f"Video klasörü yok: {video_root}")
        index = {}
        for video in video_root.rglob("*_color.mp4"):
            if video.name in index:
                parser.error(f"Aynı video adı birden fazla yerde: {video.name}")
            index[video.name] = video.resolve()
        with getattr(args, f"{split}_labels").open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.reader(handle):
                if len(row) != 2:
                    parser.error(f"{split}: etiket satırı iki alan içermeli.")
                sample, label = (value.strip() for value in row)
                if label not in selected:
                    continue
                name = sample + "_color.mp4"
                if name not in index:
                    parser.error(f"{split}: eksik video {name}")
                rows.append(
                    {
                        "path": os.path.relpath(index[name], args.output.parent.resolve()),
                        "label": classes[label],
                        "signer": sample.split("_")[0],
                        "split": split,
                    }
                )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Validate before persisting a final manifest, with the existing project validator.
    temp = args.output.with_suffix(".tmp.csv")
    if temp.exists():
        parser.error("Geçici çıktı zaten mevcut.")
    try:
        with temp.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["path", "label", "signer", "split"])
            writer.writeheader()
            writer.writerows(rows)
        from check_manifest import validate

        errors, count = validate(temp)
        if errors:
            parser.error("\n".join(errors))
        temp.replace(args.output)
        print(f"{count} video: {args.output}")
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
