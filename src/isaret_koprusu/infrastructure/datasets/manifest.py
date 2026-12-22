"""Validate real video manifests before feature extraction; stdlib only."""

import argparse
import csv
from pathlib import Path


def validate(manifest):
    errors, seen, people = [], set(), {}
    classes = {split: set() for split in ("train", "val", "test")}
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"path", "label", "signer", "split"}
        if not required.issubset(reader.fieldnames or []):
            return ["Gerekli sütunlar: path,label,signer,split"], 0
        rows = list(reader)
    if not rows:
        return ["Manifest boş; gerçek veri eklenmeli."], 0
    for line, row in enumerate(rows, 2):
        if any(not (row.get(key) or "").strip() for key in required):
            errors.append(f"Satır {line}: boş alan var.")
            continue
        split, signer, label = (row[key].strip() for key in ("split", "signer", "label"))
        if split not in classes:
            errors.append(f"Satır {line}: geçersiz split {split!r}.")
            continue
        video = (manifest.parent / row["path"].strip()).resolve()
        if video in seen:
            errors.append(f"Satır {line}: video yolu tekrarlanmış.")
        seen.add(video)
        if not video.is_file():
            errors.append(f"Satır {line}: video dosyası bulunamadı.")
        people.setdefault(signer, set()).add(split)
        classes[split].add(label)
    for signer, splits in people.items():
        if len(splits) > 1:
            errors.append(f"Kişi sızıntısı: {signer}, {sorted(splits)}.")
    all_labels = set().union(*classes.values())
    for split, labels in classes.items():
        if not labels:
            errors.append(f"{split} bölümü boş.")
        missing = all_labels - labels
        if missing:
            errors.append(f"{split} içinde eksik sınıflar: {sorted(missing)}.")
    return errors, len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        errors, count = validate(args.manifest)
    except (OSError, UnicodeError, csv.Error) as exc:
        parser.exit(2, f"Manifest okunamadı: {exc}\n")
    if errors:
        for error in errors:
            print(f"HATA: {error}")
        return 1
    print(f"Geçerli: {count} örnek; kişi ve yol sızıntısı bulunmadı.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
