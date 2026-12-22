"""Separate original PDF illustrations and movement text for local study cards."""

import hashlib
import json
import re
import sys
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def clean_text(value):
    value = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", value or "")
    return " ".join(value.split())


def main():
    from isaret_koprusu.domain.learning import LESSONS

    source = ROOT / "references/meb_tid_2015.pdf"
    crops = json.loads((ROOT / "references/lesson_crops.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != crops["source_sha256"]:
        raise ValueError("Source PDF does not match the verified entry rectangles")
    entries = {}
    with pdfplumber.open(source) as document:
        for lesson in LESSONS:
            page = document.pages[lesson.pdf_page - 1]
            box = crops["lessons"][lesson.id]
            bounds = (
                box[0] * page.width,
                box[1] * page.height,
                box[2] * page.width,
                box[3] * page.height,
            )
            entry = page.crop(bounds)
            photos = [im for im in entry.images if im["width"] > 65 and im["height"] > 80]
            rows = sorted({round(im["top"]) for im in photos})
            labels = [w for w in entry.extract_words() if re.fullmatch(r"[123]\.", w["text"])]
            panels = []
            for top in rows:
                row_photos = [im for im in photos if abs(im["top"] - top) < 3]
                row_labels = sorted(
                    [w for w in labels if 0 < top - w["top"] < 25], key=lambda w: w["x0"]
                )
                bottom = max(im["bottom"] for im in row_photos)
                illustrations = [
                    im for im in entry.images if im["top"] >= top - 3 and im["top"] < bottom
                ]
                image_box = (
                    max(bounds[0], min(im["x0"] for im in illustrations) - 2),
                    min(im["top"] for im in illustrations) - 1,
                    min(bounds[2], max(im["x1"] for im in illustrations) + 2),
                    max(im["bottom"] for im in illustrations) + 1,
                )
                next_header = min(
                    [
                        r["top"]
                        for r in entry.rects
                        if r["width"] > 80 and 8 < r["height"] < 25 and r["top"] > bottom
                    ]
                    or [bounds[3]]
                )
                notes = []
                columns = len(row_labels) or 1
                for column in range(columns):
                    x0 = bounds[0] + (bounds[2] - bounds[0]) * column / columns
                    x1 = bounds[0] + (bounds[2] - bounds[0]) * (column + 1) / columns
                    description = clean_text(
                        page.crop((x0, image_box[3], x1, next_header - 0.5)).extract_text()
                    )
                    if not description:
                        raise ValueError(f"Description missing: {lesson.id}/{column}")
                    notes.append(
                        {
                            "label": f"{row_labels[column]['text']} işaret"
                            if row_labels
                            else "İşaretin gösterimi",
                            "description": description,
                        }
                    )
                panels.append(
                    {
                        "label": " / ".join(note["label"] for note in notes),
                        "crop": [
                            round(image_box[0] / page.width, 8),
                            round(image_box[1] / page.height, 8),
                            round(image_box[2] / page.width, 8),
                            round(image_box[3] / page.height, 8),
                        ],
                        "native_width": round(image_box[2] - image_box[0]),
                        "notes": notes,
                    }
                )
            entries[lesson.id] = {"title": lesson.word, "panels": panels}
    payload = {
        "source_sha256": digest,
        "origin": "Original PDF illustrations and extracted movement descriptions; no generated imagery",
        "lessons": entries,
    }
    (ROOT / "references/lesson_entries.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"{len(entries)} study cards, {sum(len(e['panels']) for e in entries.values())} illustration panels"
    )


if __name__ == "__main__":
    main()
