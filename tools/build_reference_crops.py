"""Locate MEB dictionary entry rectangles; run with the PDF tooling environment."""

import hashlib
import json
import sys
from pathlib import Path

import pdfplumber
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    from isaret_koprusu.domain.learning import LESSONS
    from isaret_koprusu.domain.vocabulary import normalize_text

    source = ROOT / "references/meb_tid_2015.pdf"
    out = ROOT / "work/reference_crop_qa"
    out.mkdir(parents=True, exist_ok=True)
    result, images = {}, []
    with pdfplumber.open(source) as document:
        for lesson in LESSONS:
            page = document.pages[lesson.pdf_page - 1]
            headers = [
                r
                for r in page.rects
                if r["width"] > 80
                and 8 < r["height"] < 25
                and r.get("non_stroking_color")
                and len(r["non_stroking_color"]) == 3
                and r["non_stroking_color"][0] < 0.1
                and r["non_stroking_color"][2] > 0.8
            ]
            matches = [
                r
                for r in headers
                if normalize_text(
                    page.crop((r["x0"], r["top"] - 0.5, r["x1"], r["bottom"] + 0.5)).extract_text()
                    or ""
                ).replace(" ", "")
                == normalize_text(lesson.reference_heading).replace(" ", "")
            ]
            if not matches:
                raise ValueError(f"Entry header not found: {lesson.id}")
            header = dict(matches[0])
            header.update(
                x0=min(r["x0"] for r in matches),
                x1=max(r["x1"] for r in matches),
                top=min(r["top"] for r in matches),
                bottom=max(r["bottom"] for r in matches),
            )
            if any(
                r not in matches
                and header["x0"] <= (r["x0"] + r["x1"]) / 2 <= header["x1"]
                and header["top"] <= r["top"] < header["bottom"]
                for r in headers
            ):
                header = matches[0]
            next_top = min(
                [
                    r["top"]
                    for r in headers
                    if min(r["x1"], header["x1"]) - max(r["x0"], header["x0"]) > 20
                    and r["top"] > header["bottom"]
                ]
                or [page.height - 50]
            )
            lines = [
                line
                for line in page.lines
                if line["x0"] >= header["x0"] - 2
                and line["x1"] <= header["x1"] + 2
                and line["top"] >= header["bottom"]
                and line["bottom"] < next_top - 2
            ]
            if not lines:
                raise ValueError(f"Entry bottom border not found: {lesson.id}")
            bottom = max(line["bottom"] for line in lines)
            bounds = (
                max(0, header["x0"] - 1),
                max(0, header["top"] - 1),
                min(page.width, header["x1"] + 1),
                min(page.height, bottom + 1),
            )
            result[lesson.id] = [
                round(bounds[0] / page.width, 8),
                round(bounds[1] / page.height, 8),
                round(bounds[2] / page.width, 8),
                round(bounds[3] / page.height, 8),
            ]
            image = page.crop(bounds).to_image(resolution=135).original.convert("RGB")
            image.save(out / f"{lesson.id}.png")
            images.append((lesson.word, image))
    payload = {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "origin": "top-left, fractions of full PDF page",
        "lessons": result,
    }
    (ROOT / "references/lesson_crops.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 17)
    for start in range(0, len(images), 16):
        sheet = Image.new("RGB", (960, 1360), "#eceef3")
        draw = ImageDraw.Draw(sheet)
        for j, (name, image) in enumerate(images[start : start + 16]):
            x, y = (j % 4) * 240, (j // 4) * 340
            draw.text((x + 12, y + 6), name, fill="#26304a", font=font)
            tile = ImageOps.contain(image, (222, 300))
            sheet.paste(tile, (x + 9, y + 32))
        sheet.save(out / f"contact_{start // 16 + 1}.png")
    print(f"{len(result)} source entry crops generated")


if __name__ == "__main__":
    main()
