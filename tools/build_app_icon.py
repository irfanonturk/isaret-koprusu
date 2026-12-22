"""Render the project's vector bridge mark into a multi-resolution Windows icon."""

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
<defs><linearGradient id="tile" x2="0.85" y2="1"><stop stop-color="#8873f5"/><stop offset="1" stop-color="#4936a6"/></linearGradient></defs>
<rect x="2" y="2" width="60" height="60" rx="17" fill="url(#tile)"/>
<rect x="2.5" y="2.5" width="59" height="59" rx="16.5" fill="none" stroke="#ffffff" stroke-opacity=".18"/>
<path d="M13 44V32M51 44V32M13 33C22 15 42 15 51 33M13 40H51M25 24V40M39 24V40" fill="none" stroke="#fbfaff" stroke-width="3.7" stroke-linecap="round" stroke-linejoin="round"/>
<circle cx="51" cy="33" r="3.3" fill="#a5f4d4"/>
</svg>
"""


def main():
    size, scale = 1024, 16
    image = Image.new("RGBA", (size, size))
    pixels = image.load()
    top, bottom = (136, 115, 245), (73, 54, 166)
    for y in range(size):
        for x in range(size):
            mix = min(1, (0.24 * x + 0.76 * y) / size)
            pixels[x, y] = tuple(round(a + (b - a) * mix) for a, b in zip(top, bottom)) + (255,)
    mask = Image.new("L", image.size)
    ImageDraw.Draw(mask).rounded_rectangle((32, 32, 992, 992), radius=272, fill=255)
    image.putalpha(mask)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((40, 40, 984, 984), radius=264, outline=(255, 255, 255, 46), width=12)

    def path(points):
        points = [(round(x * scale), round(y * scale)) for x, y in points]
        width = round(3.7 * scale)
        draw.line(points, fill=(251, 250, 255), width=width, joint="curve")
        radius = width / 2
        for x, y in (points[0], points[-1]):
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(251, 250, 255))

    path([(13, 44), (13, 32)])
    path([(51, 44), (51, 32)])
    curve = []
    for i in range(101):
        t = i / 100
        curve.append(
            (
                (1 - t) ** 3 * 13
                + 3 * (1 - t) ** 2 * t * 22
                + 3 * (1 - t) * t * t * 42
                + t**3 * 51,
                (1 - t) ** 3 * 33
                + 3 * (1 - t) ** 2 * t * 15
                + 3 * (1 - t) * t * t * 15
                + t**3 * 33,
            )
        )
    path(curve)
    path([(13, 40), (51, 40)])
    path([(25, 24), (25, 40)])
    path([(39, 24), (39, 40)])
    draw.ellipse(tuple(round(v * scale) for v in (47.7, 29.7, 54.3, 36.3)), fill=(165, 244, 212))
    assets = ROOT / "assets"
    assets.mkdir(exist_ok=True)
    image.resize((256, 256), Image.Resampling.LANCZOS).save(
        assets / "isaret-koprusu.ico", sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)]
    )
    image.resize((256, 256), Image.Resampling.LANCZOS).save(assets / "isaret-koprusu.png")
    (ROOT / "frontend/public/favicon.svg").write_text(SVG, encoding="utf-8")
    print("Vector mark, preview and seven-resolution desktop icon ready")


if __name__ == "__main__":
    main()
