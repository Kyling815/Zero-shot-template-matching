from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


# The synthetic symbols are intentionally simple and repeatable. They give
# reviewers a known baseline without requiring private assessment images.
def draw_valve(draw: ImageDraw.ImageDraw, x: int, y: int, scale: float = 1.0) -> None:
    s = scale
    pts = [
        (x, y + int(18 * s)),
        (x + int(34 * s), y),
        (x + int(34 * s), y + int(36 * s)),
    ]
    draw.polygon(pts, outline="black", fill=None)
    pts = [
        (x + int(68 * s), y + int(18 * s)),
        (x + int(34 * s), y),
        (x + int(34 * s), y + int(36 * s)),
    ]
    draw.polygon(pts, outline="black", fill=None)
    draw.line((x + int(34 * s), y - int(12 * s), x + int(34 * s), y), fill="black", width=2)
    draw.rectangle((x + int(24 * s), y - int(22 * s), x + int(44 * s), y - int(12 * s)), outline="black", width=2)


def draw_diamond(draw: ImageDraw.ImageDraw, x: int, y: int, scale: float = 1.0) -> None:
    s = scale
    pts = [
        (x + int(28 * s), y),
        (x + int(56 * s), y + int(28 * s)),
        (x + int(28 * s), y + int(56 * s)),
        (x, y + int(28 * s)),
    ]
    draw.polygon(pts, outline="black")
    draw.line((x + int(12 * s), y + int(28 * s), x + int(44 * s), y + int(28 * s)), fill="black", width=2)
    draw.line((x + int(28 * s), y + int(12 * s), x + int(28 * s), y + int(44 * s)), fill="black", width=2)


def draw_bolt(draw: ImageDraw.ImageDraw, x: int, y: int, scale: float = 1.0) -> None:
    s = scale
    pts = [
        (x + int(22 * s), y),
        (x + int(52 * s), y),
        (x + int(62 * s), y + int(24 * s)),
        (x + int(52 * s), y + int(48 * s)),
        (x + int(22 * s), y + int(48 * s)),
        (x + int(12 * s), y + int(24 * s)),
    ]
    draw.polygon(pts, outline="black")
    draw.ellipse((x + int(28 * s), y + int(16 * s), x + int(46 * s), y + int(34 * s)), outline="black", width=2)


def save_pattern(name: str, drawer) -> None:
    # Pattern crops include surrounding whitespace like real user screenshots;
    # detector preprocessing is expected to crop that away before matching.
    image = Image.new("RGB", (110, 90), "white")
    draw = ImageDraw.Draw(image)
    drawer(draw, 20, 35)
    image.save(EXAMPLES / name)


def main() -> None:
    EXAMPLES.mkdir(exist_ok=True)
    drawing = Image.new("RGB", (900, 620), "white")
    draw = ImageDraw.Draw(drawing)

    # The grid and border create realistic technical-drawing distractors so the
    # detector is tested against false-positive line geometry, not blank paper.
    for x in range(60, 850, 120):
        draw.line((x, 40, x, 580), fill=(210, 210, 210), width=1)
    for y in range(60, 580, 90):
        draw.line((40, y, 860, y), fill=(210, 210, 210), width=1)
    draw.rectangle((30, 30, 870, 590), outline="black", width=2)

    # Repeated symbols at varied scales exercise the multi-scale search path.
    for x, y, scale in [(90, 120, 1.0), (420, 100, 0.85), (650, 310, 1.15)]:
        draw_valve(draw, x, y, scale)
    for x, y, scale in [(220, 410, 1.0), (520, 435, 0.9), (740, 120, 1.1)]:
        draw_diamond(draw, x, y, scale)
    for x, y, scale in [(120, 300, 1.0), (360, 290, 1.2), (710, 455, 0.85)]:
        draw_bolt(draw, x, y, scale)

    draw.text((55, 555), "DEMO BOM DRAWING - SYNTHETIC ZERO-SHOT TEST", fill="black")
    drawing.save(EXAMPLES / "drawing_demo.png")
    save_pattern("pattern_valve.png", draw_valve)
    save_pattern("pattern_diamond.png", draw_diamond)
    save_pattern("pattern_bolt.png", draw_bolt)


if __name__ == "__main__":
    main()
