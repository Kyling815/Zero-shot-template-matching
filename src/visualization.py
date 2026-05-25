from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont

from .detector import Detection


COLORS = [
    "#e11d48",
    "#2563eb",
    "#16a34a",
    "#ca8a04",
    "#9333ea",
    "#0891b2",
]


def draw_detections(image: Image.Image, detections: Iterable[Detection]) -> Image.Image:
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    font = ImageFont.load_default()

    # Grouping by pattern lets batch mode use a stable color per uploaded query,
    # making it easier to see whether each pattern is being detected.
    by_pattern: dict[str, list[Detection]] = defaultdict(list)
    for det in detections:
        by_pattern[det.pattern_id].append(det)

    for pattern_index, (pattern_id, items) in enumerate(sorted(by_pattern.items())):
        color = COLORS[pattern_index % len(COLORS)]
        for rank, det in enumerate(items, start=1):
            x0, y0 = det.x, det.y
            x1, y1 = det.x + det.w, det.y + det.h
            # Draw a few outlines instead of a filled box so thin schematic
            # details stay visible under the annotation.
            for offset in range(3):
                draw.rectangle((x0 - offset, y0 - offset, x1 + offset, y1 + offset), outline=color)
            label = f"{pattern_id}:{rank} {det.confidence:.2f}"
            text_box = draw.textbbox((x0, y0), label, font=font)
            text_w = text_box[2] - text_box[0]
            text_h = text_box[3] - text_box[1]
            label_y = max(0, y0 - text_h - 5)
            draw.rectangle((x0, label_y, x0 + text_w + 6, label_y + text_h + 4), fill=color)
            draw.text((x0 + 3, label_y + 2), label, fill="white", font=font)

    return output
