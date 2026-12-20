#!/usr/bin/env python3
"""Generate a small deterministic synthetic handwriting dataset + manifest.

Only project-generated calligraphic line images are created (no real or
private handwriting). Images and the manifest stay under an ignored local
directory such as ``datasets/handwriting``. Splits use disjoint phrase sets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw, ImageFont
import numpy as np

FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/urw-base35/Z003-MediumItalic.otf",
    "/usr/share/fonts/truetype/freefont/FreeSerifItalic.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
]

TRAIN_TEXTS = [
    "Hello world",
    "Invoice 1234",
    "Total 68.50",
    "Paid in full",
    "Thank you",
    "Note 42",
    "Receipt 2081",
    "Amount due 95.00",
    "Customer copy",
    "Date 12 June",
    "Balance 17.25",
    "Item apples",
    "Tax 4.20",
    "Order 9032",
    "Please pay",
    "Cash payment",
]
VALIDATION_TEXTS = [
    "Hello Invoice",
    "Total paid 42",
    "Thank you 2081",
    "Note due 95",
    "Item 12 apples",
    "Date 17 June",
]
TEST_TEXTS = [
    "Hello Receipt",
    "Invoice 42.20",
    "Total world 9032",
    "Paid in June",
    "Thank you 4.20",
    "Cash 1234",
]


def _font(size: int = 84):
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _render_line(text: str, *, seed: int, index: int) -> Image.Image:
    rng = random.Random(seed * 1000 + index)
    width = 900 + rng.randint(-40, 80)
    height = 150
    image = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(image)
    x = 24 + rng.randint(0, 14)
    y = 22 + rng.randint(0, 10)
    font_size = 78 + rng.randint(0, 8)
    draw.text((x, y), text, font=_font(font_size), fill=0)
    amplitude = 5 + rng.randint(0, 6)
    wavelength = 32.0 + rng.random() * 20.0
    arr = np.array(image)
    out = np.full_like(arr, 255)
    for col in range(arr.shape[1]):
        dy = int(round(amplitude * np.sin(col / wavelength + rng.random() * 0.0)))
        out[:, col] = np.roll(arr[:, col], dy)
    return Image.fromarray(out).convert("RGB")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("../datasets/handwriting"))
    parser.add_argument("--seed", type=int, default=20261220)
    args = parser.parse_args()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for split, texts in (
        ("train", TRAIN_TEXTS),
        ("validation", VALIDATION_TEXTS),
        ("test", TEST_TEXTS),
    ):
        split_dir = output_dir / "images" / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for index, text in enumerate(texts, start=1):
            record_id = f"{split}-{index:03d}"
            relative = Path("images") / split / f"{record_id}.png"
            image = _render_line(text, seed=args.seed, index=len(records) + 1)
            image.save(output_dir / relative)
            records.append(
                {
                    "id": record_id,
                    "image": relative.as_posix(),
                    "text": text,
                    "split": split,
                }
            )
    manifest = {
        "schema_version": 1,
        "name": "synthetic-calligraphic-handwriting-lines",
        "version": "1.0.0",
        "task": "handwriting_recognition",
        "license": "Project-generated synthetic data; no real handwriting",
        "consent": "not_applicable_synthetic_generated",
        "provenance": {
            "source": "project_generated_synthetic",
            "generator": "scripts/generate_handwriting_dataset.py",
            "generator_version": "1.0.0",
            "seed": args.seed,
            "fixture": "italic/calligraphic system font with deterministic wavy baseline",
            "split_policy": "disjoint phrase lists per split",
        },
        "records": records,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(records)} records to {manifest_path}")
    print(f"Manifest SHA-256: {hashlib.sha256(manifest_path.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
