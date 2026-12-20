"""Measure handwriting/mixed OCR latency and error on synthetic fixtures only.

No real handwriting or private samples are used. Fixtures are generated locally
with an italic/calligraphic system font and deterministic wavy distortion. The
reported CER/WER are for this small synthetic fixture set only and must not be
interpreted as universal handwriting accuracy.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw, ImageFont

from app.services.handwriting import MixedOcrEngine, TrOcrEngine

FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/urw-base35/Z003-MediumItalic.otf",
    "/usr/share/fonts/truetype/freefont/FreeSerifItalic.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
]

FIXTURE_TEXT = [
    "Hello world",
    "Invoice 1234",
    "Total 65.88",
    "Note 42",
    "Paid in full",
    "Thank you",
]


def _font(size: int = 84):
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _wavy(image: Image.Image, amplitude: int = 10) -> Image.Image:
    import numpy as np

    arr = np.array(image.convert("L"))
    out = np.full_like(arr, 255)
    for x in range(arr.shape[1]):
        dy = int(round(amplitude * np.sin(x / 40.0)))
        out[:, x] = np.roll(arr[:, x], dy)
    return Image.fromarray(out).convert("RGB")


def make_handwriting_line(text: str) -> Image.Image:
    image = Image.new("L", (900, 150), 255)
    draw = ImageDraw.Draw(image)
    draw.text((30, 25), text, font=_font(84), fill=0)
    return _wavy(image)


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (ca != cb),
                )
            )
        previous = current
    return previous[-1]


def cer(reference: str, hypothesis: str) -> float:
    return edit_distance(reference, hypothesis) / max(1, len(reference))


def wer(reference: str, hypothesis: str) -> float:
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    return edit_distance(ref_words, hyp_words) / max(1, len(ref_words))


def evaluate(limit: int | None = None) -> dict[str, object]:
    texts = FIXTURE_TEXT[:limit] if limit else list(FIXTURE_TEXT)
    engine = TrOcrEngine(enabled=True)
    if not engine.is_available():
        raise SystemExit(
            "handwriting engine unavailable: install requirements-handwriting.txt, "
            "provision model-cache/handwriting/trocr-small-handwritten, and enable it"
        )
    load_start = time.perf_counter()
    # Warm up (loads model) and record model-load latency separately.
    warm = engine.recognize(make_handwriting_line("warm up"))
    warm_ms = (time.perf_counter() - load_start) * 1000.0
    _ = warm

    rows = []
    for reference in texts:
        image = make_handwriting_line(reference)
        start = time.perf_counter()
        result = engine.recognize(image)
        latency_ms = (time.perf_counter() - start) * 1000.0
        hypothesis = " ".join(line.text for line in result.lines)
        rows.append(
            {
                "reference": reference,
                "hypothesis": hypothesis,
                "cer": round(cer(reference.lower(), hypothesis.lower()), 4),
                "wer": round(wer(reference.lower(), hypothesis.lower()), 4),
                "latency_ms": round(latency_ms, 2),
                "mean_confidence": result.mean_confidence,
                "needs_review": result.needs_review,
                "source_types": result.source_types,
            }
        )

    mixed_engine = MixedOcrEngine(enabled=True)
    mixed_image = Image.new("RGB", (1100, 420), "white")
    draw = ImageDraw.Draw(mixed_image)
    regular = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 44
    )
    draw.text((80, 60), "ACME SUPPLIES", fill=(0, 0, 0), font=regular)
    draw.text((80, 160), "Invoice 1234", fill=(0, 0, 0), font=regular)
    mixed_image.paste(make_handwriting_line("Hello world").crop((0, 0, 900, 150)), (80, 250))
    start = time.perf_counter()
    mixed_result = mixed_engine.recognize(mixed_image)
    mixed_ms = (time.perf_counter() - start) * 1000.0

    return {
        "model_id": "microsoft/trocr-small-handwritten",
        "fixture": "synthetic lines with calligraphic italic font + wave distortion",
        "warmup_load_and_first_inference_ms": round(warm_ms, 2),
        "handwriting_lines": rows,
        "mean_cer": round(statistics.mean(row["cer"] for row in rows), 4),
        "mean_wer": round(statistics.mean(row["wer"] for row in rows), 4),
        "median_line_latency_ms": round(
            statistics.median(row["latency_ms"] for row in rows), 2
        ),
        "mixed_page": {
            "latency_ms": round(mixed_ms, 2),
            "source_types": mixed_result.source_types,
            "needs_review": mixed_result.needs_review,
            "lines": [
                {
                    "text": line.text,
                    "source_type": line.source_type,
                    "confidence": line.confidence,
                    "needs_review": line.needs_review,
                }
                for line in mixed_result.lines
            ],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()
    report = evaluate(args.limit)
    payload = json.dumps(report, indent=2)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
