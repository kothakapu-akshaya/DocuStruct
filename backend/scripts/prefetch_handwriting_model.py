"""Download the configured handwriting model into the local model cache.

Model: microsoft/trocr-small-handwritten (see docs/HANDWRITING.md for license
notes). Weights are ignored by Git and must not be committed or redistributed
without checking the model and IAM dataset terms.
"""

from __future__ import annotations

import argparse
from pathlib import Path

DEFAULT_MODEL_ID = "microsoft/trocr-small-handwritten"
ALLOW_PATTERNS = [
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "sentencepiece.bpe.model",
    "vocab.json",
    "merges.txt",
    "model.safetensors",
    "pytorch_model.bin",
    "README.md",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--output-dir",
        default=str(
            Path(__file__).resolve().parents[2]
            / "model-cache"
            / "handwriting"
            / "trocr-small-handwritten"
        ),
    )
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        print(
            "huggingface_hub is required (install requirements-handwriting.txt): "
            f"{exc}"
        )
        return 2

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=args.model_id,
        local_dir=str(output_dir),
        allow_patterns=ALLOW_PATTERNS,
    )
    print(f"Model available at: {path}")
    print(
        "Set DOCUSTRUCT_ENABLE_HANDWRITING_OCR=true and keep the directory "
        "local/ignored by Git."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
