"""Offline CPU handwriting fine-tuning and evaluation (TrOCR small).

This module performs a small, genuine decoder fine-tuning run on a local
manifest-backed dataset (for example synthetic calligraphic lines). The vision
encoder is frozen by default so CPU training stays bounded. Evaluation reports
CER/WER, latency and sample predictions before and after fine-tuning on held-out
splits. Results are only meaningful for the provided local dataset and are not
a claim of universal handwriting accuracy.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import statistics
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from app.services.training.artifacts import (
    load_handwriting_artifact,
    save_handwriting_artifact,
)
from app.services.training.manifest import DatasetManifest, ManifestRecord

MODEL_FAMILY_VERSION = "1.0.0"


def edit_distance(a: Sequence[Any], b: Sequence[Any]) -> int:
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


def character_error_rate(reference: str, hypothesis: str) -> float:
    ref = reference.strip().lower()
    hyp = hypothesis.strip().lower()
    return edit_distance(ref, hyp) / max(1, len(ref))


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref = reference.strip().lower().split()
    hyp = hypothesis.strip().lower().split()
    return edit_distance(ref, hyp) / max(1, len(ref))


def _set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:  # pragma: no cover - optional
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(False)
    except Exception:  # pragma: no cover - optional
        pass


def _load_model(processor_dir: Path):
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    torch.set_num_threads(min(2, max(1, torch.get_num_threads())))
    processor = TrOCRProcessor.from_pretrained(
        str(processor_dir), local_files_only=True, use_fast=False
    )
    model = VisionEncoderDecoderModel.from_pretrained(
        str(processor_dir), local_files_only=True
    )
    tokenizer = processor.tokenizer
    model.config.decoder_start_token_id = tokenizer.cls_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.generation_config.decoder_start_token_id = tokenizer.cls_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    return processor, model


def evaluate_records(
    *,
    processor: Any,
    model: Any,
    records: Sequence[ManifestRecord],
    max_new_tokens: int = 24,
    sample_limit: int = 5,
) -> dict[str, Any]:
    """Run line-level generation and compute CER/WER/latency."""

    import torch
    from PIL import Image

    model.eval()
    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    for record in records:
        image = Image.open(record.image_path).convert("RGB")
        pixel_values = processor(images=image, return_tensors="pt").pixel_values
        start = time.perf_counter()
        with torch.no_grad():
            generated = model.generate(
                pixel_values,
                max_new_tokens=max_new_tokens,
                num_beams=1,
                do_sample=False,
            )
        latency_ms = (time.perf_counter() - start) * 1000.0
        latencies.append(latency_ms)
        hypothesis = processor.batch_decode(
            generated, skip_special_tokens=True
        )[0].strip()
        rows.append(
            {
                "id": record.record_id,
                "reference": record.text,
                "hypothesis": hypothesis,
                "cer": round(character_error_rate(record.text, hypothesis), 4),
                "wer": round(word_error_rate(record.text, hypothesis), 4),
                "latency_ms": round(latency_ms, 2),
            }
        )
    return {
        "samples": len(rows),
        "mean_cer": round(statistics.fmean(r["cer"] for r in rows), 4) if rows else 0.0,
        "mean_wer": round(statistics.fmean(r["wer"] for r in rows), 4) if rows else 0.0,
        "median_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "predictions": rows[:sample_limit],
        "all_predictions": rows,
    }


def _model_version(dataset_fingerprint: str, config: dict[str, Any]) -> str:
    config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:6]
    return f"hw-trocr-{MODEL_FAMILY_VERSION}-{dataset_fingerprint[:12]}-{config_hash}"


def fine_tune_handwriting(
    *,
    manifest: DatasetManifest,
    base_model_dir: str | Path,
    output_dir: str | Path,
    seed: int = 20261220,
    epochs: int = 2,
    learning_rate: float = 5e-5,
    batch_size: int = 2,
    freeze_encoder: bool = True,
    max_new_tokens: int = 24,
    sample_limit: int = 5,
    run_name: str = "handwriting-finetune",
) -> dict[str, Any]:
    """Fine-tune TrOCR decoder on ``manifest`` train split and evaluate held-out."""

    import torch
    from PIL import Image

    train_records = manifest.by_split("train")
    validation_records = manifest.by_split("validation")
    test_records = manifest.by_split("test")
    if not train_records or not validation_records or not test_records:
        raise ValueError("manifest must contain train, validation and test records")

    base_dir = Path(base_model_dir)
    output_path = Path(output_dir)
    config = {
        "base_model": str(base_dir.name),
        "epochs": epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "freeze_encoder": freeze_encoder,
        "max_new_tokens": max_new_tokens,
        "optimizer": "AdamW",
        "loss": "cross_entropy_token",
        "seed": seed,
    }
    model_version = _model_version(manifest.fingerprint, config)
    _set_seed(seed)
    started = time.perf_counter()
    processor, model = _load_model(base_dir)
    load_seconds = time.perf_counter() - started

    # Evaluate the untouched base model on held-out splits before any update.
    before = {
        "validation": evaluate_records(
            processor=processor,
            model=model,
            records=validation_records,
            max_new_tokens=max_new_tokens,
            sample_limit=sample_limit,
        ),
        "test": evaluate_records(
            processor=processor,
            model=model,
            records=test_records,
            max_new_tokens=max_new_tokens,
            sample_limit=sample_limit,
        ),
    }

    if freeze_encoder:
        for parameter in model.encoder.parameters():
            parameter.requires_grad = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate)
    tokenizer = processor.tokenizer

    rng = random.Random(seed)
    step_losses: list[float] = []
    epoch_losses: list[dict[str, Any]] = []
    train_started = time.perf_counter()
    model.train()
    for epoch_index in range(epochs):
        order = list(train_records)
        rng.shuffle(order)
        epoch_step_losses: list[float] = []
        for batch_start in range(0, len(order), batch_size):
            batch = order[batch_start : batch_start + batch_size]
            images = [Image.open(r.image_path).convert("RGB") for r in batch]
            pixel_values = processor(images=images, return_tensors="pt").pixel_values
            tokenized = tokenizer(
                [r.text for r in batch],
                padding=True,
                return_tensors="pt",
            )
            labels = tokenized.input_ids.clone()
            if tokenizer.pad_token_id is not None:
                labels[labels == tokenizer.pad_token_id] = -100
            optimizer.zero_grad(set_to_none=True)
            output = model(pixel_values=pixel_values, labels=labels)
            loss = output.loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite training loss: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            value = round(float(loss.item()), 6)
            step_losses.append(value)
            epoch_step_losses.append(value)
        epoch_losses.append(
            {
                "epoch": epoch_index + 1,
                "mean_loss": round(statistics.fmean(epoch_step_losses), 6),
                "steps": len(epoch_step_losses),
            }
        )
    train_seconds = time.perf_counter() - train_started

    # Save the checkpoint in Hugging Face local-files layout plus verified metadata.
    output_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_path), safe_serialization=True)
    processor.save_pretrained(str(output_path))

    eval_started = time.perf_counter()
    after = {
        "validation": evaluate_records(
            processor=processor,
            model=model,
            records=validation_records,
            max_new_tokens=max_new_tokens,
            sample_limit=sample_limit,
        ),
        "test": evaluate_records(
            processor=processor,
            model=model,
            records=test_records,
            max_new_tokens=max_new_tokens,
            sample_limit=sample_limit,
        ),
    }
    eval_after_seconds = time.perf_counter() - eval_started

    metric_summary = {
        "before": {
            split: {
                "mean_cer": values["mean_cer"],
                "mean_wer": values["mean_wer"],
                "median_latency_ms": values["median_latency_ms"],
            }
            for split, values in before.items()
        },
        "after": {
            split: {
                "mean_cer": values["mean_cer"],
                "mean_wer": values["mean_wer"],
                "median_latency_ms": values["median_latency_ms"],
            }
            for split, values in after.items()
        },
        "loss": {
            "step_losses": step_losses,
            "epoch_losses": epoch_losses,
            "initial_step_loss": step_losses[0] if step_losses else None,
            "final_step_loss": step_losses[-1] if step_losses else None,
        },
    }
    artifact_manifest = save_handwriting_artifact(
        output_path,
        model_version=model_version,
        base_model=str(base_dir),
        config=config,
        seed=seed,
        dataset_fingerprint=manifest.fingerprint,
        metrics=metric_summary,
    )
    # Verify the artifact can be loaded back through the strict validator.
    validated_dir, validated_manifest = load_handwriting_artifact(output_path)

    report = {
        "run_name": run_name,
        "model_version": model_version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_model": str(base_dir),
        "dataset": manifest.provenance_dict(),
        "seed": seed,
        "config": config,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "thread_environment": {
                key: os.environ.get(key)
                for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
            },
        },
        "timing_seconds": {
            "model_load": round(load_seconds, 3),
            "training": round(train_seconds, 3),
            "evaluation_after": round(eval_after_seconds, 2),
            "total": round(time.perf_counter() - started, 2),
        },
        "metrics": metric_summary,
        "before": before,
        "after": after,
        "artifact": {
            "directory": str(validated_dir),
            "model_version": validated_manifest["model_version"],
            "artifact": validated_manifest["artifact"],
            "artifact_sha256": validated_manifest["artifact_sha256"],
            "artifact_size_bytes": validated_manifest["artifact_size_bytes"],
        },
        "limitations": [
            "Fine-tuned on a small project-generated synthetic dataset only.",
            "Validation/test CER/WER are small-sample measurements, not real handwriting accuracy.",
            "Vision encoder frozen by default for bounded CPU training; only decoder adapts.",
        ],
    }
    return report


__all__ = [
    "character_error_rate",
    "edit_distance",
    "evaluate_records",
    "fine_tune_handwriting",
    "word_error_rate",
]
