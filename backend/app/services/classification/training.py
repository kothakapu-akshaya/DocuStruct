"""Training, model selection and measured evaluation for classification.

Selection rule (fixed before any test evaluation): choose the configuration
with the highest **validation macro-F1**; break ties by validation robustness
under OCR noise, then lower median CPU inference latency, then smaller
serialized artifact size. The test split is read exactly once, after selection,
and is never used to tune a candidate.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import joblib
import numpy as np
import sklearn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline

from app.services.classification.dataset import (
    DocumentDataset,
    DocumentRecord,
    _ocr_noise,
    _rng,
    build_dataset,
)
from app.services.classification.features import (
    CANDIDATE_GRID,
    FeatureConfig,
    build_pipeline,
)
from app.services.classification.labels import LABELS, GENERAL_LABEL
from app.services.classification.normalize import normalize_for_classification

SCHEMA_VERSION = 1
MODEL_FAMILY_VERSION = "1.0.0"

_KEYWORDS: dict[str, tuple[str, ...]] = {
    "invoice": (
        "invoice",
        "bill to",
        "purchase order",
        "remit",
        "payment terms",
        "amount due",
        "subtotal",
        "tax invoice",
    ),
    "bill": (
        "billing period",
        "account number",
        "amount due",
        "due date",
        "current charges",
        "previous balance",
        "monthly bill",
        "service address",
    ),
    "receipt": (
        "receipt",
        "cashier",
        "change",
        "tendered",
        "total paid",
        "payment",
        "transaction",
        "thank you for visiting",
    ),
}


@dataclass
class Prediction:
    label: str
    confidence: float | None
    margin: float | None
    alternatives: list[dict[str, Any]] = field(default_factory=list)
    confidence_type: str = "probability"


def _labels(records: Sequence[DocumentRecord]) -> list[str]:
    return [record.label for record in records]


def _texts(records: Sequence[DocumentRecord]) -> list[str]:
    return [record.text for record in records]


def _bootstrap_ci(
    y_true: Sequence[str], y_pred: Sequence[str], *, seed: int = 20261212, n: int = 1000
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    size = len(y_true)
    if size == 0:
        return {"macro_f1": [0.0, 0.0], "accuracy": [0.0, 0.0]}
    macro_scores = []
    accuracy_scores = []
    for _ in range(n):
        indices = rng.integers(0, size, size=size)
        truth = [y_true[i] for i in indices]
        predicted = [y_pred[i] for i in indices]
        macro_scores.append(f1_score(truth, predicted, average="macro", zero_division=0))
        accuracy_scores.append(accuracy_score(truth, predicted))
    return {
        "macro_f1": [
            round(float(np.percentile(macro_scores, 2.5)), 4),
            round(float(np.percentile(macro_scores, 97.5)), 4),
        ],
        "accuracy": [
            round(float(np.percentile(accuracy_scores, 2.5)), 4),
            round(float(np.percentile(accuracy_scores, 97.5)), 4),
        ],
    }


def _metric_bundle(y_true: Sequence[str], y_pred: Sequence[str]) -> dict[str, Any]:
    labels = list(LABELS)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_class": {
            label: {
                "precision": round(float(precision[i]), 4),
                "recall": round(float(recall[i]), 4),
                "f1": round(float(f1[i]), 4),
                "support": int(support[i]),
            }
            for i, label in enumerate(labels)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "confusion_matrix_labels": labels,
        "support_total": len(y_true),
        "bootstrap_95_ci": _bootstrap_ci(y_true, y_pred),
    }


def _latency_ms(model: Any, texts: Sequence[str]) -> dict[str, float]:
    if not texts:
        return {"median_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0}
    timings: list[float] = []
    for text in texts:
        start = time.perf_counter()
        model.predict([text])
        timings.append((time.perf_counter() - start) * 1000.0)
    timings.sort()
    return {
        "median_ms": round(statistics.median(timings), 3),
        "p95_ms": round(timings[min(len(timings) - 1, math.ceil(0.95 * len(timings)) - 1)], 3),
        "mean_ms": round(statistics.fmean(timings), 3),
    }


class KeywordBaseline:
    """Transparent keyword-count baseline, not a learned model."""

    def __init__(self) -> None:
        self.labels_ = list(LABELS)

    def predict(self, texts: Iterable[str]) -> list[str]:
        predictions: list[str] = []
        for text in texts:
            normalised = normalize_for_classification(text)
            scores = {
                label: sum(normalised.count(keyword) for keyword in keywords)
                for label, keywords in _KEYWORDS.items()
            }
            best = max(scores, key=lambda label: scores[label])
            predictions.append(best if scores[best] > 0 else GENERAL_LABEL)
        return predictions


class MajorityBaseline:
    """Most-frequent-class baseline."""

    def __init__(self, label: str = GENERAL_LABEL) -> None:
        self.label = label

    def fit(self, labels: Sequence[str]) -> "MajorityBaseline":
        if labels:
            self.label = max(set(labels), key=labels.count)
        return self

    def predict(self, texts: Iterable[str]) -> list[str]:
        return [self.label for _ in texts]


def _evaluate(model: Any, records: Sequence[DocumentRecord]) -> dict[str, Any]:
    start = time.perf_counter()
    predictions = model.predict(_texts(records))
    inference_ms = (time.perf_counter() - start) * 1000.0
    metrics = _metric_bundle(_labels(records), predictions)
    metrics["latency"] = _latency_ms(model, _texts(records))
    metrics["batch_inference_ms"] = round(inference_ms, 3)
    return metrics


def _serialized_size(model: Pipeline) -> int:
    import io

    buffer = io.BytesIO()
    joblib.dump(model, buffer, compress=3)
    return len(buffer.getvalue())


def _noise_variants(
    records: Sequence[DocumentRecord], severity: str, seed: int
) -> list[DocumentRecord]:
    variants: list[DocumentRecord] = []
    for record in records:
        rng = _rng(seed, record.doc_id, severity, "evaluation-noise")
        text = _ocr_noise(record.text, severity, rng)
        variants.append(
            DocumentRecord(
                doc_id=record.doc_id,
                family=record.family,
                label=record.label,
                split=record.split,
                text=text,
                source=f"noise_{severity}",
                noise=severity,
            )
        )
    return variants


def _provenance(seed: int) -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
        "training_seed": seed,
        "thread_environment": {
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
    }


@dataclass
class TrainingResult:
    model_version: str
    dataset_fingerprint: str
    selected_algorithm: str
    selected_hyperparameter: float
    selection_rule: str
    validation_comparison: list[dict[str, Any]]
    test_metrics: dict[str, Any]
    noise_robustness: dict[str, Any]
    ocr_holdout: dict[str, Any]
    training_seconds: float
    artifact_size_bytes: int
    bundle: dict[str, Any]
    report: dict[str, Any]


def train_and_select(
    *,
    seed: int = 20261212,
    per_family: int = 40,
    dataset: DocumentDataset | None = None,
    feature_config: FeatureConfig = FeatureConfig(),
    candidate_grid: dict[str, tuple[float, ...]] | None = None,
) -> TrainingResult:
    """Train every candidate, select on validation, then evaluate on test."""

    grid_config = candidate_grid or CANDIDATE_GRID
    dataset = dataset or build_dataset(seed=seed, per_family=per_family)
    dataset.assert_integrity()
    train = dataset.by_split("train")
    validation = dataset.by_split("validation")
    test = dataset.by_split("test")
    if not train or not validation or not test:
        raise ValueError("dataset must contain non-empty train, validation and test splits")
    train_labels = _labels(train)
    validation_labels = _labels(validation)
    validation_noise = {
        severity: _noise_variants(validation, severity, seed)
        for severity in ("low", "medium", "high")
    }

    started = time.perf_counter()

    # Baselines are trained/evaluated on validation only. They are comparison
    # references, never eligible for selection.
    majority = MajorityBaseline().fit(train_labels)
    baseline_comparison = [
        {
            "algorithm": "majority_baseline",
            "hyperparameter": None,
            "validation": _evaluate(majority, validation),
        },
        {
            "algorithm": "keyword_baseline",
            "hyperparameter": None,
            "validation": _evaluate(KeywordBaseline(), validation),
        },
    ]

    comparison: list[dict[str, Any]] = []
    fitted: list[tuple[dict[str, Any], Pipeline, int]] = []
    for algorithm, grid in grid_config.items():
        for hyperparameter in grid:
            pipeline = build_pipeline(
                algorithm,
                seed=seed,
                hyperparameter=hyperparameter,
                config=feature_config,
            )
            fit_start = time.perf_counter()
            pipeline.fit(_texts(train), train_labels)
            fit_seconds = time.perf_counter() - fit_start
            validation_metrics = _evaluate(pipeline, validation)
            robustness_metrics = {
                severity: _metric_bundle(
                    _labels(records), pipeline.predict(_texts(records))
                )
                for severity, records in validation_noise.items()
            }
            robustness_macro_f1 = statistics.fmean(
                metrics["macro_f1"] for metrics in robustness_metrics.values()
            )
            size = _serialized_size(pipeline)
            entry = {
                "algorithm": algorithm,
                "hyperparameter": hyperparameter,
                "fit_seconds": round(fit_seconds, 3),
                "artifact_size_bytes": size,
                "validation": validation_metrics,
                "validation_noise": robustness_metrics,
                "robustness_macro_f1": round(robustness_macro_f1, 4),
                "eligible_for_selection": True,
            }
            comparison.append(entry)
            fitted.append((entry, pipeline, size))

    # Selection uses validation macro-F1 only. Ties: validation robustness
    # under OCR noise, then latency, then size, then deterministic name order.
    fitted.sort(
        key=lambda item: (
            -item[0]["validation"]["macro_f1"],
            -item[0]["robustness_macro_f1"],
            item[0]["validation"]["latency"]["median_ms"],
            item[2],
            item[0]["algorithm"],
            item[0]["hyperparameter"],
        )
    )
    selected_entry, selected_pipeline, selected_size = fitted[0]
    algorithm = selected_entry["algorithm"]
    hyperparameter = float(selected_entry["hyperparameter"])

    # Test set is touched once, after selection is frozen.
    test_metrics = _evaluate(selected_pipeline, test)
    noise_robustness = {
        severity: _metric_bundle(
            _labels(records), selected_pipeline.predict(_texts(records))
        )
        for severity, records in (
            (
                severity,
                _noise_variants(test, severity, seed),
            )
            for severity in ("low", "medium", "high")
        )
    }
    ocr_test = [record for record in test if record.source.startswith("ocr")]
    ocr_holdout = (
        _metric_bundle(_labels(ocr_test), selected_pipeline.predict(_texts(ocr_test)))
        if ocr_test
        else {"available": False, "support_total": 0}
    )

    training_seconds = time.perf_counter() - started
    fingerprint = dataset.fingerprint
    manifest_config = {
        "algorithm": algorithm,
        "hyperparameter": hyperparameter,
        "feature_config": asdict(feature_config),
        "selection_rule": (
            "highest validation macro-F1; ties by validation robustness under "
            "OCR noise, then median inference latency, then artifact size"
        ),
    }
    config_hash = hashlib.sha256(
        json.dumps(manifest_config, sort_keys=True).encode("utf-8")
    ).hexdigest()[:6]
    model_version = f"clf-{MODEL_FAMILY_VERSION}-{fingerprint[:12]}-{config_hash}"

    bundle = {
        "schema_version": SCHEMA_VERSION,
        "model_version": model_version,
        "model_family_version": MODEL_FAMILY_VERSION,
        "labels": list(LABELS),
        "pipeline": selected_pipeline,
        "config": manifest_config,
        "training_seed": seed,
        "dataset_fingerprint": fingerprint,
        "dataset_provenance": dataset.provenance(),
        "dependency_versions": _provenance(seed),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "validation_metrics": selected_entry["validation"],
        "test_metrics": test_metrics,
    }

    report = {
        "model_version": model_version,
        "dataset_fingerprint": fingerprint,
        "dataset": dataset.provenance(),
        "selection_rule": manifest_config["selection_rule"],
        "selected": {
            "algorithm": algorithm,
            "hyperparameter": hyperparameter,
            "validation": selected_entry["validation"],
            "validation_robustness": selected_entry["validation_noise"],
            "robustness_macro_f1": selected_entry["robustness_macro_f1"],
            "test": test_metrics,
            "training_seconds": round(training_seconds, 3),
            "artifact_size_bytes": selected_size,
        },
        "validation_comparison": comparison,
        "baselines": baseline_comparison,
        "noise_robustness": noise_robustness,
        "ocr_holdout": ocr_holdout,
        "limitations": [
            "Synthetic data only for reported accuracy; not real-world accuracy.",
            "Template-family split prevents layout leakage but cannot remove all "
            "vocabulary overlap between families.",
            "OCR-derived training records come from clean rendered pages; real "
            "scan degradation is only approximated by the noise model.",
        ],
    }

    return TrainingResult(
        model_version=model_version,
        dataset_fingerprint=fingerprint,
        selected_algorithm=algorithm,
        selected_hyperparameter=hyperparameter,
        selection_rule=manifest_config["selection_rule"],
        validation_comparison=baseline_comparison + comparison,
        test_metrics=test_metrics,
        noise_robustness=noise_robustness,
        ocr_holdout=ocr_holdout,
        training_seconds=training_seconds,
        artifact_size_bytes=selected_size,
        bundle=bundle,
        report=report,
    )


def save_training_result(result: TrainingResult, directory: Path) -> dict[str, object]:
    """Persist the selected model, a hash manifest and the evaluation report."""

    from app.services.classification.artifacts import write_artifact

    directory.mkdir(parents=True, exist_ok=True)
    manifest = write_artifact(result.bundle, directory)
    (directory / "report.json").write_text(
        json.dumps(result.report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest
