"""End-to-end document processing endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.core import config as config_module
from app.db.session import get_db
from app.services import calibration as calibration_service
from app.services import classification as classifier
from app.services import ocr as ocr_service
from app.services import processing as processing_service
from app.services.extraction import extraction_schema
from app.services.ingestion import read_upload_bounded

router = APIRouter(tags=["processing"])


class _CalibrationObservationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str | None = Field(default=None, max_length=36)
    predicted_label: str | None = Field(default=None, max_length=64)
    actual_label: str | None = Field(default=None, max_length=64)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    source: str | None = Field(default=None, max_length=64)


@router.get(
    "/processing/schema",
    summary="Describe extraction fields, validations and review reasons",
)
def schema() -> dict[str, object]:
    return extraction_schema()


@router.post(
    "/processing/process",
    summary="OCR, classify and structurally extract one document",
)
async def process(
    file: UploadFile = File(...),
    engine: str = Form("rapidocr"),
    preprocess: bool = Form(True),
    language: str = Form("en"),
) -> dict[str, object]:
    """Process one image or scanned PDF end to end.

    The response preserves the original OCR lines, tokens, boxes and
    confidences alongside the classification and the structured extraction.
    """

    available = ocr_service.available_engines()
    if engine not in available:
        raise HTTPException(
            status_code=400,
            detail=f"engine {engine!r} is not available; choose from {available}",
        )

    try:
        data = await read_upload_bounded(
            file, max_bytes=config_module.get_settings().max_upload_bytes
        )
        result = await run_in_threadpool(
            processing_service.process_document,
            data,
            file.filename or "upload",
            engine_name=engine,
            apply_preprocessing=preprocess,
            language=language,
        )
    except ocr_service.DocumentError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ocr_service.OcrEngineError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except classifier.InvalidTextError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except classifier.ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return result.to_dict()


@router.post(
    "/processing/calibration/observations",
    status_code=201,
    summary="Store a confidence calibration observation (#23)",
)
def create_calibration_observation(
    payload: _CalibrationObservationRequest, db: Session = Depends(get_db)
) -> dict[str, object]:
    """Record one prediction (optionally with ground truth) for calibration.

    Document-derived observations reuse the stored confidence and predicted
    category; evaluation runs may supply the actual label explicitly.
    """

    predicted = payload.predicted_label
    actual = payload.actual_label
    confidence = payload.confidence
    if payload.document_id:
        from app.db.repository import get_document
        import json

        document = get_document(db, payload.document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="document not found")
        try:
            extraction = json.loads(document.current_extraction_json or "{}")
        except (TypeError, ValueError):  # pragma: no cover - corrupt local row
            extraction = {}
        predicted = predicted or document.effective_category
        if confidence is None:
            confidence = extraction.get("confidence")
    if predicted is None and actual is None:
        raise HTTPException(
            status_code=422,
            detail="predicted_label, actual_label or document_id is required",
        )
    observation = calibration_service.record_observation(
        db,
        document_id=payload.document_id,
        predicted_label=predicted,
        actual_label=actual,
        confidence=confidence,
        source=payload.source or "evaluation",
    )
    return {
        "stored": True,
        "observation": observation.to_dict(),
        "policy": "observations are stored locally; no data leaves the host",
    }


@router.get(
    "/processing/calibration",
    summary="Reliability bins and ECE inputs from stored observations (#23)",
)
def calibration_summary(
    bins: int = Query(default=10, ge=1, le=100),
    document_id: str | None = Query(default=None, max_length=36),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    return calibration_service.calibration_summary(
        db, bins=bins, document_id=document_id
    )


__all__ = ["router"]
