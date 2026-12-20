"""End-to-end document processing endpoint."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.core import config as config_module
from app.services import classification as classifier
from app.services import ocr as ocr_service
from app.services import processing as processing_service
from app.services.extraction import extraction_schema
from app.services.ingestion import read_upload_bounded

router = APIRouter(tags=["processing"])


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


__all__ = ["router"]
