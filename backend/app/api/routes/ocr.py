"""OCR endpoint and engine discovery."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.core import config as config_module
from app.services import ocr as ocr_service
from app.services.ingestion import read_upload_bounded

router = APIRouter(tags=["ocr"])


@router.get("/ocr/engines", summary="List available OCR engines")
def list_engines() -> dict[str, object]:
    return {"engines": ocr_service.available_engines()}


@router.post("/ocr", summary="Run OCR on an image or PDF")
async def run_ocr_endpoint(
    file: UploadFile = File(...),
    engine: str = Form("rapidocr"),
    preprocess: bool = Form(True),
    language: str = Form("en"),
) -> dict[str, object]:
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
            ocr_service.run_ocr,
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

    if not result.pages:
        raise HTTPException(status_code=422, detail="document produced no pages")
    return result.to_dict()
