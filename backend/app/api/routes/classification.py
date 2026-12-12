"""Document-classification endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.services import classification as classifier

router = APIRouter(tags=["classification"])


class ClassificationRequest(BaseModel):
    text: str = Field(
        default="",
        max_length=200_000,
        description="OCR text to classify. Empty or unreadable text is rejected.",
    )
    review_threshold: float | None = Field(
        default=None,
        gt=0.0,
        le=1.0,
        description="Optional override of the confidence threshold for review.",
    )


@router.get(
    "/classification/model",
    summary="Describe the installed classification model",
)
def classification_model() -> dict[str, object]:
    """Return model metadata without loading the model pipeline."""

    return classifier.model_summary()


@router.post(
    "/classification/classify",
    summary="Classify normalised OCR text",
)
async def classify_text(
    payload: ClassificationRequest,
) -> dict[str, object]:
    """Classify OCR text and return uncertainty and routing information."""

    settings = get_settings()
    text = payload.text
    if len(text) > settings.classification_max_text_chars:
        raise HTTPException(status_code=422, detail="text exceeds the configured limit")
    if not text.strip():
        raise HTTPException(status_code=422, detail="text is empty")

    threshold = (
        payload.review_threshold
        if payload.review_threshold is not None
        else settings.classification_review_threshold
    )

    def _classify() -> dict[str, object]:
        model = classifier.get_classifier()
        prediction = model.classify(
            text,
            review_threshold=threshold,
            margin_threshold=settings.classification_margin_threshold,
        )
        return prediction.to_dict()

    try:
        return await run_in_threadpool(_classify)
    except classifier.InvalidTextError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except classifier.ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


__all__ = ["router", "ClassificationRequest"]
