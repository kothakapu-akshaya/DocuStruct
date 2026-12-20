"""Aggregated API router.

Feature routers are registered here so that ``app.main`` only needs to mount
one router under the configured API prefix.
"""

from fastapi import APIRouter

from app.api.routes import (
    classification,
    documents,
    extraction,
    health,
    medical,
    ocr,
    processing,
    templates,
)

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(ocr.router)
api_router.include_router(classification.router)
api_router.include_router(processing.router)
api_router.include_router(documents.router)
api_router.include_router(templates.router)
api_router.include_router(extraction.router)
api_router.include_router(medical.router)

__all__ = ["api_router"]
