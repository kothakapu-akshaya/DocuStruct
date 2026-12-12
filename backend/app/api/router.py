"""Aggregated API router.

Feature routers are registered here so that ``app.main`` only needs to mount
one router under the configured API prefix.
"""

from fastapi import APIRouter

from app.api.routes import health

api_router = APIRouter()
api_router.include_router(health.router)

__all__ = ["api_router"]
