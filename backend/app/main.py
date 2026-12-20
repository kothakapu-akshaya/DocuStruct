"""DocuStruct FastAPI application factory."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.core import config as config_module
from app.db.session import init_db


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialise local persistence before serving requests."""

    init_db(config_module.get_settings().database_url)
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""

    settings = config_module.get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.version,
        docs_url=f"{settings.api_prefix}/docs",
        redoc_url=None,
        openapi_url=f"{settings.api_prefix}/openapi.json",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["*"],
    )

    app.include_router(api_router, prefix=settings.api_prefix)

    return app


app = create_app()
