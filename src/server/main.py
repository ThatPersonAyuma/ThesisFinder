"""FastAPI application entry point."""

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from src.server.api.health import router as health_router
from src.server.config import (
    CORS_ALLOW_CREDENTIALS,
    CORS_ALLOW_HEADERS,
    CORS_ALLOW_METHODS,
    CORS_ORIGINS,
    DESCRIPTION,
    PROJECT_NAME,
    VERSION,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Startup / shutdown lifecycle."""
    logger.info("Starting up %s v%s", PROJECT_NAME, VERSION)
    # Eagerly initialise the singleton so the first request is fast.
    from src.server.services.search_service import SearchService
    service = SearchService()
    health = service.health_check()
    logger.info("Startup health: status=%s", health.status)
    yield
    logger.info("%s shutting down.", PROJECT_NAME)


def create_app() -> FastAPI:
    """Build and return the FastAPI application."""
    application = FastAPI(
        title=PROJECT_NAME,
        version=VERSION,
        description=DESCRIPTION,
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=CORS_ALLOW_CREDENTIALS,
        allow_methods=CORS_ALLOW_METHODS,
        allow_headers=CORS_ALLOW_HEADERS,
    )

    application.include_router(health_router)

    @application.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    return application


app = create_app()
