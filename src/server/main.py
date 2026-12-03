"""FastAPI application entry point."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from src.server.api.health import router as health_router
from src.server.api.v1 import (
    filters_router,
    papers_router,
    search_router,
    stats_router,
)
from src.server.config import (
    API_V1_PREFIX,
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

    # Include health router (no prefix)
    application.include_router(health_router)

    # Include API v1 routers
    application.include_router(search_router, prefix=API_V1_PREFIX)
    application.include_router(filters_router, prefix=API_V1_PREFIX)
    application.include_router(papers_router, prefix=API_V1_PREFIX)
    application.include_router(stats_router, prefix=API_V1_PREFIX)

    # Mount static files for the frontend UI
    static_dir = Path(__file__).parent / "static"
    static_dir.mkdir(parents=True, exist_ok=True)
    application.mount(
        "/ui",
        StaticFiles(directory=str(static_dir), html=True),
        name="static",
    )

    @application.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/ui/index.html")

    return application


app = create_app()
