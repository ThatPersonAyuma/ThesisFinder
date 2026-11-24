"""Health check endpoint."""

from fastapi import APIRouter

from src.server.config import VERSION
from src.server.models.response import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """Return API health status and component availability."""
    from src.server.services.search_service import SearchService

    service = SearchService()
    return service.health_check()
