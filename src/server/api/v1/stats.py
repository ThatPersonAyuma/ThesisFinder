"""Statistics endpoint."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends

from src.server.models.response import StatsResponse
from src.server.services.search_service import SearchService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/stats", tags=["stats"])


def get_search_service() -> SearchService:
    """Dependency injection for SearchService."""
    return SearchService()


@router.get("/", response_model=StatsResponse)
async def get_statistics(
    service: Annotated[SearchService, Depends(get_search_service)],
) -> StatsResponse:
    """
    Get dataset and index statistics.
    
    Returns counts by year, category, and index build time.
    """
    return service.get_statistics()
