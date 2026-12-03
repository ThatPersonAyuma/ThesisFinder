"""Filters endpoint."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends

from src.server.models.response import FilterOptionsResponse
from src.server.services.search_service import SearchService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/filters", tags=["filters"])


def get_search_service() -> SearchService:
    """Dependency injection for SearchService."""
    return SearchService()


@router.get("/", response_model=FilterOptionsResponse)
async def get_filter_options(
    service: Annotated[SearchService, Depends(get_search_service)],
) -> FilterOptionsResponse:
    """
    Get available filter options (years, categories with counts).
    
    Returns all available filter values from the binary index.
    """
    return service.get_filter_options()
