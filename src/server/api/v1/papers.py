"""Papers endpoint."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from src.server.models.response import PaperResponse
from src.server.services.search_service import SearchService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/papers", tags=["papers"])


def get_search_service() -> SearchService:
    """Dependency injection for SearchService."""
    return SearchService()


@router.get("/{paper_id}", response_model=PaperResponse)
async def get_paper_by_id(
    paper_id: str,
    service: Annotated[SearchService, Depends(get_search_service)],
) -> PaperResponse:
    """
    Get a single paper by its ArXiv ID.
    
    Returns full paper metadata without ranking score.
    """
    return service.get_paper_by_id(paper_id)
