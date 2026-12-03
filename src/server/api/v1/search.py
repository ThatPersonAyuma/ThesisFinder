"""Search endpoint."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from src.server.models.request import SearchRequest
from src.server.models.response import SearchResponse
from src.server.services.search_service import SearchService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/search", tags=["search"])


def get_search_service() -> SearchService:
    """Dependency injection for SearchService."""
    return SearchService()


@router.post("/", response_model=SearchResponse)
async def search_papers(
    request: SearchRequest,
    service: Annotated[SearchService, Depends(get_search_service)],
) -> SearchResponse:
    """
    Search papers using VSM, BM25F, and Binary Model filtering.
    
    Accepts a SearchRequest with query, filters, and returns ranked results.
    """
    try:
        return service.search(request)
    except HTTPException:
        # Let HTTPExceptions from the service propagate
        raise
    except Exception as exc:
        logger.error("Unexpected error in search endpoint: %s", exc)
        raise HTTPException(status_code=500, detail="Internal server error") from exc
