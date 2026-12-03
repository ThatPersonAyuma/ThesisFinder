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
    try:
        df = service._load_dataset()
        matches = df[df["id"] == paper_id]
        
        if matches.empty:
            raise HTTPException(status_code=404, detail="Paper not found")
        
        row = matches.iloc[0]
        
        # Handle categories - could be list or comma-separated string
        categories = row.get("categories", [])
        if isinstance(categories, str):
            categories = [cat.strip() for cat in categories.split(",")]
        elif not isinstance(categories, list):
            categories = []
        
        return PaperResponse(
            id=str(row.get("id", "")),
            title=str(row.get("title", "")),
            abstract=str(row.get("abstract", "")),
            authors=row.get("authors") or [],
            year=row.get("year"),
            primary_category=row.get("primary_category"),
            categories=categories,
            score=0.0,
            published=str(row.get("published", "")) if row.get("published") else None,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Error fetching paper %s: %s", paper_id, exc)
        raise HTTPException(status_code=500, detail="Internal server error") from exc
