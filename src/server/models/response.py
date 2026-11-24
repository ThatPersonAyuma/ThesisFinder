from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class PaperResponse(BaseModel):
    """Single paper result."""

    id: str
    title: str
    abstract: str
    authors: List[str]
    year: Optional[float] = None
    primary_category: Optional[str] = None
    categories: List[str]
    score: float
    published: Optional[str] = None

    model_config = {
        "json_schema_extra": {
            "example": {
                "id": "2301.00001",
                "title": "Attention Is All You Need",
                "abstract": "We propose a new network architecture...",
                "authors": ["Ashish Vaswani", "Noam Shazeer"],
                "year": 2023.0,
                "primary_category": "cs.AI",
                "categories": ["cs.AI", "cs.LG"],
                "score": 0.95,
                "published": "2023-01-01",
            }
        }
    }


class SearchResponse(BaseModel):
    """Search results response."""

    query: str
    total_results: int
    filters_applied: Dict[str, Any]
    results: List[PaperResponse]
    search_time_ms: float

    model_config = {
        "json_schema_extra": {
            "example": {
                "query": "deep learning",
                "total_results": 10,
                "filters_applied": {"year_range": [2022, 2024]},
                "results": [],
                "search_time_ms": 123.4,
            }
        }
    }


class FilterOptionsResponse(BaseModel):
    """Available filter options."""

    years: List[int]
    primary_categories: List[Dict[str, Any]]  # [{"name": "cs.AI", "count": 149586}, ...]
    total_papers: int


class StatsResponse(BaseModel):
    """Dataset and index statistics."""

    total_papers: int
    papers_by_year: Dict[int, int]
    papers_by_category: Dict[str, int]
    index_build_time: Optional[str] = None


class HealthResponse(BaseModel):
    """API health status."""

    status: str = Field(description="ok | degraded | error")
    version: str
    vsm_index_loaded: bool
    binary_index_loaded: bool
    dataset_loaded: bool
    message: Optional[str] = None

    model_config = {
        "json_schema_extra": {
            "example": {
                "status": "ok",
                "version": "1.0.0",
                "vsm_index_loaded": True,
                "binary_index_loaded": True,
                "dataset_loaded": True,
                "message": None,
            }
        }
    }


class ErrorResponse(BaseModel):
    """Error response."""

    detail: str
    error_code: Optional[str] = None
