from typing import List, Optional
from pydantic import BaseModel, Field, model_validator


class SearchRequest(BaseModel):
    """Request model for paper search endpoint."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Search query",
    )
    year_min: Optional[int] = Field(
        default=None,
        ge=2015,
        le=2025,
        description="Minimum year filter",
    )
    year_max: Optional[int] = Field(
        default=None,
        ge=2015,
        le=2025,
        description="Maximum year filter",
    )
    primary_categories: Optional[List[str]] = Field(
        default=None,
        max_length=10,
        description="Primary category filter (OR logic)",
    )
    all_categories: Optional[List[str]] = Field(
        default=None,
        max_length=10,
        description="All categories filter (OR logic)",
    )
    authors: Optional[List[str]] = Field(
        default=None,
        max_length=10,
        description="Authors filter (OR logic)",
    )
    top_k: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Number of results to return",
    )
    skip: int = Field(
        default=0,
        ge=0,
        description="Number of results to skip for pagination",
    )

    @model_validator(mode="after")
    def validate_year_range(self) -> "SearchRequest":
        if self.year_min is not None and self.year_max is not None:
            if self.year_min > self.year_max:
                raise ValueError("year_min must be <= year_max")
        return self

    model_config = {
        "json_schema_extra": {
            "example": {
                "query": "deep learning image classification",
                "year_min": 2022,
                "year_max": 2024,
                "primary_categories": ["cs.AI", "cs.LG"],
                "top_k": 10,
            }
        }
    }
