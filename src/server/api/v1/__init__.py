"""API v1 router exports."""

from .filters import router as filters_router
from .papers import router as papers_router
from .search import router as search_router
from .stats import router as stats_router

__all__ = ["search_router", "filters_router", "papers_router", "stats_router"]
