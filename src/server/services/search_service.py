"""Search service — business logic layer wrapping SearchPipeline."""

import json
import logging
import time
import traceback
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import HTTPException

from src.server.config import BINARY_INDEX_DIR, DATASET_PATH, VERSION, VSM_INDEX_DIR
from src.server.models.request import SearchRequest
from src.server.models.response import (
    FilterOptionsResponse,
    HealthResponse,
    PaperResponse,
    SearchResponse,
    StatsResponse,
)

logger = logging.getLogger(__name__)


class SearchService:
    """Singleton service that wraps SearchPipeline and exposes search/stats methods."""

    _instance: Optional["SearchService"] = None

    def __new__(cls) -> "SearchService":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self._init_components()

    def _init_components(self) -> None:
        """Initialize pipeline and binary filter; log outcome."""
        self.pipeline = None
        self.binary_filter = None
        self._dataset: Optional[pd.DataFrame] = None
        self._initialized = False
        self._init_error: Optional[str] = None

        try:
            from src.pipeline.search_pipeline import SearchPipeline
            self.pipeline = SearchPipeline()
            logger.info("SearchPipeline initialised successfully.")
        except Exception as exc:
            self._init_error = f"SearchPipeline init failed: {exc}"
            logger.error(self._init_error)
            logger.debug(traceback.format_exc())

        try:
            from src.binary.filter import BinaryFilter
            self.binary_filter = BinaryFilter()
            logger.info("BinaryFilter initialised successfully.")
        except Exception as exc:
            msg = f"BinaryFilter init failed: {exc}"
            if self._init_error:
                self._init_error += f"; {msg}"
            else:
                self._init_error = msg
            logger.error(msg)
            logger.debug(traceback.format_exc())

        self._initialized = True
        if self._init_error:
            logger.warning("SearchService initialised with errors: %s", self._init_error)
        else:
            logger.info("SearchService initialised cleanly.")

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def search(self, request: SearchRequest) -> SearchResponse:
        """Run a search and return structured results."""
        if self.pipeline is None:
            raise HTTPException(status_code=503, detail="Search indexes not loaded")

        start = time.perf_counter()

        year_range = None
        if request.year_min is not None and request.year_max is not None:
            year_range = (float(request.year_min), float(request.year_max))
        elif request.year_min is not None:
            year_range = (float(request.year_min), 2025.0)
        elif request.year_max is not None:
            year_range = (2015.0, float(request.year_max))

        try:
            # Request more results to handle skip offset
            total_requested = request.top_k + request.skip
            raw_results = self.pipeline.search(
                query=request.query,
                year_range=year_range,
                primary_categories=request.primary_categories,
                authors=request.authors,
                all_categories=request.all_categories,
                top_k=total_requested,
            )
            
            # Apply skip offset
            raw_results = raw_results[request.skip : request.skip + request.top_k]
            
        except FileNotFoundError as exc:
            logger.error("Index file not found: %s", exc)
            raise HTTPException(status_code=503, detail="Indexes not loaded") from exc
        except ValueError as exc:
            logger.warning("Bad search request: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.error("Unexpected search error: %s", exc)
            logger.debug(traceback.format_exc())
            raise HTTPException(status_code=500, detail="Internal search error") from exc

        elapsed_ms = (time.perf_counter() - start) * 1000

        papers = []
        for r in raw_results:
            authors = r.get("authors")
            if authors is None:
                authors = []
            elif not isinstance(authors, list):
                authors = list(authors) if hasattr(authors, '__iter__') and not isinstance(authors, str) else [authors]
            
            # Handle NaN for optional fields
            primary_cat = r.get("primary_category")
            if pd.isna(primary_cat):
                primary_cat = None
            
            year_val = r.get("year")
            if pd.isna(year_val):
                year_val = None
            
            published_val = r.get("published")
            if pd.isna(published_val):
                published_val = None
                
            papers.append(PaperResponse(
                id=str(r.get("id", "")),
                title=str(r.get("title", "")),
                abstract=str(r.get("abstract", "")),
                authors=authors,
                year=year_val,
                primary_category=primary_cat,
                categories=self._normalize_categories(r.get("categories")),
                score=float(r.get("score", 0.0)),
                published=str(published_val) if published_val is not None else None,
            ))
        

        filters_applied: dict = {}
        if year_range:
            filters_applied["year_range"] = list(year_range)
        if request.primary_categories:
            filters_applied["primary_categories"] = request.primary_categories
        if request.all_categories:
            filters_applied["all_categories"] = request.all_categories
        if request.authors:
            filters_applied["authors"] = request.authors

        logger.info(
            "Search: query=%r filters=%s results=%d time=%.1fms",
            request.query,
            filters_applied,
            len(papers),
            elapsed_ms,
        )

        return SearchResponse(
            query=request.query,
            total_results=len(papers),
            filters_applied=filters_applied,
            results=papers,
            search_time_ms=round(elapsed_ms, 2),
        )

    def get_paper_by_id(self, paper_id: str) -> PaperResponse:
        """
        Get a single paper by its ArXiv ID.
        Uses the pipeline's data access path.
        
        Args:
            paper_id: ArXiv paper ID
            
        Returns:
            PaperResponse with score=0.0
            
        Raises:
            HTTPException: 404 if paper not found, 503 if dataset unavailable
        """
        try:
            df = self._load_dataset()
            matches = df[df["id"] == paper_id]
            
            if matches.empty:
                raise HTTPException(status_code=404, detail="Paper not found")
            
            row = matches.iloc[0]
            
            authors = row.get("authors")
            if authors is None:
                authors = []
            elif not isinstance(authors, list):
                authors = list(authors) if hasattr(authors, '__iter__') and not isinstance(authors, str) else [authors]
            
            # Handle NaN values for string fields
            primary_cat = row.get("primary_category")
            if pd.isna(primary_cat):
                primary_cat = None
            
            year_val = row.get("year")
            if pd.isna(year_val):
                year_val = None
            
            published_val = row.get("published")
            if pd.isna(published_val):
                published_val = None
            
            return PaperResponse(
                id=str(row.get("id", "")),
                title=str(row.get("title", "")),
                abstract=str(row.get("abstract", "")),
                authors=authors,
                year=year_val,
                primary_category=primary_cat,
                categories=self._normalize_categories(row.get("categories")),
                score=0.0,
                published=str(published_val) if published_val is not None else None,
            )
        except HTTPException:
            raise
        except Exception as exc:
            logger.error("Error fetching paper %s: %s", paper_id, exc)
            raise HTTPException(status_code=503, detail="Dataset unavailable") from exc

    def get_filter_options(self) -> FilterOptionsResponse:
        """Return available filter values. Categories from precomputed file, years from binary index."""
        try:
            # Years from binary index (fast, aligned with VSM)
            year_path = BINARY_INDEX_DIR / "year.parquet"
            years_df = pd.read_parquet(year_path)
            years = sorted(int(y) for y in years_df["key"].unique() if y is not None and not (isinstance(y, float) and y != y))

            # Primary categories from precomputed file (all categories from full dataset)
            category_file = BINARY_INDEX_DIR / "category_counts.json"
            if category_file.exists():
                category_data = json.loads(category_file.read_text(encoding="utf-8"))
                primary_categories = category_data["categories"]
                total_papers = category_data["total_papers"]
                logger.info(f"Filter options: {len(years)} years, {len(primary_categories)} categories (from precomputed)")
            else:
                # Fallback: use binary index (smaller but only VSM-aligned data)
                logger.warning("category_counts.json not found, using binary index")
                pc_path = BINARY_INDEX_DIR / "primary_category.parquet"
                pc_df = pd.read_parquet(pc_path)
                category_counts = pc_df.groupby("key").size().reset_index(name="count")
                primary_categories = [
                    {"name": str(row["key"]), "count": int(row["count"])}
                    for _, row in category_counts.iterrows()
                ]
                primary_categories.sort(key=lambda x: x["count"], reverse=True)
                
                config_path = BINARY_INDEX_DIR / "config.json"
                config = json.loads(config_path.read_text(encoding="utf-8"))
                total_papers = int(config.get("total_papers", config.get("total_docs", 0)))
                
                logger.info(f"Filter options (from binary index): {len(years)} years, {len(primary_categories)} categories")

        except Exception as exc:
            logger.error("get_filter_options failed: %s", exc)
            logger.debug(traceback.format_exc())
            raise HTTPException(status_code=503, detail="Filter options unavailable") from exc

        return FilterOptionsResponse(
            years=years,
            primary_categories=primary_categories,
            total_papers=total_papers,
        )

    def get_statistics(self) -> StatsResponse:
        """Compute dataset statistics."""
        try:
            df = self._load_dataset()
            by_year: dict = {}
            if "year" in df.columns:
                by_year = {
                    int(k): int(v)
                    for k, v in df["year"].value_counts().to_dict().items()
                    if k is not None and not (isinstance(k, float) and k != k)
                }
            by_cat: dict = {}
            if "primary_category" in df.columns:
                by_cat = {
                    str(k): int(v)
                    for k, v in df["primary_category"].value_counts().to_dict().items()
                    if k is not None
                }

            index_build_time: Optional[str] = None
            config_path = BINARY_INDEX_DIR / "config.json"
            if config_path.exists():
                config = json.loads(config_path.read_text(encoding="utf-8"))
                index_build_time = config.get("build_time") or config.get("created_at")
        except Exception as exc:
            logger.error("get_statistics failed: %s", exc)
            raise HTTPException(status_code=503, detail="Statistics unavailable") from exc

        return StatsResponse(
            total_papers=len(df),
            papers_by_year=by_year,
            papers_by_category=by_cat,
            index_build_time=index_build_time,
        )

    def health_check(self) -> HealthResponse:
        """Return current health of all components."""
        vsm_ok = False
        binary_ok = False
        dataset_ok = False
        messages = []

        # VSM check
        try:
            if self.pipeline is not None:
                _ = self.pipeline.vsm  # attribute access
                vsm_ok = True
        except Exception as exc:
            messages.append(f"VSM: {exc}")

        # Binary check
        try:
            if self.binary_filter is not None:
                binary_ok = True
        except Exception as exc:
            messages.append(f"Binary: {exc}")

        # Dataset check
        try:
            if DATASET_PATH.exists():
                dataset_ok = True
            else:
                messages.append("Dataset file not found")
        except Exception as exc:
            messages.append(f"Dataset: {exc}")

        if self._init_error:
            messages.append(self._init_error)

        all_ok = vsm_ok and binary_ok and dataset_ok
        any_ok = vsm_ok or binary_ok or dataset_ok
        status = "ok" if all_ok else ("degraded" if any_ok else "error")

        return HealthResponse(
            status=status,
            version=VERSION,
            vsm_index_loaded=vsm_ok,
            binary_index_loaded=binary_ok,
            dataset_loaded=dataset_ok,
            message="; ".join(messages) if messages else None,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _normalize_categories(self, categories) -> list[str]:
        """Normalize categories to a list of strings."""
        if categories is None:
            return []
        if isinstance(categories, list):
            return categories
        if isinstance(categories, str):
            if not categories.strip():
                return []
            return [cat.strip() for cat in categories.split(",")]
        return []

    def _load_dataset(self) -> pd.DataFrame:
        if self._dataset is None:
            self._dataset = pd.read_parquet(DATASET_PATH)
        return self._dataset
