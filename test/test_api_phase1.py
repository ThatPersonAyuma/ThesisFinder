"""Phase 1 API tests: app init, health endpoint, Pydantic models, SearchService."""

import pytest
from fastapi.testclient import TestClient


# --- App and health endpoint ---

def get_app():
    from src.server.main import app
    return app


class TestAppInit:
    def test_app_created(self):
        app = get_app()
        assert app is not None
        assert app.title == "ThesisFinder API"

    def test_root_redirects_to_docs(self):
        client = TestClient(get_app(), follow_redirects=False)
        resp = client.get("/")
        assert resp.status_code in (301, 302, 307, 308)
        assert "/docs" in resp.headers["location"]

    def test_cors_headers_present(self):
        client = TestClient(get_app())
        resp = client.options("/health", headers={"Origin": "http://localhost:3000"})
        # FastAPI returns 405 for OPTIONS on non-OPTIONS routes, but CORS headers must be there
        assert "access-control-allow-origin" in resp.headers


class TestHealthEndpoint:
    def test_health_returns_200(self):
        client = TestClient(get_app())
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_response_shape(self):
        client = TestClient(get_app())
        data = client.get("/health").json()
        assert "status" in data
        assert "version" in data
        assert "vsm_index_loaded" in data
        assert "binary_index_loaded" in data
        assert "dataset_loaded" in data

    def test_health_status_values(self):
        client = TestClient(get_app())
        data = client.get("/health").json()
        assert data["status"] in ("ok", "degraded", "error")
        assert data["version"] == "1.0.0"


# --- Pydantic model validation ---

class TestSearchRequestModel:
    def test_valid_minimal(self):
        from src.server.models.request import SearchRequest
        req = SearchRequest(query="deep learning")
        assert req.query == "deep learning"
        assert req.top_k == 10
        assert req.year_min is None

    def test_valid_full(self):
        from src.server.models.request import SearchRequest
        req = SearchRequest(
            query="transformers",
            year_min=2022,
            year_max=2024,
            primary_categories=["cs.AI"],
            top_k=20,
        )
        assert req.year_min == 2022
        assert req.year_max == 2024

    def test_empty_query_fails(self):
        from pydantic import ValidationError
        from src.server.models.request import SearchRequest
        with pytest.raises(ValidationError):
            SearchRequest(query="")

    def test_year_range_inverted_fails(self):
        from pydantic import ValidationError
        from src.server.models.request import SearchRequest
        with pytest.raises(ValidationError):
            SearchRequest(query="test", year_min=2024, year_max=2020)

    def test_top_k_bounds(self):
        from pydantic import ValidationError
        from src.server.models.request import SearchRequest
        with pytest.raises(ValidationError):
            SearchRequest(query="test", top_k=0)
        with pytest.raises(ValidationError):
            SearchRequest(query="test", top_k=101)


class TestPaperResponseModel:
    def test_valid(self):
        from src.server.models.response import PaperResponse
        paper = PaperResponse(
            id="2301.00001",
            title="Test Paper",
            abstract="An abstract.",
            authors=["Alice", "Bob"],
            year=2023.0,
            primary_category="cs.AI",
            categories=["cs.AI", "cs.LG"],
            score=0.9,
            published="2023-01-01",
        )
        assert paper.id == "2301.00001"
        assert paper.score == 0.9


# --- SearchService ---

class TestSearchService:
    def test_singleton(self):
        from src.server.services.search_service import SearchService
        a = SearchService()
        b = SearchService()
        assert a is b

    def test_initialized_flag(self):
        from src.server.services.search_service import SearchService
        svc = SearchService()
        assert svc._initialized is True

    def test_health_check_returns_health_response(self):
        from src.server.models.response import HealthResponse
        from src.server.services.search_service import SearchService
        svc = SearchService()
        result = svc.health_check()
        assert isinstance(result, HealthResponse)
        assert result.status in ("ok", "degraded", "error")
        assert result.version == "1.0.0"
