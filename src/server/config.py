from pathlib import Path

# API Configuration
API_V1_PREFIX = "/api/v1"
PROJECT_NAME = "ThesisFinder API"
VERSION = "1.0.0"
DESCRIPTION = "REST API for searching ArXiv papers using VSM, BM25F, and Binary Model filtering"

# Server Configuration
API_HOST = "0.0.0.0"
API_PORT = 8000

# CORS Configuration
CORS_ORIGINS = ["*"]  # Allow all origins in development
CORS_ALLOW_CREDENTIALS = True
CORS_ALLOW_METHODS = ["*"]
CORS_ALLOW_HEADERS = ["*"]

# Paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
VSM_INDEX_DIR = PROJECT_ROOT / "data" / "index" / "vsm"
BINARY_INDEX_DIR = PROJECT_ROOT / "data" / "index" / "binary"
DATASET_PATH = PROJECT_ROOT / "data" / "completed.parquet"
