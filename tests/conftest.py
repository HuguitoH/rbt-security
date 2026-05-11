"""
tests/conftest.py
Shared pytest configuration and fixtures.
"""
import pytest
import requests
import redis as redis_client

BASE = "http://localhost:8000"

def pytest_configure(config):
    config.addinivalue_line(
        "markers", "ml: marks tests that require the ML model to be loaded"
    )

@pytest.fixture(scope="session", autouse=True)
def check_api_running():
    """Fail fast if the API is not running."""
    try:
        r = requests.get(f"{BASE}/", timeout=5)
        r.raise_for_status()
    except Exception:
        pytest.exit(
            "❌ API not reachable at http://localhost:8000\n"
            "   Run: docker compose up -d  before running tests",
            returncode=1
        )

@pytest.fixture(autouse=True)
def flush_redis_between_tests():
    """Flush Redis before and after each test to prevent state contamination."""
    r = redis_client.Redis(host="localhost", port=6379, decode_responses=True)
    r.flushdb()
    yield
    r.flushdb()
