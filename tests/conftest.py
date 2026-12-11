"""
tests/conftest.py
-----------------
Shared test fixtures ensuring per-test isolation of rate limiters and daily Gemini caps.
"""

import pytest
from backend.rate_limit import reset_all_limiters


@pytest.fixture(autouse=True)
def reset_rate_limiters_and_daily_cap():
    """Reset the bounded IP rate limiter and global daily Gemini counter before every test."""
    reset_all_limiters()
    yield
    reset_all_limiters()
