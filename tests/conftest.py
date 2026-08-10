"""
Pytest configuration and shared fixtures for tests.

Provides test environment setup and pytest markers.
"""

import os

import pytest

# Disable LangSmith tracing during tests to avoid rate limits
os.environ["LANGCHAIN_TRACING_V2"] = "false"


# ============================================================================
# PYTEST CONFIGURATION
# ============================================================================


def pytest_configure(config):
    """Configure pytest settings.

    Markers are declared in ``pyproject.toml`` under
    ``[tool.pytest.ini_options] markers``; re-registering them here would
    duplicate that list and let the two drift.
    """
    # Filter known warnings from async test mocking
    config.addinivalue_line(
        "filterwarnings",
        "ignore:coroutine.*was never awaited:RuntimeWarning",
    )


def pytest_collection_modifyitems(items):
    """Modify test collection to add markers automatically."""
    for item in items:
        # Auto-mark integration tests
        if "integration" in item.nodeid:
            item.add_marker(pytest.mark.integration)

        # Auto-mark slow tests based on name patterns
        if any(
            keyword in item.nodeid
            for keyword in ["slow", "long_running", "performance"]
        ):
            item.add_marker(pytest.mark.slow)

        # Auto-mark e2e tests as both e2e and slow (excluded from normal CI runs)
        if "/e2e/" in item.nodeid or "\\e2e\\" in item.nodeid:
            item.add_marker(pytest.mark.e2e)
            item.add_marker(pytest.mark.slow)


# ============================================================================
# SESSION FIXTURES - Setup/teardown for entire test session
# ============================================================================


@pytest.fixture(scope="session", autouse=True)
def setup_test_environment():
    """Setup test environment once before all tests."""
    # Could set environment variables, configure logging, etc.

    os.environ["TESTING"] = "true"
    # Skip MCP server connection during tests (PrusaAgent will skip initialization)
    os.environ["SKIP_MCP"] = "true"

    yield

    # Cleanup after all tests
    if "TESTING" in os.environ:
        del os.environ["TESTING"]
    if "SKIP_MCP" in os.environ:
        del os.environ["SKIP_MCP"]
