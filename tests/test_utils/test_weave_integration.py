"""
Tests for weave_integration module.

These tests cover Weave initialization and availability checking.
Weave automatically instruments LangChain after init() - no decorators needed.
"""

from unittest.mock import patch

import pytest

from src.utils.weave_integration import init_weave

# ============================================================================
# INIT_WEAVE TESTS
# ============================================================================


@pytest.mark.unit
@patch("src.utils.weave_integration.config")
def test_init_weave_disabled(mock_config):
    """Test init_weave returns False when disabled."""
    mock_config.setup_weave_tracing.return_value = False

    result = init_weave()

    assert result is False
    mock_config.setup_weave_tracing.assert_called_once()


@pytest.mark.unit
@patch("src.utils.weave_integration.config")
def test_init_weave_success(mock_config):
    """Test init_weave returns True when successful."""
    mock_config.setup_weave_tracing.return_value = True

    result = init_weave()

    assert result is True
    mock_config.setup_weave_tracing.assert_called_once()


# ============================================================================
# INTEGRATION TESTS
# ============================================================================


@pytest.mark.integration
@patch("src.utils.weave_integration.config")
def test_full_initialization_workflow(mock_config):
    """Test complete workflow from disabled to enabled."""
    # Test disabled state
    mock_config.use_weave = False
    mock_config.setup_weave_tracing.return_value = False

    assert init_weave() is False

    # Test enabled state
    mock_config.use_weave = True
    mock_config.setup_weave_tracing.return_value = True

    assert init_weave() is True
