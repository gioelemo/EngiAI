"""Shared fixtures for UI tests."""

from unittest.mock import MagicMock

import pytest

from src.ui.database import DatabaseManager


@pytest.fixture
def db_manager():
    """Create an in-memory SQLite database for testing."""
    return DatabaseManager(database_url="sqlite:///:memory:")


@pytest.fixture
def sample_conversation_id(db_manager):
    """Create a sample conversation and return its ID."""
    return db_manager.create_conversation("Test Conversation")


class FakeSessionState:
    """Minimal st.session_state substitute.

    Supports attribute access, item access, .get(), .setdefault(), .pop(),
    __contains__, and __delitem__ — mirroring Streamlit's SessionState API
    (a MutableMapping) without starting a runtime.
    """

    def __init__(self, **kwargs):
        object.__setattr__(self, "_store", dict(kwargs))

    def __getattr__(self, name):
        store = object.__getattribute__(self, "_store")
        try:
            return store[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        object.__getattribute__(self, "_store")[name] = value

    def __contains__(self, name):
        return name in object.__getattribute__(self, "_store")

    def __getitem__(self, name):
        return object.__getattribute__(self, "_store")[name]

    def __setitem__(self, name, value):
        object.__getattribute__(self, "_store")[name] = value

    def __delitem__(self, name):
        del object.__getattribute__(self, "_store")[name]

    def get(self, name, default=None):
        return object.__getattribute__(self, "_store").get(name, default)

    def setdefault(self, name, default=None):
        # Streamlit's SessionStateProxy is a MutableMapping, so this is part of
        # the real API -- it was simply missing here.
        return object.__getattribute__(self, "_store").setdefault(name, default)

    def pop(self, name, *default):
        # Also part of the MutableMapping API that the real proxy provides.
        return object.__getattribute__(self, "_store").pop(name, *default)


def make_st(**session_kwargs) -> MagicMock:
    """Return a mock ``st`` module with a pre-populated FakeSessionState."""
    st = MagicMock()
    st.session_state = FakeSessionState(**session_kwargs)
    return st
