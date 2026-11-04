"""The sidebar's Tavily usage widget (``render_tavily_usage_widget``).

It only exists for the Tavily search provider, caches the usage API's answer
for five minutes so a rerun does not call it again, and never lets a failing
usage API break the sidebar.
"""

from __future__ import annotations

import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.ui import streamlit_app
from tests.test_ui.conftest import make_st

_USAGE = SimpleNamespace(
    key_usage=120,
    key_limit=1000,
    key_percentage=12.0,
    plan_usage=900,
    plan_limit=1000,
    plan_percentage=90.0,
)


def _render(st, *, provider="tavily", usage=_USAGE):
    fetch = MagicMock(return_value=usage)
    with (
        patch.object(streamlit_app, "st", st),
        patch.object(streamlit_app.config, "search_provider", provider),
        patch.object(streamlit_app.config, "tavily_api_key", "tvly-test"),
        patch.object(streamlit_app, "get_tavily_usage", fetch),
    ):
        streamlit_app.render_tavily_usage_widget()
    return fetch


@pytest.mark.unit
def test_nothing_for_the_keyless_default_provider():
    st = make_st()
    fetch = _render(st, provider="duckduckgo")

    fetch.assert_not_called()
    st.expander.assert_not_called()


@pytest.mark.unit
def test_usage_is_fetched_once_and_shown():
    st = make_st()
    fetch = _render(st)

    fetch.assert_called_once_with("tvly-test")
    label = st.expander.call_args.args[0]
    assert label.startswith(streamlit_app._get_usage_status(90.0)[0])
    captions = [c.args[0] for c in st.caption.call_args_list]
    assert (
        captions[0] == f"**Key:** {streamlit_app._format_usage_text(120, 1000, 12.0)}"
    )
    assert (
        captions[1]
        == f"**Monthly:** {streamlit_app._format_usage_text(900, 1000, 90.0)}"
    )


@pytest.mark.unit
def test_a_fresh_cache_is_reused_without_calling_the_api():
    st = make_st(
        tavily_usage_cache=_USAGE,
        tavily_usage_cache_time=datetime.datetime.now() - datetime.timedelta(minutes=2),
    )
    fetch = _render(st)

    fetch.assert_not_called()
    st.expander.assert_called_once()


@pytest.mark.unit
def test_a_stale_cache_is_refreshed():
    st = make_st(
        tavily_usage_cache=_USAGE,
        tavily_usage_cache_time=datetime.datetime.now() - datetime.timedelta(minutes=6),
    )
    fetch = _render(st)

    fetch.assert_called_once()
    assert (
        st.session_state.tavily_usage_cache_time
        > datetime.datetime.now() - datetime.timedelta(seconds=5)
    )


@pytest.mark.unit
def test_no_usage_data_shows_nothing():
    st = make_st()
    _render(st, usage=None)
    st.expander.assert_not_called()


@pytest.mark.unit
def test_a_failing_usage_api_never_breaks_the_sidebar():
    st = make_st()
    with (
        patch.object(streamlit_app, "st", st),
        patch.object(streamlit_app.config, "search_provider", "tavily"),
        patch.object(
            streamlit_app, "get_tavily_usage", side_effect=ConnectionError("down")
        ),
    ):
        streamlit_app.render_tavily_usage_widget()  # must not raise

    st.expander.assert_not_called()
