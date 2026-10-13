"""Chat-page contracts, checked through Streamlit's AppTest harness.

This page could not be tested this way until the import cycle between `chat` and
`streamlit_app` was deferred: `chat` imported three functions from
`streamlit_app` at module scope, `streamlit_app` imports `chat` back, and running
`chat.py` as the entry script -- which is how AppTest loads a page -- resolved
that cycle in the wrong order and raised ImportError. The imports now happen at
their call sites, so the cycle only forms at call time, when both modules are
fully loaded.

Two things are needed to get a renderable page, and both are easy to get wrong:

* `chat_load_error` must not match `active_chat_id`, or the page short-circuits
  to its "conversation could not be loaded" branch. A fresh database leaves both
  unset, which matches, so an unseeded run renders only that error -- worth
  knowing before concluding the page is untestable.
* the page body lives inside `adjustable_columns`, a third-party component.
  AppTest *does* traverse into it, so the elements are reachable.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

with contextlib.suppress(ImportError):
    from streamlit.testing.v1 import AppTest

if TYPE_CHECKING:
    from streamlit.testing.v1 import AppTest as AppTestType

_CHAT_PAGE = Path(__file__).resolve().parents[2] / "src" / "ui" / "chat.py"
_TIMEOUT = 180


@pytest.fixture
def chat_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """An unrun AppTest for the chat page, on a throwaway database."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'chat.db'}")
    monkeypatch.setenv("SKIP_MCP", "true")
    monkeypatch.setenv("SKIP_MMORE", "true")
    monkeypatch.setenv("SKIP_CANVAS", "true")
    app = AppTest.from_file(str(_CHAT_PAGE), default_timeout=_TIMEOUT)
    app.session_state["active_chat_id"] = "test-chat"
    app.session_state["chat_load_error"] = None
    app.session_state["messages"] = []
    return app


@pytest.mark.unit
def test_chat_page_offers_an_input(chat_app: AppTestType) -> None:
    """An empty conversation must still render a usable chat input."""
    app = chat_app.run()

    assert not app.exception
    assert app.chat_input, "no chat input rendered"
    assert "engineering design" in app.chat_input[0].placeholder.lower()


@pytest.mark.unit
def test_chat_page_renders_the_history(chat_app: AppTestType) -> None:
    """Messages in session state must each render as a chat message."""
    chat_app.session_state["messages"] = [
        {"role": "user", "content": "optimise a beam"},
        {"role": "assistant", "content": "done"},
    ]

    app = chat_app.run()

    assert not app.exception
    assert len(app.chat_message) == 2, f"got {len(app.chat_message)} chat messages"
    rendered = " ".join(m.value for m in app.markdown)
    assert "optimise a beam" in rendered
    assert "done" in rendered


@pytest.mark.unit
def test_chat_page_surfaces_an_unloadable_conversation(
    chat_app: AppTestType,
) -> None:
    """A conversation that failed to load must say so and offer a retry.

    This branch had no coverage at all. It is the one the page falls into
    whenever `chat_load_error` matches the active chat, and getting it wrong
    means a user sees an empty chat instead of being told their messages are
    still on disk.
    """
    chat_app.session_state["chat_load_error"] = "test-chat"

    app = chat_app.run()

    assert not app.exception
    assert any("could not be loaded" in e.value for e in app.error), [
        e.value for e in app.error
    ]
    assert any("Retry" in (b.label or "") for b in app.button)
    assert not app.chat_input, "an unloadable conversation must not accept input"
