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

import base64
import contextlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from src.ui.file_processing import process_uploaded_images

with contextlib.suppress(ImportError):
    from streamlit.testing.v1 import AppTest
    from streamlit.testing.v1.errors import AppTestError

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


# --- Attachments ----------------------------------------------------------------------
#
# `test_process_user_input.py` covers what a turn does with its files, but hands
# it stand-ins and stubs `process_uploaded_images`. These send real files through
# the real widget (AppTest can since Streamlit 1.67) to check the handover: what
# reaches the turn, and that it reaches it once.

_PNG = b"\x89PNG\r\n\x1a\n-beam"
_PDF = b"%PDF-1.4 spec"

# Each turn started: its text, and its files as the turn reads them.
_Sent = list[tuple[str, list[dict[str, Any]]]]


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> _Sent:
    """Each turn the page starts: its text, and its files as the turn reads them.

    Stands in for `process_user_input`, which `chat.py` imports at call time. It
    is patched by dotted path, not on a module imported here: test_pure_logic.py
    drops `src.ui.streamlit_app` from `sys.modules` at collection, so a module
    bound earlier is no longer the one `chat.py` gets. The real
    `process_uploaded_images` reads the files.
    """
    turns: _Sent = []

    def _record(user_input: Any) -> None:
        display, _ = process_uploaded_images(list(user_input.files or []))
        turns.append((user_input.text, display))

    monkeypatch.setattr("src.ui.streamlit_app.process_user_input", _record)
    return turns


def _received(display: list[dict[str, Any]]) -> list[tuple[str, str, bytes]]:
    return [(f["name"], f["type"], base64.b64decode(f["data"])) for f in display]


@pytest.mark.unit
def test_an_attached_image_reaches_the_turn_with_its_text(
    chat_app: AppTestType, sent: _Sent
) -> None:
    app = chat_app.run()
    app.chat_input[0].upload("beam.png", _PNG, "image/png").set_value("what is this?")
    app.run()

    assert not app.exception
    assert [(text, _received(files)) for text, files in sent] == [
        ("what is this?", [("beam.png", "image/png", _PNG)])
    ]


@pytest.mark.unit
def test_a_file_sent_without_text_still_starts_a_turn(
    chat_app: AppTestType, sent: _Sent
) -> None:
    """Dropping a PDF in and pressing enter is a message, with empty text."""
    app = chat_app.run()
    app.chat_input[0].upload("spec.pdf", _PDF, "application/pdf").run()

    assert [(text, _received(files)) for text, files in sent] == [
        ("", [("spec.pdf", "application/pdf", _PDF)])
    ]


@pytest.mark.unit
def test_the_rerun_after_a_turn_does_not_send_the_files_again(
    chat_app: AppTestType, sent: _Sent
) -> None:
    """Every turn ends in `st.rerun()`; that run must not repeat the upload."""
    app = chat_app.run()
    app.chat_input[0].upload("beam.png", _PNG, "image/png").set_value("again?").run()
    app.run()

    assert len(sent) == 1, sent


@pytest.mark.unit
def test_the_input_refuses_files_that_are_not_images_or_pdfs(
    chat_app: AppTestType,
) -> None:
    app = chat_app.run()

    with pytest.raises(AppTestError):
        app.chat_input[0].upload("notes.txt", b"plain", "text/plain")
