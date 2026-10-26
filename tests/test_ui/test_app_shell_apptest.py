"""The app shell -- sidebar and model banner -- through Streamlit's AppTest.

`streamlit_app.py` is the entry point and the repo's largest module, and it had
the lowest coverage in `src/` (22%, 546 uncovered statements). That was never a
testability problem: `AppTest.from_file` loads it in about three seconds,
renders the sidebar, and creates a first conversation. It was simply untested,
because the browser suite exercised the shell only incidentally while asserting
something else.

Scope is the shell and its wiring, not the chat-management logic behind it.
`toggle_pin_chat` and `delete_chat` already have direct tests in
`test_chat_lifecycle.py`; what nothing covered is that the sidebar renders a
control per conversation wired to those handlers, and that the model banner
reports the configured model. Two limits found while writing these, worth
recording:

* **The sidebar reads conversations from the database, not `st.session_state`.**
  Injecting a second entry into `session_state["chats"]` and rerunning still
  renders one row, so "one row per conversation" needs real database rows and is
  not asserted here.
* **Pinning does not take effect in a bare session.** `toggle_pin_chat` defers to
  `db.toggle_pin_conversation`, which no-ops when the conversation has never been
  persisted, so a pin click leaves `pinned` False. The button's presence is
  asserted; its effect belongs to the lifecycle tests.
"""

from __future__ import annotations

import contextlib
import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from sqlalchemy import text

from src.ui.database import DatabaseManager

with contextlib.suppress(ImportError):
    from streamlit.testing.v1 import AppTest

if TYPE_CHECKING:
    from streamlit.testing.v1 import AppTest as AppTestType

_APP = Path(__file__).resolve().parents[2] / "src" / "ui" / "streamlit_app.py"
_TIMEOUT = 180


def _app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **env: str) -> Any:
    """An unrun AppTest for the entry point, on a throwaway database."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'shell.db'}")
    monkeypatch.setenv("SKIP_MCP", "true")
    monkeypatch.setenv("SKIP_MMORE", "true")
    monkeypatch.setenv("SKIP_CANVAS", "true")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return AppTest.from_file(str(_APP), default_timeout=_TIMEOUT)


@pytest.fixture
def app_shell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    return _app(tmp_path, monkeypatch)


@pytest.mark.unit
def test_app_starts_with_a_conversation_and_a_sidebar(
    app_shell: AppTestType,
) -> None:
    """A first run must render the sidebar and open a conversation.

    The app is usable from a cold start with an empty database -- no page, no
    saved state, nothing seeded.
    """
    app = app_shell.run()

    assert not app.exception
    assert app.session_state["active_chat_id"]
    assert any(b.key == "new_chat_btn" for b in app.sidebar.button), [
        b.key for b in app.sidebar.button
    ]


@pytest.mark.unit
def test_each_conversation_gets_pin_and_delete_controls(
    app_shell: AppTestType,
) -> None:
    """Every conversation row must carry controls keyed to that conversation.

    The keys are what tie a row's buttons to one chat id. A shared or missing key
    is how a delete button ends up removing the wrong conversation, and nothing
    else in the suite checks the wiring.
    """
    app = app_shell.run()
    chat_id = app.session_state["active_chat_id"]

    keys = {b.key for b in app.sidebar.button}
    assert f"chat_{chat_id}" in keys, keys
    assert f"pin_{chat_id}" in keys, keys
    assert f"delete_{chat_id}" in keys, keys


@pytest.mark.unit
def test_new_chat_opens_an_empty_conversation(app_shell: AppTestType) -> None:
    """ "+ New Chat" must switch to a different, empty conversation."""
    app = app_shell.run()
    before = app.session_state["active_chat_id"]

    next(b for b in app.sidebar.button if b.key == "new_chat_btn").click().run()

    assert not app.exception
    assert app.session_state["active_chat_id"] != before
    assert app.session_state.get("messages") == []


@pytest.mark.parametrize(
    ("llm_model", "model", "where"),
    [
        ("openai:gpt-4.1", "gpt-4.1", "Cloud · OpenAI"),
        ("ollama:qwen3:4b", "qwen3:4b", "Local · Ollama"),
        # The real misconfiguration that motivated the line: no `ollama:`
        # prefix, so LangChain sends it to OpenAI. It must not read as local.
        ("gpt-oss:20b", "gpt-oss:20b", "Unknown provider"),
    ],
)
@pytest.mark.unit
def test_sidebar_reports_the_configured_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    llm_model: str,
    model: str,
    where: str,
) -> None:
    """The banner must name the model in use and say whether it is local.

    This is the only place the running model is shown, and on the shared lab
    machine it is how someone tells a local model from a cloud one before
    sending a prompt. The `ollama:` case also pins the split for a model id that
    itself contains a colon, which `partition(":")` handles and a naive
    `split(":")` would truncate.

    Two layers of indirection make this fiddly, and both have bitten already.
    Setting `LLM_MODEL` does nothing: the singleton is built when `config` is
    first imported, long before any test runs. And patching
    `config.config` does nothing either, because `chat_management` does
    `from config import config`, which binds the *object* -- so once
    `tests/test_config` calls `importlib.reload(config)`, the two names point at
    different objects and only the reader's own reference matters. Patch that.

    `get_selected_model` also validates the session's pick against
    `llm_model_options`, so that has to allow the value.
    """
    from src.ui import chat_management

    monkeypatch.setattr(chat_management.config, "llm_model", llm_model)
    monkeypatch.setattr(chat_management.config, "llm_model_options", [llm_model])

    app = _app(tmp_path, monkeypatch).run()

    [header] = [e for e in app.sidebar.expander if e.label.startswith("Model · ")]
    assert header.label == f"Model · {model}"
    captions = " ".join(c.value for c in app.sidebar.caption)
    assert where in captions, captions


@pytest.mark.unit
def test_chat_list_is_grouped_by_date_and_searchable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chats with the same title stay distinguishable: grouped, and findable.

    Seeded the way a real deployment looked, with a title repeated across days.
    Start times are set in the database's own naive UTC, which the list converts
    to local time before grouping.
    """
    app_test = _app(tmp_path, monkeypatch)
    db = DatabaseManager(database_url=f"sqlite:///{tmp_path / 'shell.db'}")
    now_utc = datetime.datetime.now(datetime.UTC).replace(tzinfo=None)
    for name, days_ago in [
        ("Slice and print STL file", 0),
        ("Slice and print STL file", 1),
        ("Definition of a beam", 12),
    ]:
        chat_id = db.create_conversation(name)
        db.add_message(chat_id, "user", name)
        with db.engine.begin() as connection:
            connection.execute(
                text("UPDATE conversations SET created_at = :at WHERE id = :id"),
                # Text in SQLAlchemy's own SQLite format: a datetime here goes
                # through sqlite3's default adapter, deprecated in Python 3.12.
                {
                    "at": (now_utc - datetime.timedelta(days=days_ago)).isoformat(
                        sep=" "
                    ),
                    "id": chat_id,
                },
            )

    app = app_test.run()
    groups = {"Pinned", "Today", "Yesterday", "Previous 7 days", "Previous 30 days"}
    shown = [c.value for c in app.sidebar.caption if c.value in groups]
    assert shown == ["Today", "Yesterday", "Previous 30 days"], shown

    search = app.sidebar.text_input(key="sidebar_search")
    search.input("beam").run()
    rows = [b for b in app.sidebar.button if (b.key or "").startswith("chat_")]
    assert [b.label for b in rows] == ["Definition of a beam"]

    search.input("no such chat").run()
    assert not [b for b in app.sidebar.button if (b.key or "").startswith("chat_")]
    assert any("No chats match" in c.value for c in app.sidebar.caption)
