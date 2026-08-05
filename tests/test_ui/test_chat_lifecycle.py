"""
Tier-2 UI tests: the chat lifecycle functions in ``src.ui.chat_management``.

Same strategy as ``test_session_management.py`` — patch
``src.ui.chat_management.st`` with a fake session state rather than starting a
Streamlit runtime.
"""

from unittest.mock import MagicMock, patch

import pytest

from src.ui.chat_management import toggle_pin_chat
from tests.test_ui.conftest import make_st

# ============================================================================
# Helpers
# ============================================================================


def _chat(chat_id="chat-abc-123", pinned=False):
    return {
        "id": chat_id,
        "title": "Test Chat",
        "messages": [{"role": "user", "content": "hi"}],
        "agent": MagicMock(),
        "agent_state": {"messages": []},
        "config": {"configurable": {"thread_id": chat_id}},
        "waiting_for_confirmation": False,
        "saved_to_db": True,
        "pinned": pinned,
        "voice_id": None,
        "voice_provider": None,
    }


def _st_with_chat(chat_id, chat, pin_returns=True):
    db = MagicMock()
    db.toggle_pin_conversation.return_value = pin_returns
    st = make_st(active_chat_id=chat_id, chats={chat_id: chat}, db_manager=db)
    return st, db


# ============================================================================
# toggle_pin_chat
# ============================================================================


@pytest.mark.unit
def test_toggle_pin_updates_status():
    """The pinned flag is taken from the database's return value."""
    chat_id = "chat-abc-123"
    chat = _chat(chat_id, pinned=False)
    st, db = _st_with_chat(chat_id, chat, pin_returns=True)

    with patch("src.ui.chat_management.st", st):
        toggle_pin_chat(chat_id)

    db.toggle_pin_conversation.assert_called_once_with(chat_id)
    assert st.session_state.chats[chat_id]["pinned"] is True


@pytest.mark.unit
def test_toggle_pin_does_not_reload_every_conversation():
    """Starring a chat must not re-read the whole conversation list.

    Regression guard. ``toggle_pin_chat`` used to call
    ``load_chats_from_database()``, so every star click re-ran ``1 + 2N``
    queries *and* constructed one ``SupervisorAgent`` per conversation,
    discarding the previous ones. The sidebar sorts on ``pinned`` and
    ``created_at``, which are already in session state, so the reload changed
    nothing on screen.
    """
    chat_id = "chat-abc-123"
    chat = _chat(chat_id)
    st, db = _st_with_chat(chat_id, chat)

    with patch("src.ui.chat_management.st", st):
        with patch("src.ui.chat_management._try_create_supervisor") as mock_agent:
            toggle_pin_chat(chat_id)

    db.get_all_conversations.assert_not_called()
    db.get_messages.assert_not_called()
    db.get_conversation_state.assert_not_called()
    mock_agent.assert_not_called()


@pytest.mark.unit
def test_toggle_pin_still_suppresses_audio_replay():
    """``toggle_pin_chat`` must keep syncing, which sets ``_switching_chat``.

    Regression guard for the other half of the fix: dropping the sync along
    with the reload would leave ``_switching_chat`` unset, and
    ``message_processing`` would auto-play the last assistant reply again on
    every star click.
    """
    chat_id = "chat-abc-123"
    chat = _chat(chat_id)
    st, _ = _st_with_chat(chat_id, chat)

    with patch("src.ui.chat_management.st", st):
        toggle_pin_chat(chat_id)

    assert st.session_state._switching_chat is True


@pytest.mark.unit
def test_toggle_pin_ignores_unknown_chat():
    """An id that is not in session state is a no-op, not an error."""
    chat_id = "chat-abc-123"
    chat = _chat(chat_id)
    st, db = _st_with_chat(chat_id, chat)

    with patch("src.ui.chat_management.st", st):
        toggle_pin_chat("some-other-id")

    db.toggle_pin_conversation.assert_not_called()
