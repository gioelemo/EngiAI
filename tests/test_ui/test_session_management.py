"""
Tier-2 UI tests: functions that read/write st.session_state.

Strategy: patch `src.ui.chat_management.st` with a lightweight fake that
supports attribute access, item access, and `.get()` — mirroring
Streamlit's SessionState API without starting a Streamlit runtime.
"""

from unittest.mock import MagicMock, patch

import pytest

from src.ui.chat_management import (
    load_chats_from_database,
    save_active_chat_to_storage,
    switch_to_chat,
    sync_active_chat_to_session,
)
from tests.test_ui.conftest import make_st

# ============================================================================
# Helpers
# ============================================================================


def _sample_chat(
    messages=None,
    title="Test Chat",
    saved_to_db=True,
    voice_id=None,
    voice_provider=None,
):
    chat_id = "chat-abc-123"
    return chat_id, {
        "id": chat_id,
        "title": title,
        "messages": messages if messages is not None else [],
        "agent": MagicMock(),
        "agent_state": {"messages": []},
        "config": {"configurable": {"thread_id": chat_id}},
        "waiting_for_confirmation": False,
        "saved_to_db": saved_to_db,
        "voice_id": voice_id,
        "voice_provider": voice_provider,
    }


# ============================================================================
# sync_active_chat_to_session
# ============================================================================


@pytest.mark.unit
def test_sync_noop_when_active_chat_id_is_none():
    """active_chat_id is None → guard fails, session state unchanged."""
    st = make_st(active_chat_id=None, chats={})
    with patch("src.ui.chat_management.st", st):
        sync_active_chat_to_session()

    # Nothing should have been set (no 'messages' key in store)
    assert "messages" not in st.session_state


@pytest.mark.unit
def test_sync_noop_when_active_chat_not_in_chats():
    """active_chat_id not present in chats → guard fails, session state unchanged."""
    st = make_st(active_chat_id="missing-id", chats={})
    with patch("src.ui.chat_management.st", st):
        sync_active_chat_to_session()

    assert "messages" not in st.session_state


@pytest.mark.unit
def test_sync_copies_core_fields():
    """Valid active chat → messages, agent_state, config, waiting all synced.

    The agent is deliberately not among them: it belongs to the session, not to
    a chat, so switching conversations must leave it alone.
    """
    chat_id, chat = _sample_chat(messages=[{"role": "user", "content": "hi"}])
    session_agent = MagicMock()
    st = make_st(active_chat_id=chat_id, chats={chat_id: chat}, agent=session_agent)

    with patch("src.ui.chat_management.st", st):
        sync_active_chat_to_session()

    assert st.session_state.messages == chat["messages"]
    assert st.session_state.agent is session_agent
    assert st.session_state.agent_state == chat["agent_state"]
    assert st.session_state.config == chat["config"]
    assert st.session_state.waiting_for_confirmation is False


@pytest.mark.unit
def test_sync_sets_switching_chat_flag():
    """After sync, _switching_chat must be True to suppress audio auto-play."""
    chat_id, chat = _sample_chat()
    st = make_st(active_chat_id=chat_id, chats={chat_id: chat})

    with patch("src.ui.chat_management.st", st):
        sync_active_chat_to_session()

    assert st.session_state._switching_chat is True


@pytest.mark.unit
def test_sync_restores_voice_id_when_present():
    """voice_id present in chat → voice_selected updated in session state."""
    chat_id, chat = _sample_chat(voice_id="George", voice_provider="elevenlabs")
    st = make_st(active_chat_id=chat_id, chats={chat_id: chat})

    with patch("src.ui.chat_management.st", st):
        sync_active_chat_to_session()

    assert st.session_state.voice_selected == "George"
    assert st.session_state.voice_provider == "elevenlabs"


@pytest.mark.unit
def test_sync_clears_the_voice_widget_keys_it_overrides():
    """Restoring a conversation must drop the settings card's widget values.

    Streamlit gives a surviving widget value precedence over the ``index=`` the
    card computes, so a stale key would render the old selection, be seen as a
    change, and get written straight back -- discarding the voice the
    conversation was actually saved with.
    """
    chat_id, chat = _sample_chat(voice_id="Kore", voice_provider="google")
    st = make_st(
        active_chat_id=chat_id,
        chats={chat_id: chat},
        voice_selected_google_card_widget="Puck",
        voice_selected_elevenlabs_card_widget="George",
        voice_provider_card_widget="ElevenLabs",
    )

    with patch("src.ui.chat_management.st", st):
        sync_active_chat_to_session()

    assert st.session_state.voice_selected == "Kore"
    assert "voice_selected_google_card_widget" not in st.session_state
    assert "voice_selected_elevenlabs_card_widget" not in st.session_state
    assert "voice_provider_card_widget" not in st.session_state


@pytest.mark.unit
def test_sync_leaves_widget_keys_alone_when_there_is_no_voice_to_restore():
    """A conversation with no saved voice must not disturb the current pick."""
    chat_id, chat = _sample_chat(voice_id=None, voice_provider=None)
    st = make_st(
        active_chat_id=chat_id,
        chats={chat_id: chat},
        voice_selected_openai_card_widget="alloy",
    )

    with patch("src.ui.chat_management.st", st):
        sync_active_chat_to_session()

    assert st.session_state.voice_selected_openai_card_widget == "alloy"


@pytest.mark.unit
def test_sync_does_not_overwrite_voice_when_none():
    """voice_id is None in chat → voice_selected must NOT be touched."""
    chat_id, chat = _sample_chat(voice_id=None)
    st = make_st(active_chat_id=chat_id, chats={chat_id: chat}, voice_selected="alloy")

    with patch("src.ui.chat_management.st", st):
        sync_active_chat_to_session()

    # Original voice_selected untouched
    assert st.session_state.voice_selected == "alloy"


# ============================================================================
# save_active_chat_to_storage — early-return paths (no DB needed)
# ============================================================================


@pytest.mark.unit
def test_save_noop_when_active_chat_id_is_none():
    """active_chat_id is None → function exits without touching anything."""
    st = make_st(active_chat_id=None, chats={})
    mock_db = MagicMock()

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management.get_db", return_value=mock_db),
    ):
        save_active_chat_to_storage()

    mock_db.save_conversation_state.assert_not_called()


@pytest.mark.unit
def test_save_early_return_when_chat_has_no_messages():
    """Chat with 0 messages → early return, no DB write."""
    chat_id, chat = _sample_chat(messages=[])
    st = make_st(
        active_chat_id=chat_id,
        chats={chat_id: chat},
        messages=[],
        agent=MagicMock(),
        agent_state={"messages": []},
        config={},
        waiting_for_confirmation=False,
    )
    mock_db = MagicMock()

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management.get_db", return_value=mock_db),
    ):
        save_active_chat_to_storage()

    mock_db.save_conversation_state.assert_not_called()
    mock_db.create_conversation.assert_not_called()


# ============================================================================
# save_active_chat_to_storage — DB-write paths
# ============================================================================


@pytest.mark.unit
def test_save_calls_create_conversation_when_not_yet_in_db():
    """Chat not yet persisted → db.create_conversation called and saved_to_db set True."""
    chat_id, chat = _sample_chat(
        messages=[{"role": "user", "content": "hello"}],
        title="My Chat",
        saved_to_db=False,
    )
    st = make_st(
        active_chat_id=chat_id,
        chats={chat_id: chat},
        messages=chat["messages"],
        agent=MagicMock(),
        agent_state={"messages": []},
        config={"configurable": {"thread_id": chat_id}},
        waiting_for_confirmation=False,
    )
    mock_db = MagicMock()

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management.get_db", return_value=mock_db),
        patch("src.ui.chat_management.generate_chat_title", return_value="My Chat"),
    ):
        save_active_chat_to_storage()

    mock_db.create_conversation.assert_called_once()
    assert chat["saved_to_db"] is True


@pytest.mark.unit
def test_save_calls_update_voice_when_already_in_db():
    """Chat already persisted → db.update_conversation_voice called, not create_conversation."""
    chat_id, chat = _sample_chat(
        messages=[{"role": "user", "content": "hello"}],
        title="My Chat",
        saved_to_db=True,
    )
    st = make_st(
        active_chat_id=chat_id,
        chats={chat_id: chat},
        messages=chat["messages"],
        agent=MagicMock(),
        agent_state={"messages": []},
        config={"configurable": {"thread_id": chat_id}},
        waiting_for_confirmation=False,
    )
    mock_db = MagicMock()

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management.get_db", return_value=mock_db),
        patch("src.ui.chat_management.generate_chat_title", return_value="My Chat"),
    ):
        save_active_chat_to_storage()

    mock_db.create_conversation.assert_not_called()
    mock_db.update_conversation_voice.assert_called_once()


@pytest.mark.unit
def test_save_generates_title_for_new_chat_prefix():
    """Chat title starting with 'New Chat' → generate_chat_title called with first user message."""
    chat_id, chat = _sample_chat(
        messages=[{"role": "user", "content": "optimize a beam"}],
        title="New Chat 1",
        saved_to_db=True,
    )
    st = make_st(
        active_chat_id=chat_id,
        chats={chat_id: chat},
        messages=chat["messages"],
        agent=MagicMock(),
        agent_state={"messages": []},
        config={"configurable": {"thread_id": chat_id}},
        waiting_for_confirmation=False,
    )
    mock_db = MagicMock()

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management.get_db", return_value=mock_db),
        patch(
            "src.ui.chat_management.generate_chat_title",
            return_value="Beam Optimization",
        ) as mock_title,
    ):
        save_active_chat_to_storage()

    mock_title.assert_called_once_with("optimize a beam")
    assert chat["title"] == "Beam Optimization"


@pytest.mark.unit
def test_save_skips_title_generation_for_custom_title():
    """Chat with a custom title → generate_chat_title NOT called."""
    chat_id, chat = _sample_chat(
        messages=[{"role": "user", "content": "hello"}],
        title="My Custom Title",
        saved_to_db=True,
    )
    st = make_st(
        active_chat_id=chat_id,
        chats={chat_id: chat},
        messages=chat["messages"],
        agent=MagicMock(),
        agent_state={"messages": []},
        config={"configurable": {"thread_id": chat_id}},
        waiting_for_confirmation=False,
    )
    mock_db = MagicMock()

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management.get_db", return_value=mock_db),
        patch("src.ui.chat_management.generate_chat_title") as mock_title,
    ):
        save_active_chat_to_storage()

    mock_title.assert_not_called()
    assert chat["title"] == "My Custom Title"


@pytest.mark.unit
def test_save_always_calls_save_conversation_state():
    """For any chat with messages, db.save_conversation_state is always called."""
    chat_id, chat = _sample_chat(
        messages=[{"role": "user", "content": "hi"}],
        title="My Chat",
        saved_to_db=True,
    )
    agent_state = {"messages": []}
    config = {"configurable": {"thread_id": chat_id}}
    st = make_st(
        active_chat_id=chat_id,
        chats={chat_id: chat},
        messages=chat["messages"],
        agent=MagicMock(),
        agent_state=agent_state,
        config=config,
        waiting_for_confirmation=False,
    )
    mock_db = MagicMock()

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management.get_db", return_value=mock_db),
        patch("src.ui.chat_management.generate_chat_title", return_value="My Chat"),
    ):
        save_active_chat_to_storage()

    mock_db.save_conversation_state.assert_called_once_with(
        conversation_id=chat_id,
        agent_state=agent_state,
        config=config,
        waiting_for_confirmation=False,
    )


# ============================================================================
# messages_before_confirmation — the per-chat confirmation offset
# ============================================================================


def _pending_chat(chat_id, title, offset):
    """A chat sitting on a pending CLI confirmation."""
    return {
        "id": chat_id,
        "title": title,
        "messages": [{"role": "user", "content": "run something"}],
        "agent": MagicMock(),
        "agent_state": {"messages": ["m"] * offset},
        "config": {"configurable": {"thread_id": chat_id}},
        "waiting_for_confirmation": True,
        "messages_before_confirmation": offset,
        "saved_to_db": True,
        "voice_id": None,
        "voice_provider": None,
    }


@pytest.mark.unit
def test_sync_restores_confirmation_offset():
    """The offset comes back from the chat, not from whatever was last set."""
    chat_id, chat = _sample_chat()
    chat["messages_before_confirmation"] = 7
    st = make_st(active_chat_id=chat_id, chats={chat_id: chat})

    with patch("src.ui.chat_management.st", st):
        sync_active_chat_to_session()

    assert st.session_state.messages_before_confirmation == 7


@pytest.mark.unit
def test_sync_defaults_confirmation_offset_to_history_length():
    """A chat dict predating this key falls back to its history length.

    Session state survives a code reload, so a chat built before the key
    existed can still be synced. Defaulting to 0 would make a chat restored
    mid-confirmation re-render its whole history and append it again as one
    duplicate message -- the opposite of what confirmation_handler does when
    the key is absent.
    """
    chat_id, chat = _sample_chat()
    chat["agent_state"] = {"messages": ["m1", "m2", "m3"]}
    assert "messages_before_confirmation" not in chat
    st = make_st(active_chat_id=chat_id, chats={chat_id: chat})

    with patch("src.ui.chat_management.st", st):
        sync_active_chat_to_session()

    assert st.session_state.messages_before_confirmation == 3


@pytest.mark.unit
def test_save_stores_confirmation_offset_on_the_chat():
    """The offset is written back even for a chat with no messages yet."""
    chat_id, chat = _sample_chat(messages=[])
    st = make_st(
        active_chat_id=chat_id,
        chats={chat_id: chat},
        messages=[],
        agent=MagicMock(),
        agent_state={"messages": []},
        config={},
        waiting_for_confirmation=True,
        messages_before_confirmation=4,
    )

    with patch("src.ui.chat_management.st", st):
        save_active_chat_to_storage()

    assert chat["messages_before_confirmation"] == 4


@pytest.mark.unit
def test_confirmation_offset_follows_the_chat():
    """Two chats with pending confirmations must not share one offset.

    Regression guard. ``messages_before_confirmation`` used to be a bare
    session key while its twin ``waiting_for_confirmation`` was per-chat.
    Interrupting in A, then interrupting in B, then returning to A left A
    holding B's offset -- so resuming A sliced past the end of A's history,
    the command executed, and its output was silently discarded.
    """
    chat_a = _pending_chat("chat-a", "Alpha", offset=4)
    chat_b = _pending_chat("chat-b", "Beta", offset=30)

    st = make_st(
        active_chat_id="chat-a",
        chats={"chat-a": chat_a, "chat-b": chat_b},
        messages=chat_a["messages"],
        agent=chat_a["agent"],
        agent_state=chat_a["agent_state"],
        config=chat_a["config"],
        waiting_for_confirmation=True,
        messages_before_confirmation=4,
    )
    mock_db = MagicMock()

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management.get_db", return_value=mock_db),
    ):
        switch_to_chat("chat-b")
        assert st.session_state.messages_before_confirmation == 30

        switch_to_chat("chat-a")

    # Back in A, the offset must be A's own -- not the 30 that B installed.
    assert st.session_state.messages_before_confirmation == 4
    assert chat_b["messages_before_confirmation"] == 30


@pytest.mark.unit
def test_loaded_chat_offset_starts_at_its_history_length():
    """A chat restored from the database starts with the offset at the end.

    Everything loaded is history, so a resumed confirmation should only render
    what the resume itself produces. Defaulting to 0 would slice from the
    beginning and re-append the entire conversation as one assistant message.
    """
    mock_db = MagicMock()
    mock_db.get_all_conversations.return_value = [
        {
            "id": "chat-a",
            "name": "Alpha",
            "created_at": None,
            "pinned": False,
            "voice_id": None,
            "voice_provider": None,
        }
    ]
    mock_db.get_messages.return_value = []
    mock_db.get_conversation_state.return_value = {
        "agent_state": {"messages": ["m1", "m2", "m3"]},
        "config": {"configurable": {"thread_id": "chat-a"}},
        "waiting_for_confirmation": True,
    }
    st = make_st(chats={}, active_chat_id=None)

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management.get_db", return_value=mock_db),
        patch("src.ui.chat_management._try_create_supervisor", return_value=None),
    ):
        load_chats_from_database()

    assert st.session_state.chats["chat-a"]["messages_before_confirmation"] == 3
