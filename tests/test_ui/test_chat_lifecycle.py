"""
Tier-2 UI tests: the chat lifecycle functions in ``src.ui.chat_management``.

Same strategy as ``test_session_management.py`` — patch
``src.ui.chat_management.st`` with a fake session state rather than starting a
Streamlit runtime.
"""

from unittest.mock import MagicMock, patch

import pytest

from config import config
from src.ui.chat_management import (
    chat_is_listable,
    chat_messages,
    create_new_chat,
    describe_model,
    ensure_agent,
    get_supervisor_init_error,
    hydrate_chat,
    initialize_chat_state,
    load_chats_from_database,
    model_option_label,
    rename_chat,
    save_active_chat_to_storage,
    select_model,
    switch_to_chat,
    sync_active_chat_to_session,
    toggle_pin_chat,
)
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


# ============================================================================
# Lazy loading: load_chats_from_database / hydrate_chat
# ============================================================================


def _conv_row(chat_id, name="Conversation"):
    return {
        "id": chat_id,
        "name": name,
        "created_at": None,
        "pinned": False,
        "voice_id": None,
        "voice_provider": None,
    }


def _loading_db(conv_ids, history_len=2):
    """A database with `conv_ids` conversations, each with some history."""
    db = MagicMock()
    db.get_all_conversations.return_value = [_conv_row(c) for c in conv_ids]
    db.get_messages.return_value = [
        {
            "role": "user",
            "content": "hello",
            "images": None,
            "suggested_prompts": None,
            "audio": None,
        },
    ]
    db.get_conversation_state.return_value = {
        "agent_state": {"messages": ["m"] * history_len},
        "config": {"configurable": {"thread_id": "t"}},
        "waiting_for_confirmation": False,
    }
    return db


@pytest.mark.unit
def test_startup_loads_messages_for_the_landing_chat_only():
    """Listing conversations must not read every conversation's messages.

    The whole point of the change: startup cost stops growing with the number
    of saved chats. Only the conversation actually opened is read.
    """
    db = _loading_db(["c1", "c2", "c3"])
    st = make_st(chats={}, active_chat_id=None, db_manager=db)

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management._try_create_supervisor", return_value=None),
    ):
        load_chats_from_database()

    assert len(st.session_state.chats) == 3
    db.get_all_conversations.assert_called_once()
    # Exactly one chat is opened at startup, so exactly one is read.
    assert db.get_messages.call_count == 1
    assert db.get_conversation_state.call_count == 1
    assert db.get_messages.call_args[0][0] == "c1"


@pytest.mark.unit
def test_unopened_chats_are_stubs_without_content_keys():
    """A listed conversation carries metadata only.

    The content keys are absent rather than empty on purpose: reading one
    raises instead of quietly presenting an unloaded conversation as empty.
    """
    db = _loading_db(["c1", "c2"])
    st = make_st(chats={}, active_chat_id=None, db_manager=db)

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management._try_create_supervisor", return_value=None),
    ):
        load_chats_from_database()

    stub = st.session_state.chats["c2"]
    assert stub["hydrated"] is False
    assert stub["title"] == "Conversation"
    assert stub["saved_to_db"] is True
    for key in ("messages", "agent_state", "config", "agent"):
        assert key not in stub


@pytest.mark.unit
def test_hydrate_loads_content_and_is_not_repeated():
    """Opening a chat loads it once; opening it again costs nothing."""
    db = _loading_db(["c1", "c2"])
    st = make_st(chats={}, active_chat_id=None, db_manager=db)

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management._try_create_supervisor", return_value=None),
    ):
        load_chats_from_database()
        db.get_messages.reset_mock()

        assert hydrate_chat("c2") is True
        assert db.get_messages.call_count == 1

        assert hydrate_chat("c2") is True
        assert db.get_messages.call_count == 1  # no second read

    chat = st.session_state.chats["c2"]
    assert chat["hydrated"] is True
    assert chat["messages"] == [{"role": "user", "content": "hello"}]


@pytest.mark.unit
def test_hydration_failure_is_recorded_and_not_marked_loaded():
    """A failed load leaves the chat retryable and flags the error."""
    db = _loading_db(["c1"])
    st = make_st(chats={}, active_chat_id=None, db_manager=db)

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management._try_create_supervisor", return_value=None),
    ):
        load_chats_from_database()
        st.session_state.chats["c1"]["hydrated"] = False  # pretend it never loaded
        db.get_messages.side_effect = RuntimeError("database is down")

        assert hydrate_chat("c1") is False

    chat = st.session_state.chats["c1"]
    assert chat["hydrated"] is False  # so the retry button can try again
    assert chat["messages"] == []  # placeholders, so sync can alias them
    assert st.session_state.chat_load_error == "c1"


@pytest.mark.unit
def test_listing_failure_is_recorded_rather_than_swallowed():
    """A failure to list conversations must not look like 'you have no chats'."""
    db = MagicMock()
    db.get_all_conversations.side_effect = RuntimeError("database is down")
    st = make_st(chats={}, active_chat_id=None, db_manager=db)

    with patch("src.ui.chat_management.st", st):
        load_chats_from_database()

    assert st.session_state.chats == {}
    assert st.session_state.chat_load_error is not None


@pytest.mark.unit
def test_relisting_does_not_discard_loaded_content():
    """Re-listing refreshes metadata without throwing away a loaded chat."""
    db = _loading_db(["c1"])
    st = make_st(chats={}, active_chat_id=None, db_manager=db)

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management._try_create_supervisor", return_value=None),
    ):
        load_chats_from_database()
        assert st.session_state.chats["c1"]["hydrated"] is True

        db.get_all_conversations.return_value = [_conv_row("c1", name="Renamed")]
        load_chats_from_database()

    chat = st.session_state.chats["c1"]
    assert chat["hydrated"] is True
    assert chat["messages"] == [{"role": "user", "content": "hello"}]
    assert chat["title"] == "Renamed"


# ============================================================================
# Lazy loading: the places that assumed everything was already loaded
# ============================================================================


@pytest.mark.unit
def test_new_chat_does_not_delete_an_unopened_conversation():
    """A listed-but-unopened chat must survive clicking '+ New Chat'.

    Regression guard. create_new_chat prunes the outgoing chat when it has no
    messages, on the assumption that means "never used". A stub also has no
    messages in memory -- but a full history in the database -- so without the
    hydrated check it would be dropped from the sidebar.
    """
    stub = {
        "id": "c1",
        "title": "Real conversation",
        "created_at": None,
        "pinned": False,
        "saved_to_db": True,
        "hydrated": False,
    }
    st = make_st(
        active_chat_id="c1",
        chats={"c1": stub},
        chat_counter=0,
        db_manager=MagicMock(),
    )

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management._try_create_supervisor", return_value=None),
    ):
        create_new_chat()

    assert "c1" in st.session_state.chats, "the unopened conversation was deleted"


@pytest.mark.unit
def test_save_refuses_to_write_a_chat_that_never_loaded():
    """A failed load must not overwrite the real history with placeholders.

    The dangerous moment is *after* the user types into a conversation whose
    content failed to load: the chat then has a message, so the existing
    "skip chats with no messages" early return no longer applies, and the
    empty agent_state placeholder would be persisted over the real one.
    """
    typed = [{"role": "user", "content": "typed into a broken chat"}]
    chat = {
        "id": "c1",
        "title": "Real conversation",
        "messages": typed,
        "agent_state": {"messages": []},  # placeholder from the failed load
        "config": {},
        "waiting_for_confirmation": False,
        "saved_to_db": True,
        "hydrated": False,
    }
    db = MagicMock()
    st = make_st(
        active_chat_id="c1",
        chats={"c1": chat},
        messages=typed,
        agent=None,
        agent_state={"messages": []},
        config={},
        waiting_for_confirmation=False,
        db_manager=db,
    )

    with patch("src.ui.chat_management.st", st):
        save_active_chat_to_storage()

    db.save_conversation_state.assert_not_called()
    db.update_conversation_voice.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("chat", "active_id", "expected", "why"),
    [
        ({"hydrated": False}, None, True, "unopened: in the db means it has messages"),
        ({"hydrated": True, "messages": []}, None, False, "opened and genuinely empty"),
        (
            {"hydrated": True, "messages": [{"role": "user", "content": "x"}]},
            None,
            True,
            "opened with content",
        ),
        (
            {"hydrated": True, "messages": []},
            "c1",
            True,
            "the active chat always shows",
        ),
        ({"messages": [{"role": "user", "content": "x"}]}, None, True, "legacy dict"),
        ({"messages": []}, None, False, "legacy dict, empty"),
    ],
)
def test_chat_is_listable_matches_the_old_filter(chat, active_id, expected, why):
    """The metadata-only predicate agrees with len(messages) >= 1 everywhere."""
    assert chat_is_listable("c1", chat, active_id) is expected, why


@pytest.mark.unit
def test_switching_away_and_back_keeps_messages_and_reloads_nothing():
    """A→send→B→back-to-A: A's messages survive, and A is not re-read."""
    db = _loading_db(["c1", "c2"])
    st = make_st(chats={}, active_chat_id=None, db_manager=db)

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management._try_create_supervisor", return_value=None),
    ):
        load_chats_from_database()  # lands on c1, hydrating it

        # Send a message in c1, the way process_user_input does: the session
        # list IS the chat's list, so appending mutates the stored chat.
        st.session_state.messages.append({"role": "user", "content": "from c1"})

        switch_to_chat("c2")
        assert st.session_state.messages == [{"role": "user", "content": "hello"}]

        db.get_messages.reset_mock()
        switch_to_chat("c1")

    assert st.session_state.messages[-1] == {"role": "user", "content": "from c1"}
    db.get_messages.assert_not_called()  # already loaded: nothing re-read


@pytest.mark.unit
def test_failed_hydration_leaves_the_chat_syncable():
    """A failed load must not break the sync that renders the retry UI.

    Regression guard. sync_active_chat_to_session reads active_chat["agent"]
    directly, so a failure path that installed placeholders without an "agent"
    key raised KeyError -- from inside sync itself, before anything could draw
    the error or the Retry button. The failure became a hard crash.
    """
    db = _loading_db(["c1", "c2"])
    st = make_st(chats={}, active_chat_id=None, db_manager=db)

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management._try_create_supervisor", return_value=None),
    ):
        load_chats_from_database()
        db.get_messages.side_effect = RuntimeError("database is down")

        st.session_state.active_chat_id = "c2"
        sync_active_chat_to_session()  # must not raise

    assert st.session_state.chat_load_error == "c2"
    assert st.session_state.messages == []
    assert st.session_state.chats["c2"]["hydrated"] is False


# ============================================================================
# One supervisor per session
# ============================================================================


@pytest.mark.unit
def test_ensure_agent_builds_once_and_reuses():
    """The session's agent is built on first use and then reused."""
    st = make_st()
    built = MagicMock()

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management.create_supervisor", return_value=built) as create,
    ):
        first = ensure_agent()
        second = ensure_agent()

    assert first is built
    assert second is built
    create.assert_called_once()


@pytest.mark.unit
def test_select_model_rebuilds_only_this_sessions_agent():
    """Changing profile drops the cached agent and preserves conversation state."""
    st = make_st(
        selected_llm_model="ollama:fast",
        agent=MagicMock(),
        agent_model="ollama:fast",
        waiting_for_confirmation=False,
        agent_state={"messages": ["kept"]},
    )

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management.config") as mock_cfg,
    ):
        mock_cfg.llm_model = "ollama:fast"
        mock_cfg.llm_model_options = ["ollama:fast", "ollama:balanced"]
        assert select_model("ollama:balanced") is True

    assert st.session_state.selected_llm_model == "ollama:balanced"
    assert st.session_state.agent is None
    assert st.session_state.agent_model is None
    assert st.session_state.agent_state == {"messages": ["kept"]}


@pytest.mark.unit
def test_select_model_waits_for_pending_confirmation():
    """A model switch cannot detach an unresolved human confirmation."""
    agent = MagicMock()
    st = make_st(
        selected_llm_model="ollama:fast",
        agent=agent,
        agent_model="ollama:fast",
        waiting_for_confirmation=True,
    )

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management.config") as mock_cfg,
    ):
        mock_cfg.llm_model = "ollama:fast"
        mock_cfg.llm_model_options = ["ollama:fast", "ollama:balanced"]
        assert select_model("ollama:balanced") is False

    assert st.session_state.selected_llm_model == "ollama:fast"
    assert st.session_state.agent is agent


@pytest.mark.unit
def test_ensure_agent_rebuilds_for_selected_model():
    """The next send after a switch builds the selected model, not the default."""
    replacement = MagicMock()
    st = make_st(
        selected_llm_model="ollama:balanced",
        agent=MagicMock(),
        agent_model="ollama:fast",
    )

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management.config") as mock_cfg,
        patch(
            "src.ui.chat_management.create_supervisor", return_value=replacement
        ) as create,
    ):
        mock_cfg.llm_model = "ollama:fast"
        mock_cfg.llm_model_options = ["ollama:fast", "ollama:balanced"]
        assert ensure_agent() is replacement

    create.assert_called_once_with("ollama:balanced")
    assert st.session_state.agent_model == "ollama:balanced"


@pytest.mark.unit
def test_model_option_label_uses_configured_profiles_and_safe_fallback():
    """Deployment labels are configurable; arbitrary models remain readable."""
    labels = {
        "ollama:qwen3.5:4b-mxfp8": "Fast 4B",
        "ollama:qwen3.5:9b-mxfp8": "Balanced 9B",
    }
    with patch.object(config, "llm_model_labels", labels):
        assert model_option_label("ollama:qwen3.5:4b-mxfp8") == "Fast 4B"
        assert model_option_label("ollama:qwen3.5:9b-mxfp8") == "Balanced 9B"
        assert model_option_label("openai:gpt-4.1") == "gpt-4.1"
        # Not a provider, so not a prefix to strip: shown whole, not as "20b".
        assert model_option_label("gpt-oss:20b") == "gpt-oss:20b"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("model", "icon", "where"),
    [
        ("ollama:qwen3:8b-q8_0", ":material/computer:", "Local · Ollama"),
        ("google_genai:gemini-3-flash-preview", ":material/cloud:", "Cloud · Google"),
        ("openai:gpt-4.1", ":material/cloud:", "Cloud · OpenAI"),
        ("mistralai:mistral-large", ":material/cloud:", "Cloud · mistralai"),
        ("gpt-oss:20b", ":material/warning:", "Unknown provider"),
    ],
)
def test_describe_model_says_where_a_model_runs(model, icon, where):
    """Local vs cloud, by provider; an unknown prefix is flagged, not guessed.

    ``mistralai`` is a provider LangChain knows but the sidebar has no display
    name for: it must still read as a working cloud provider.
    """
    got_icon, got_where = describe_model(model)

    assert got_icon == icon
    assert got_where.startswith(where)


@pytest.mark.unit
def test_startup_builds_no_agents():
    """Neither initialising state nor listing conversations may build an agent.

    Regression guard, and the trap this change can silently fall into:
    initialize_chat_state runs *before* load_chats_from_database, so if it kept
    building an agent eagerly the whole saving would evaporate and ensure_agent
    would become unreachable -- while every other test still passed.
    """
    db = _loading_db(["c1", "c2", "c3"])
    st = make_st(chats={}, active_chat_id=None, db_manager=db)

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management.create_supervisor") as create,
    ):
        initialize_chat_state()
        load_chats_from_database()

    create.assert_not_called()
    assert st.session_state.agent is None


@pytest.mark.unit
def test_opening_chats_does_not_build_more_agents():
    """Opening several conversations reuses the one session agent."""
    db = _loading_db(["c1", "c2", "c3"])
    st = make_st(chats={}, active_chat_id=None, db_manager=db)
    built = MagicMock()

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management.create_supervisor", return_value=built) as create,
    ):
        load_chats_from_database()
        ensure_agent()
        switch_to_chat("c2")
        switch_to_chat("c3")
        ensure_agent()

    create.assert_called_once()
    for chat in st.session_state.chats.values():
        assert "agent" not in chat, "the agent must not be stored per chat"


@pytest.mark.unit
def test_ensure_agent_retries_after_a_transient_failure():
    """A failed build must not latch the session into an unusable state.

    _try_create_supervisor records the error process-wide to avoid log spam.
    With construction moved onto the interactive path, a brief MMORE or MCP
    outage would otherwise leave every later send failing until restart.
    """
    st = make_st()
    good = MagicMock()

    with (
        patch("src.ui.chat_management.st", st),
        patch(
            "src.ui.chat_management.create_supervisor",
            side_effect=[RuntimeError("mmore is down"), good],
        ),
    ):
        assert ensure_agent() is None
        assert get_supervisor_init_error() is not None
        # Sending again retries rather than returning the latched failure.
        assert ensure_agent() is good


@pytest.mark.unit
def test_ensure_agent_only_spins_while_building():
    """The spinner must not flash on every message.

    Construction is slow enough to need feedback, but every later call is a
    dictionary lookup -- wrapping those too would blink a spinner on each
    message sent.
    """
    st = make_st()

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management.create_supervisor", return_value=MagicMock()),
    ):
        ensure_agent()
        assert st.spinner.call_count == 1

        ensure_agent()
        assert st.spinner.call_count == 1, "spinner shown when nothing was built"


# ============================================================================
# rename_chat, chat_messages, and the auto-title that must not undo a rename
# ============================================================================


@pytest.mark.unit
def test_rename_updates_the_list_and_the_database():
    chat_id = "chat-abc-123"
    st, db = _st_with_chat(chat_id, _chat(chat_id))

    with patch("src.ui.chat_management.st", st):
        rename_chat(chat_id, "  Beam study  ")

    assert st.session_state.chats[chat_id]["title"] == "Beam study"
    db.update_conversation_name.assert_called_once_with(chat_id, "Beam study")


@pytest.mark.unit
def test_renaming_an_unsaved_chat_waits_for_its_first_save():
    """A chat with no message yet is not in the database; it is created later,
    under the title held in session state."""
    chat_id = "chat-new"
    st, db = _st_with_chat(chat_id, {**_chat(chat_id), "saved_to_db": False})

    with patch("src.ui.chat_management.st", st):
        rename_chat(chat_id, "Beam study")

    assert st.session_state.chats[chat_id]["title"] == "Beam study"
    db.update_conversation_name.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize("name", ["", "   "])
def test_a_blank_name_is_ignored(name):
    chat_id = "chat-abc-123"
    st, db = _st_with_chat(chat_id, _chat(chat_id))

    with patch("src.ui.chat_management.st", st):
        rename_chat(chat_id, name)

    assert st.session_state.chats[chat_id]["title"] == "Test Chat"
    db.update_conversation_name.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("title", "generated"),
    [
        ("New Chat 3", True),
        ("Chat 3", True),  # the placeholder older versions used
        ("Chat about beams", False),  # a name the user chose
        ("New Chat ideas", False),
    ],
)
def test_only_the_placeholder_title_is_replaced(title, generated):
    """The first save names a chat after its first message, but only a chat
    still called by its placeholder: a rename must survive it."""
    first = [{"role": "user", "content": "optimize a beam"}]
    chat = {
        "id": "c1",
        "title": title,
        "messages": first,
        "agent_state": {"messages": []},
        "config": {},
        "waiting_for_confirmation": False,
        "saved_to_db": True,
    }
    st = make_st(
        active_chat_id="c1",
        chats={"c1": chat},
        messages=first,
        agent=None,
        agent_state={"messages": []},
        config={},
        waiting_for_confirmation=False,
        db_manager=MagicMock(),
    )

    with (
        patch("src.ui.chat_management.st", st),
        patch(
            "src.ui.chat_management.generate_chat_title", return_value="Optimize a beam"
        ),
    ):
        save_active_chat_to_storage()

    assert chat["title"] == ("Optimize a beam" if generated else title)


@pytest.mark.unit
def test_chat_messages_reads_the_open_chat_from_the_session():
    """The open chat's session messages are the newest; the stored copy can lag."""
    live = [{"role": "user", "content": "newest"}]
    st = make_st(
        active_chat_id="c1",
        chats={"c1": {**_chat("c1"), "messages": []}},
        messages=live,
    )

    with patch("src.ui.chat_management.st", st):
        assert chat_messages("c1") == live


@pytest.mark.unit
def test_chat_messages_loads_an_unopened_chat_first():
    stored = [{"role": "user", "content": "from the database"}]
    st = make_st(active_chat_id="c1", chats={"c2": {"hydrated": False}}, messages=[])

    def hydrate(chat_id):
        st.session_state.chats[chat_id].update(messages=stored, hydrated=True)
        return True

    with (
        patch("src.ui.chat_management.st", st),
        patch("src.ui.chat_management.hydrate_chat", side_effect=hydrate) as h,
    ):
        assert chat_messages("c2") == stored
    h.assert_called_once_with("c2")
