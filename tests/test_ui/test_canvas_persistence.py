"""Tests for per-conversation whiteboard persistence.

The canvas MCP server keeps its own copy of every scene, but that one is
bounded -- eviction past CANVAS_MAX_SCENES deletes it, and a server run without
CANVAS_STATE_DIR holds it only in memory. This is the durable copy.

Scenes live in the Settings KV table rather than a column on ConversationState:
there is no Alembic here, and ``Base.metadata.create_all()`` does not alter
existing tables, so a new column would simply be absent on any database that
already exists.
"""

import pytest

from src.ui.database import canvas_scene_key
from tests.test_ui.conftest import make_st

RECT = {"type": "rectangle", "id": "el-0", "x": 0, "y": 0, "width": 10, "height": 10}


@pytest.mark.unit
def test_the_key_is_namespaced_per_conversation():
    assert canvas_scene_key("chat-1") == "canvas_scene:chat-1"
    assert canvas_scene_key("chat-1") != canvas_scene_key("chat-2")


@pytest.mark.unit
def test_a_scene_round_trips_through_the_database(db_manager, sample_conversation_id):
    db_manager.set_setting(canvas_scene_key(sample_conversation_id), [RECT])

    assert db_manager.get_setting(canvas_scene_key(sample_conversation_id)) == [RECT]


@pytest.mark.unit
def test_a_conversation_with_no_scene_reads_as_empty(
    db_manager, sample_conversation_id
):
    """The default has to be a list -- hydrate aliases it straight into the map
    the whiteboard column renders from."""
    assert db_manager.get_setting(canvas_scene_key(sample_conversation_id), []) == []


@pytest.mark.unit
def test_scenes_are_isolated_between_conversations(db_manager):
    first = db_manager.create_conversation("one")
    second = db_manager.create_conversation("two")

    db_manager.set_setting(canvas_scene_key(first), [RECT])

    assert db_manager.get_setting(canvas_scene_key(second), []) == []


@pytest.mark.unit
def test_deleting_a_conversation_removes_its_scene(db_manager, sample_conversation_id):
    """Otherwise scene rows leak forever.

    Nothing cascades to the Settings table, so this is the only thing standing
    between a deleted conversation and an orphaned row per drawing.
    """
    db_manager.set_setting(canvas_scene_key(sample_conversation_id), [RECT])

    db_manager.delete_conversation(sample_conversation_id)

    assert db_manager.get_setting(canvas_scene_key(sample_conversation_id)) is None


@pytest.mark.unit
def test_deleting_one_conversation_leaves_another_scene_alone(db_manager):
    keep = db_manager.create_conversation("keep")
    drop = db_manager.create_conversation("drop")
    db_manager.set_setting(canvas_scene_key(keep), [RECT])
    db_manager.set_setting(canvas_scene_key(drop), [RECT])

    db_manager.delete_conversation(drop)

    assert db_manager.get_setting(canvas_scene_key(keep)) == [RECT]


@pytest.mark.unit
def test_a_scene_survives_a_process_restart(tmp_path):
    """The point of persisting at all.

    Uses a file-backed database rather than the in-memory fixture: two managers
    over ``sqlite:///:memory:`` get two separate databases, so the test would
    pass or fail for reasons unrelated to persistence.
    """
    from src.ui.database import DatabaseManager

    url = f"sqlite:///{tmp_path / 'chats.db'}"

    first = DatabaseManager(database_url=url)
    conversation_id = first.create_conversation("with a drawing")
    first.set_setting(canvas_scene_key(conversation_id), [RECT])

    # A second manager over the same file stands in for a restarted process.
    second = DatabaseManager(database_url=url)

    assert second.get_setting(canvas_scene_key(conversation_id)) == [RECT]


# --------------------------------------------------------------------------
# the session-state round trip (review of #383)
# --------------------------------------------------------------------------


def _chat_management_with(st, db):
    """Point chat_management at a fake session and a real test database.

    ``db`` is fetched through get_db() rather than being a module global, so
    that is what gets patched.
    """
    from unittest.mock import patch

    from src.ui import chat_management

    return patch.multiple(chat_management, st=st, get_db=lambda: db)


@pytest.mark.unit
def test_hydrate_reads_the_scene_into_the_chat(db_manager, sample_conversation_id):
    """The read the storage tests do not cover."""
    from src.ui import chat_management

    db_manager.set_setting(canvas_scene_key(sample_conversation_id), [RECT])
    # hydrated defaults to True when absent, so an unhydrated chat must say so
    # explicitly or hydrate_chat returns immediately.
    st = make_st(
        chats={
            sample_conversation_id: {"id": sample_conversation_id, "hydrated": False}
        }
    )

    with _chat_management_with(st, db_manager):
        chat_management.hydrate_chat(sample_conversation_id)

    assert st.session_state.chats[sample_conversation_id]["canvas_scene"] == [RECT]


@pytest.mark.unit
def test_sync_seeds_the_scene_for_the_whiteboard(db_manager, sample_conversation_id):
    from src.ui import chat_management

    chat = {
        "id": sample_conversation_id,
        "canvas_scene": [RECT],
        "hydrated": True,
        "messages": [],
        "agent_state": {"messages": []},
        "config": {"configurable": {"thread_id": sample_conversation_id}},
        "waiting_for_confirmation": False,
        "messages_before_confirmation": 0,
    }
    st = make_st(
        chats={sample_conversation_id: chat}, active_chat_id=sample_conversation_id
    )

    with _chat_management_with(st, db_manager):
        chat_management.sync_active_chat_to_session()

    assert st.session_state.canvas_scenes[sample_conversation_id] == [RECT]


@pytest.mark.unit
def test_sync_does_not_clobber_a_live_scene(db_manager, sample_conversation_id):
    """Syncing must not discard a drawing the user just sent.

    Every other key here aliases a mutable object, so mutations flow both ways.
    Scenes are REPLACED by their producers, so an unconditional assignment
    would overwrite whatever is live with the last-saved copy -- and
    toggle_pin_chat reaches sync with no save in front of it.
    """
    from src.ui import chat_management

    stale = [RECT]
    fresh = [RECT, {"type": "ellipse", "id": "el-1", "x": 5, "y": 5}]

    chat = {
        "id": sample_conversation_id,
        "canvas_scene": stale,
        "hydrated": True,
        "messages": [],
        "agent_state": {"messages": []},
        "config": {"configurable": {"thread_id": sample_conversation_id}},
        "waiting_for_confirmation": False,
        "messages_before_confirmation": 0,
    }
    st = make_st(
        chats={sample_conversation_id: chat},
        active_chat_id=sample_conversation_id,
        canvas_scenes={sample_conversation_id: fresh},
    )

    with _chat_management_with(st, db_manager):
        chat_management.sync_active_chat_to_session()

    assert st.session_state.canvas_scenes[sample_conversation_id] == fresh


@pytest.mark.unit
def test_a_conversation_that_never_drew_gets_no_scene_row(
    db_manager, sample_conversation_id
):
    """Otherwise every conversation carries an empty row, rewritten each turn."""
    from src.ui import chat_management

    chat = {
        "id": sample_conversation_id,
        "title": "chat",
        "canvas_scene": [],
        "hydrated": True,
        "saved_to_db": True,
        "messages": [{"role": "user", "content": "hello"}],
        "agent_state": {"messages": []},
        "config": {"configurable": {"thread_id": sample_conversation_id}},
        "waiting_for_confirmation": False,
        "messages_before_confirmation": 0,
    }
    st = make_st(
        chats={sample_conversation_id: chat},
        active_chat_id=sample_conversation_id,
        messages=chat["messages"],
        agent_state={"messages": []},
        config=chat["config"],
        waiting_for_confirmation=False,
        canvas_scenes={sample_conversation_id: []},
    )

    with _chat_management_with(st, db_manager):
        chat_management.save_active_chat_to_storage()

    assert db_manager.get_setting(canvas_scene_key(sample_conversation_id)) is None


@pytest.mark.unit
def test_erasing_a_board_still_persists(db_manager, sample_conversation_id):
    """The naive 'skip empty scenes' guard would make this un-saveable."""
    from src.ui import chat_management

    db_manager.set_setting(canvas_scene_key(sample_conversation_id), [RECT])

    chat = {
        "id": sample_conversation_id,
        "title": "chat",
        "canvas_scene": [],
        "hydrated": True,
        "saved_to_db": True,
        "messages": [{"role": "user", "content": "hello"}],
        "agent_state": {"messages": []},
        "config": {"configurable": {"thread_id": sample_conversation_id}},
        "waiting_for_confirmation": False,
        "messages_before_confirmation": 0,
    }
    st = make_st(
        chats={sample_conversation_id: chat},
        active_chat_id=sample_conversation_id,
        messages=chat["messages"],
        agent_state={"messages": []},
        config=chat["config"],
        waiting_for_confirmation=False,
        canvas_scenes={sample_conversation_id: []},
    )

    with _chat_management_with(st, db_manager):
        chat_management.save_active_chat_to_storage()

    assert db_manager.get_setting(canvas_scene_key(sample_conversation_id)) == []
