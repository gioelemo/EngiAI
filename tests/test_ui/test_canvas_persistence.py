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
