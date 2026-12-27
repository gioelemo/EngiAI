"""
Tests for database module (conversations, messages, states, and settings).

These tests use SQLite in-memory database for fast, isolated testing.
"""

import time
import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import create_engine, text

from src.ui.database import Conversation, DatabaseManager, DatabaseUnavailableError

# ============================================================================
# FIXTURES
# ============================================================================
#
# `db_manager` and `sample_conversation_id` live in tests/test_ui/conftest.py
# so the chat-management tests can share them.


# ============================================================================
# CONVERSATION TESTS
# ============================================================================


@pytest.mark.unit
def test_create_conversation(db_manager):
    """Test creating a new conversation."""
    conv_id = db_manager.create_conversation("My Test Chat")

    assert conv_id is not None
    assert isinstance(conv_id, str)

    # Verify it was created
    conv = db_manager.get_conversation(conv_id)
    assert conv is not None
    assert conv["name"] == "My Test Chat"
    assert conv["message_count"] == 0


@pytest.mark.unit
def test_create_conversation_with_custom_id(db_manager):
    """Test creating conversation with custom session ID."""
    custom_id = str(uuid.uuid4())
    conv_id = db_manager.create_conversation("Custom ID Chat", session_id=custom_id)

    assert conv_id == custom_id
    conv = db_manager.get_conversation(conv_id)
    assert conv["name"] == "Custom ID Chat"


@pytest.mark.unit
def test_get_all_conversations(db_manager):
    """Test retrieving all conversations."""
    # Create multiple conversations
    db_manager.create_conversation("Chat 1")
    db_manager.create_conversation("Chat 2")
    id3 = db_manager.create_conversation("Chat 3")

    conversations = db_manager.get_all_conversations()

    assert len(conversations) == 3
    assert all("id" in conv for conv in conversations)
    assert all("name" in conv for conv in conversations)
    # Should be ordered by updated_at desc (newest first)
    assert conversations[0]["id"] == id3


@pytest.mark.unit
def test_get_nonexistent_conversation(db_manager):
    """Test getting a conversation that doesn't exist."""
    result = db_manager.get_conversation("nonexistent-id")
    assert result is None


@pytest.mark.unit
def test_update_conversation_name(db_manager, sample_conversation_id):
    """Test updating a conversation's name."""
    db_manager.update_conversation_name(sample_conversation_id, "New Name")

    conv = db_manager.get_conversation(sample_conversation_id)
    assert conv["name"] == "New Name"


@pytest.mark.unit
def test_delete_conversation(db_manager, sample_conversation_id):
    """Test deleting a conversation."""
    # Add some messages first
    db_manager.add_message(sample_conversation_id, "user", "Hello")
    db_manager.add_message(sample_conversation_id, "assistant", "Hi there")

    # Delete conversation
    db_manager.delete_conversation(sample_conversation_id)

    # Verify it's gone
    conv = db_manager.get_conversation(sample_conversation_id)
    assert conv is None

    # Verify messages are also gone
    messages = db_manager.get_messages(sample_conversation_id)
    assert len(messages) == 0


# ============================================================================
# MESSAGE TESTS
# ============================================================================


@pytest.mark.unit
def test_add_message(db_manager, sample_conversation_id):
    """Test adding a message to a conversation."""
    db_manager.add_message(sample_conversation_id, "user", "Hello, world!")

    messages = db_manager.get_messages(sample_conversation_id)
    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    assert messages[0]["content"] == "Hello, world!"
    assert messages[0]["suggested_prompts"] is None


@pytest.mark.unit
def test_add_message_with_suggested_prompts(db_manager, sample_conversation_id):
    """Test adding a message with suggested prompts."""
    prompts = ["Tell me more", "Show example", "Explain further"]
    db_manager.add_message(
        sample_conversation_id,
        "assistant",
        "Here's the answer",
        suggested_prompts=prompts,
    )

    messages = db_manager.get_messages(sample_conversation_id)
    assert len(messages) == 1
    assert messages[0]["suggested_prompts"] == prompts


@pytest.mark.unit
def test_add_message_with_activity(db_manager, sample_conversation_id):
    """An answer's activity record is saved and loaded with it."""
    record = {
        "summary": "Done in 4 s · HPC agent · 1 tool",
        "steps": [":material/check: `get_slurm_job_status` · 2 s"],
    }
    db_manager.add_message(
        sample_conversation_id, "assistant", "The job is running.", activity=record
    )

    messages = db_manager.get_messages(sample_conversation_id)
    assert messages[0]["activity"] == record


@pytest.mark.unit
def test_older_messages_table_gains_the_activity_column(tmp_path):
    """A database from before the column existed is upgraded in place.

    ``create_all`` leaves an existing table alone, so without ``_ensure_columns``
    every message query on it would fail on the missing column. That is the
    case for every deployment older than the activity panel. The URL check
    pins that the database upgraded is the one asked for.
    """
    url = f"sqlite:///{tmp_path / 'before_activity.db'}"
    engine = create_engine(url)
    with engine.begin() as connection:
        connection.execute(
            text(
                "CREATE TABLE messages ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "conversation_id VARCHAR NOT NULL, role VARCHAR NOT NULL, "
                "content TEXT NOT NULL, images JSON, suggested_prompts JSON, "
                "audio JSON, created_at DATETIME)"
            )
        )
        connection.execute(
            text(
                "INSERT INTO messages (conversation_id, role, content) "
                "VALUES ('c1', 'user', 'from before the upgrade')"
            )
        )
    engine.dispose()

    db = DatabaseManager(database_url=url)

    assert str(db.engine.url) == url, "fell back to another database"
    [old] = db.get_messages("c1")
    assert old["content"] == "from before the upgrade"
    assert old["activity"] is None

    db.add_message("c1", "assistant", "new", activity={"summary": "Done", "steps": []})
    assert db.get_messages("c1")[1]["activity"] == {"summary": "Done", "steps": []}


@pytest.mark.unit
def test_a_table_with_activity_gains_feedback_and_model(tmp_path):
    """The upgrade every current deployment takes: activity exists, the rest not.

    An existing rating-less message reads back unrated, with no model.
    """
    url = f"sqlite:///{tmp_path / 'before_ratings.db'}"
    engine = create_engine(url)
    with engine.begin() as connection:
        connection.execute(
            text(
                "CREATE TABLE messages ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "conversation_id VARCHAR NOT NULL, role VARCHAR NOT NULL, "
                "content TEXT NOT NULL, images JSON, suggested_prompts JSON, "
                "audio JSON, activity JSON, created_at DATETIME)"
            )
        )
        connection.execute(
            text(
                "INSERT INTO messages (conversation_id, role, content) "
                "VALUES ('c1', 'assistant', 'from before ratings')"
            )
        )
    engine.dispose()

    db = DatabaseManager(database_url=url)

    assert str(db.engine.url) == url, "fell back to another database"
    [old] = db.get_messages("c1")
    assert (old["feedback"], old["model"], old["charts"], old["cad"]) == (
        None,
        None,
        None,
        None,
    )
    db.set_message_feedback(old["id"], 1)
    assert db.get_messages("c1")[0]["feedback"] == 1


@pytest.mark.unit
def test_add_message_returns_the_id_a_rating_is_saved_against(
    db_manager, sample_conversation_id
):
    first = db_manager.add_message(sample_conversation_id, "user", "Optimize a beam")
    chart = {"kind": "convergence", "problem": "beams2d", "steps": [1, 2], "series": {}}
    answer = db_manager.add_message(
        sample_conversation_id,
        "assistant",
        "Done.",
        model="openai:gpt-4.1",
        charts=[chart],
        cad=[{"part_id": "a" * 32, "version": 2}],
    )

    assert answer != first
    stored = db_manager.get_messages(sample_conversation_id)
    assert [m["id"] for m in stored] == [first, answer]
    assert stored[1]["model"] == "openai:gpt-4.1"
    assert stored[1]["charts"] == [chart]
    assert stored[1]["cad"] == [{"part_id": "a" * 32, "version": 2}]
    assert stored[1]["feedback"] is None


@pytest.mark.unit
def test_ratings_are_set_cleared_and_listed(db_manager, sample_conversation_id):
    """Thumbs up is 1, down is 0, and clearing removes the answer from the totals."""
    record = {"summary": "Done", "steps": [], "agents": ["HPC agent"]}
    liked = db_manager.add_message(
        sample_conversation_id, "assistant", "a", activity=record, model="m1"
    )
    disliked = db_manager.add_message(
        sample_conversation_id, "assistant", "b", model="m2"
    )
    db_manager.add_message(sample_conversation_id, "assistant", "unrated", model="m1")

    db_manager.set_message_feedback(liked, 1)
    db_manager.set_message_feedback(disliked, 0)
    assert sorted(
        db_manager.get_rated_answers(), key=lambda a: a["feedback"], reverse=True
    ) == [
        {"feedback": 1, "model": "m1", "activity": record},
        {"feedback": 0, "model": "m2", "activity": None},
    ]

    db_manager.set_message_feedback(disliked, None)
    assert [a["model"] for a in db_manager.get_rated_answers()] == ["m1"]


@pytest.mark.unit
def test_multiple_messages(db_manager, sample_conversation_id):
    """Test adding multiple messages in order."""
    db_manager.add_message(sample_conversation_id, "user", "First message")
    db_manager.add_message(sample_conversation_id, "assistant", "First response")
    db_manager.add_message(sample_conversation_id, "user", "Second message")
    db_manager.add_message(sample_conversation_id, "assistant", "Second response")

    messages = db_manager.get_messages(sample_conversation_id)
    assert len(messages) == 4
    assert messages[0]["content"] == "First message"
    assert messages[1]["content"] == "First response"
    assert messages[2]["content"] == "Second message"
    assert messages[3]["content"] == "Second response"


@pytest.mark.unit
def test_message_count_updates(db_manager, sample_conversation_id):
    """Test that message count is updated correctly."""
    db_manager.add_message(sample_conversation_id, "user", "Message 1")
    db_manager.add_message(sample_conversation_id, "assistant", "Message 2")

    conv = db_manager.get_conversation(sample_conversation_id)
    assert conv["message_count"] == 2


# ============================================================================
# CONVERSATION STATE TESTS
# ============================================================================


@pytest.mark.unit
def test_save_and_get_conversation_state(db_manager, sample_conversation_id):
    """Test saving and retrieving conversation state."""
    agent_state = {
        "messages": [
            HumanMessage(content="Hello"),
            AIMessage(content="Hi there!"),
        ]
    }
    config = {"configurable": {"thread_id": sample_conversation_id}}

    db_manager.save_conversation_state(
        sample_conversation_id, agent_state, config, waiting_for_confirmation=False
    )

    retrieved = db_manager.get_conversation_state(sample_conversation_id)
    assert retrieved is not None
    assert len(retrieved["agent_state"]["messages"]) == 2
    assert retrieved["config"] == config
    assert retrieved["waiting_for_confirmation"] is False


@pytest.mark.unit
def test_conversation_state_message_serialization(db_manager, sample_conversation_id):
    """Test that LangChain messages are properly serialized and deserialized."""
    agent_state = {
        "messages": [
            HumanMessage(content="User question", id="msg1"),
            AIMessage(content="AI response", id="msg2"),
        ]
    }
    config = {"configurable": {"thread_id": sample_conversation_id}}

    db_manager.save_conversation_state(sample_conversation_id, agent_state, config)

    retrieved = db_manager.get_conversation_state(sample_conversation_id)
    messages = retrieved["agent_state"]["messages"]

    assert len(messages) == 2
    assert isinstance(messages[0], HumanMessage)
    assert isinstance(messages[1], AIMessage)
    assert messages[0].content == "User question"
    assert messages[1].content == "AI response"


@pytest.mark.unit
def test_update_conversation_state(db_manager, sample_conversation_id):
    """Test updating existing conversation state."""
    # Initial state
    initial_state = {"messages": [HumanMessage(content="First")]}
    config = {"configurable": {"thread_id": sample_conversation_id}}
    db_manager.save_conversation_state(sample_conversation_id, initial_state, config)

    # Update state
    updated_state = {
        "messages": [
            HumanMessage(content="First"),
            AIMessage(content="Response"),
        ]
    }
    db_manager.save_conversation_state(sample_conversation_id, updated_state, config)

    # Verify updated
    retrieved = db_manager.get_conversation_state(sample_conversation_id)
    assert len(retrieved["agent_state"]["messages"]) == 2


@pytest.mark.unit
def test_conversation_state_waiting_for_confirmation(
    db_manager, sample_conversation_id
):
    """Test waiting_for_confirmation flag."""
    agent_state = {"messages": [HumanMessage(content="Test")]}
    config = {"configurable": {"thread_id": sample_conversation_id}}

    db_manager.save_conversation_state(
        sample_conversation_id, agent_state, config, waiting_for_confirmation=True
    )

    retrieved = db_manager.get_conversation_state(sample_conversation_id)
    assert retrieved["waiting_for_confirmation"] is True


@pytest.mark.unit
def test_get_nonexistent_state(db_manager):
    """Test getting state for nonexistent conversation."""
    result = db_manager.get_conversation_state("nonexistent-id")
    assert result is None


# ============================================================================
# SETTINGS TESTS
# ============================================================================


@pytest.mark.unit
def test_set_and_get_setting(db_manager):
    """Test setting and getting a simple setting."""
    db_manager.set_setting("theme", "dark")

    value = db_manager.get_setting("theme")
    assert value == "dark"


@pytest.mark.unit
def test_get_setting_with_default(db_manager):
    """Test getting nonexistent setting returns default."""
    value = db_manager.get_setting("nonexistent_key", "default_value")
    assert value == "default_value"


@pytest.mark.unit
def test_update_existing_setting(db_manager):
    """Test updating an existing setting."""
    db_manager.set_setting("volume", 50)
    db_manager.set_setting("volume", 75)

    value = db_manager.get_setting("volume")
    assert value == 75


@pytest.mark.unit
def test_setting_different_types(db_manager):
    """Test settings with different data types."""
    # String
    db_manager.set_setting("name", "Test User")
    assert db_manager.get_setting("name") == "Test User"

    # Integer
    db_manager.set_setting("count", 42)
    assert db_manager.get_setting("count") == 42

    # Float
    db_manager.set_setting("opacity", 0.75)
    assert db_manager.get_setting("opacity") == 0.75

    # Boolean
    db_manager.set_setting("enabled", True)
    assert db_manager.get_setting("enabled") is True

    # Dictionary
    db_manager.set_setting("config", {"key": "value", "nested": {"a": 1}})
    assert db_manager.get_setting("config") == {"key": "value", "nested": {"a": 1}}

    # List
    db_manager.set_setting("items", [1, 2, 3, "four"])
    assert db_manager.get_setting("items") == [1, 2, 3, "four"]


# ============================================================================
# UNAVAILABLE DATABASE TESTS
# ============================================================================

# Port 1 refuses at once, so this is a real failed connection, not a mock.
_UNREACHABLE = "postgresql://engiai:secret@127.0.0.1:1/engiai"


@pytest.mark.unit
def test_an_unreachable_database_raises_instead_of_switching_to_sqlite(
    tmp_path, monkeypatch
):
    """The app used to open a local SQLite file here instead, and the user saw
    every conversation gone (#534). Now it says which database failed."""
    monkeypatch.chdir(tmp_path)

    with pytest.raises(DatabaseUnavailableError) as raised:
        DatabaseManager(database_url=_UNREACHABLE)

    message = str(raised.value)
    assert message.startswith(
        "Could not open the database at postgresql://engiai:***@127.0.0.1:1/engiai: "
    )
    assert "secret" not in message
    assert not (tmp_path / "data").exists()


@pytest.mark.unit
def test_a_url_that_does_not_parse_is_named_by_its_variable():
    """A malformed URL is not echoed: it may hold a password in an odd place."""
    with pytest.raises(DatabaseUnavailableError) as raised:
        DatabaseManager(database_url="not a url:secret")

    assert str(raised.value).startswith("Could not open the database at DATABASE_URL: ")
    assert "secret" not in str(raised.value).split(": ", 1)[0]


@pytest.mark.unit
def test_database_creates_directory_for_sqlite():
    """Test that DatabaseManager creates directory for file-based SQLite databases."""
    import tempfile
    from pathlib import Path

    # Create a temporary directory for testing
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a database path in a subdirectory that doesn't exist yet
        db_path = Path(tmpdir) / "test_subdir" / "test.db"
        db_url = f"sqlite:///{db_path}"

        # Verify the subdirectory doesn't exist yet
        assert not db_path.parent.exists()

        # Create the DatabaseManager
        db = DatabaseManager(database_url=db_url)

        # Verify the directory was created
        assert db_path.parent.exists()
        assert db is not None


# ============================================================================
# INTEGRATION TESTS
# ============================================================================


@pytest.mark.unit
def test_full_conversation_workflow(db_manager):
    """Test a complete conversation workflow."""
    # Create conversation
    conv_id = db_manager.create_conversation("Complete Workflow Test")

    # Add messages
    db_manager.add_message(conv_id, "user", "Hello!")
    db_manager.add_message(conv_id, "assistant", "Hi! How can I help?")
    db_manager.add_message(conv_id, "user", "I need help with optimization")

    # Save agent state
    agent_state = {
        "messages": [
            HumanMessage(content="Hello!"),
            AIMessage(content="Hi! How can I help?"),
            HumanMessage(content="I need help with optimization"),
        ]
    }
    config = {"configurable": {"thread_id": conv_id}}
    db_manager.save_conversation_state(conv_id, agent_state, config)

    # Verify everything
    conv = db_manager.get_conversation(conv_id)
    assert conv["message_count"] == 3

    messages = db_manager.get_messages(conv_id)
    assert len(messages) == 3

    state = db_manager.get_conversation_state(conv_id)
    assert len(state["agent_state"]["messages"]) == 3

    # Update name
    db_manager.update_conversation_name(conv_id, "Updated Name")
    conv = db_manager.get_conversation(conv_id)
    assert conv["name"] == "Updated Name"

    # Delete
    db_manager.delete_conversation(conv_id)
    assert db_manager.get_conversation(conv_id) is None


@pytest.mark.unit
def test_multiple_conversations_isolation(db_manager):
    """Test that multiple conversations remain isolated."""
    conv1_id = db_manager.create_conversation("Conversation 1")
    conv2_id = db_manager.create_conversation("Conversation 2")

    # Add messages to each
    db_manager.add_message(conv1_id, "user", "Message in conv 1")
    db_manager.add_message(conv2_id, "user", "Message in conv 2")

    # Verify isolation
    conv1_messages = db_manager.get_messages(conv1_id)
    conv2_messages = db_manager.get_messages(conv2_id)

    assert len(conv1_messages) == 1
    assert len(conv2_messages) == 1
    assert conv1_messages[0]["content"] == "Message in conv 1"
    assert conv2_messages[0]["content"] == "Message in conv 2"


# ============================================================================
# MESSAGE COUNT ACCURACY
# ============================================================================


@pytest.mark.unit
def test_message_count_includes_the_opening_exchange(db_manager):
    """The pair written before the conversation row exists must still count.

    Regression guard. A chat is not persisted until it has its first exchange,
    so add_message inserts the opening user and assistant messages while no
    conversation row exists -- and add_message can only increment a row that
    exists. create_conversation used to start the counter at 0, which left
    every conversation short by exactly this pair.
    """
    conv_id = "chat-written-before-its-row"
    db_manager.add_message(conv_id, "user", "hello")
    db_manager.add_message(conv_id, "assistant", "hi there")

    # Only now is the conversation itself written, as the real flow does.
    db_manager.create_conversation("Greeting", session_id=conv_id)

    conv = db_manager.get_conversation(conv_id)
    assert conv is not None
    assert conv["message_count"] == 2
    assert conv["message_count"] == len(db_manager.get_messages(conv_id))


@pytest.mark.unit
def test_message_count_keeps_counting_after_creation(db_manager):
    """Messages added after the row exists still increment normally."""
    conv_id = "chat-mixed"
    db_manager.add_message(conv_id, "user", "first")
    db_manager.create_conversation("Mixed", session_id=conv_id)
    db_manager.add_message(conv_id, "assistant", "second")
    db_manager.add_message(conv_id, "user", "third")

    conv = db_manager.get_conversation(conv_id)
    assert conv is not None
    assert conv["message_count"] == 3
    assert conv["message_count"] == len(db_manager.get_messages(conv_id))


@pytest.mark.unit
def test_recount_corrects_drifted_counts(db_manager):
    """The maintenance helper repairs rows written before the fix."""
    conv_id = db_manager.create_conversation("Drifted")
    db_manager.add_message(conv_id, "user", "one")
    db_manager.add_message(conv_id, "assistant", "two")

    # Simulate the historical drift: stored count short of the real total.
    with db_manager.get_session() as session:
        conv = session.query(Conversation).filter_by(id=conv_id).first()
        conv.message_count = 0
        session.commit()

    corrected = db_manager.recount_conversation_messages()

    assert corrected == {conv_id: (0, 2)}
    assert db_manager.get_conversation(conv_id)["message_count"] == 2


@pytest.mark.unit
def test_recount_is_idempotent(db_manager):
    """A second run reports nothing to correct."""
    conv_id = db_manager.create_conversation("Clean")
    db_manager.add_message(conv_id, "user", "one")

    assert db_manager.recount_conversation_messages() == {}
    assert db_manager.get_conversation(conv_id)["message_count"] == 1


@pytest.mark.unit
def test_recount_ignores_orphaned_messages(db_manager):
    """Messages whose conversation was deleted must not resurrect a count."""
    db_manager.add_message("no-such-conversation", "user", "orphan")
    conv_id = db_manager.create_conversation("Real")
    db_manager.add_message(conv_id, "user", "one")

    assert db_manager.recount_conversation_messages() == {}
    assert db_manager.get_conversation(conv_id)["message_count"] == 1


@pytest.mark.unit
def test_recount_preserves_updated_at(db_manager):
    """Correcting a count is maintenance and must not reorder conversations.

    get_all_conversations orders by updated_at, and load_chats_from_database
    opens the first row, so bumping every row during a recount would change
    which conversation opens at startup.

    Note this needs more than reassigning the same value: SQLAlchemy sees no
    change, omits the column from the UPDATE, and the column's onupdate fires
    anyway. The value has to be forced into the statement.
    """
    conv_id = db_manager.create_conversation("Drifted")
    db_manager.add_message(conv_id, "user", "one")
    db_manager.add_message(conv_id, "assistant", "two")

    with db_manager.get_session() as session:
        conv = session.query(Conversation).filter_by(id=conv_id).first()
        conv.message_count = 0
        session.commit()

    before = db_manager.get_conversation(conv_id)["updated_at"]
    time.sleep(0.01)

    assert db_manager.recount_conversation_messages() == {conv_id: (0, 2)}

    after = db_manager.get_conversation(conv_id)
    assert after["message_count"] == 2
    assert after["updated_at"] == before, "recount moved updated_at"


@pytest.mark.unit
def test_null_message_count_reads_as_zero(db_manager):
    """message_count is nullable, so a NULL must not reach callers.

    The column has only a Python-side default, so a row written by anything
    other than the ORM can hold NULL -- which would crash the %d formatting in
    scripts/fix_message_counts.py.
    """
    conv_id = db_manager.create_conversation("Null count")
    with db_manager.get_session() as session:
        session.query(Conversation).filter_by(id=conv_id).update(
            {"message_count": None}, synchronize_session=False
        )
        session.commit()

    assert db_manager.get_conversation(conv_id)["message_count"] == 0
    listed = {c["id"]: c["message_count"] for c in db_manager.get_all_conversations()}
    assert listed[conv_id] == 0


@pytest.mark.unit
def test_recount_repairs_a_null_message_count(db_manager):
    """A NULL count is drift like any other and gets corrected."""
    conv_id = db_manager.create_conversation("Null count")
    db_manager.add_message(conv_id, "user", "one")
    with db_manager.get_session() as session:
        session.query(Conversation).filter_by(id=conv_id).update(
            {"message_count": None}, synchronize_session=False
        )
        session.commit()

    assert db_manager.recount_conversation_messages() == {conv_id: (0, 1)}
    assert db_manager.get_conversation(conv_id)["message_count"] == 1


# ============================================================================
# INDEXES
# ============================================================================


@pytest.mark.unit
def test_new_database_gets_the_messages_index(tmp_path):
    """A freshly created schema carries the index create_all builds."""
    url = f"sqlite:///{tmp_path / 'fresh.db'}"
    db = DatabaseManager(database_url=url)

    with db.get_session() as session:
        names = {
            row[0]
            for row in session.execute(
                text("SELECT name FROM sqlite_master WHERE type='index'")
            )
        }

    assert "ix_messages_conversation_id_created_at" in names


@pytest.mark.unit
def test_index_is_added_to_a_preexisting_table(tmp_path):
    """A database that predates the index declaration still gets it.

    This is the case create_all cannot handle: it creates whole tables, never
    indexes on tables that already exist. Without _ensure_indexes, every
    database created before this change would stay unindexed forever.
    """
    from src.ui import database as database_module

    db_file = tmp_path / "legacy.db"
    url = f"sqlite:///{db_file}"

    # Build the table the way the old schema did: no index.
    legacy = create_engine(url)
    with legacy.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE messages ("
                "id INTEGER PRIMARY KEY, conversation_id VARCHAR NOT NULL, "
                "role VARCHAR NOT NULL, content TEXT NOT NULL, "
                "images JSON, suggested_prompts JSON, audio JSON, created_at DATETIME)"
            )
        )
    legacy.dispose()

    probe = create_engine(url)
    with probe.connect() as conn:
        before = {
            row[0]
            for row in conn.execute(
                text("SELECT name FROM sqlite_master WHERE type='index'")
            )
        }
    probe.dispose()
    assert "ix_messages_conversation_id_created_at" not in before

    database_module._indexes_ensured.discard(url)
    db = DatabaseManager(database_url=url)

    with db.get_session() as session:
        after = {
            row[0]
            for row in session.execute(
                text("SELECT name FROM sqlite_master WHERE type='index'")
            )
        }
    assert "ix_messages_conversation_id_created_at" in after


@pytest.mark.unit
def test_ensuring_indexes_twice_is_harmless(tmp_path):
    """Constructing a second manager against the same database does not raise."""
    from src.ui import database as database_module

    url = f"sqlite:///{tmp_path / 'twice.db'}"
    DatabaseManager(database_url=url)

    # Force the work to actually run again rather than short-circuit.
    database_module._indexes_ensured.discard(url)
    db = DatabaseManager(database_url=url)

    conv_id = db.create_conversation("Still working")
    db.add_message(conv_id, "user", "hello")
    assert len(db.get_messages(conv_id)) == 1


@pytest.mark.unit
def test_the_e2e_suite_resets_every_table():
    """A table the e2e reset misses carries one test's rows into the next.

    Read from the source, since importing tests/e2e/conftest.py needs Playwright.
    """
    import ast
    from pathlib import Path

    from src.ui.database import Base

    conftest = Path(__file__).parents[1] / "e2e" / "conftest.py"
    [assignment] = [
        node
        for node in ast.parse(conftest.read_text()).body
        if isinstance(node, ast.Assign)
        and any(getattr(t, "id", None) == "_MUTABLE_TABLES" for t in node.targets)
    ]

    assert set(ast.literal_eval(assignment.value)) == set(Base.metadata.tables)
