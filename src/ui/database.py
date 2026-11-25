"""Database module for managing chat conversations with PostgreSQL."""

import logging
import os
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages.base import BaseMessage
from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Index,
    Integer,
    LargeBinary,
    Row,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    func,
    inspect,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.orm.attributes import flag_modified

logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

_MESSAGES_CONVERSATION_INDEX = "ix_messages_conversation_id_created_at"

# Databases whose indexes have already been checked this process, keyed by
# engine URL. Keyed rather than a bare boolean because DatabaseManager has a
# PostgreSQL path and a SQLite fallback: a flag set by one would skip the check
# for the other, and for test databases.
_indexes_ensured: set[str] = set()

# Columns added to ``messages`` after databases already existed. create_all()
# only creates missing tables, so _ensure_columns adds these to an older one.
# Each must be nullable, since existing rows get NULL.
_ADDED_MESSAGE_COLUMNS = {
    "activity": "JSON",
    "feedback": "INTEGER",
    "model": "VARCHAR(200)",
    "charts": "JSON",
    "cad": "JSON",
}
_columns_ensured: set[str] = set()


def _utc_now() -> datetime:
    """Return a naive UTC datetime.

    Replaces the deprecated ``datetime.utcnow()`` while preserving the naive-UTC
    semantics expected by our ``DateTime`` (non-timezone-aware) columns.
    """
    return datetime.now(UTC).replace(tzinfo=None)


class Base(DeclarativeBase):
    """Base class for SQLAlchemy models."""


def _serialize_messages(messages: list[BaseMessage]) -> list[dict]:
    """Convert LangChain messages to JSON-serializable dictionaries.

    Args:
        messages: List of LangChain message objects

    Returns:
        List of dictionaries that can be serialized to JSON
    """
    serialized = []
    for msg in messages:
        msg_dict: dict[str, Any] = {
            "type": msg.__class__.__name__,
            "content": msg.content,
        }

        # Add additional fields if present
        if hasattr(msg, "additional_kwargs") and msg.additional_kwargs:
            msg_dict["additional_kwargs"] = msg.additional_kwargs
        if hasattr(msg, "response_metadata") and msg.response_metadata:
            msg_dict["response_metadata"] = msg.response_metadata
        if hasattr(msg, "id"):
            msg_dict["id"] = msg.id
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            msg_dict["tool_calls"] = msg.tool_calls
        if hasattr(msg, "tool_call_id") and msg.tool_call_id:
            msg_dict["tool_call_id"] = msg.tool_call_id
        if hasattr(msg, "name") and msg.name:
            msg_dict["name"] = msg.name

        serialized.append(msg_dict)

    return serialized


def _deserialize_messages(messages_data: list[dict[Any, Any]]) -> list[BaseMessage]:
    """Convert dictionaries back to LangChain message objects.

    Args:
        messages_data: List of message dictionaries

    Returns:
        List of LangChain message objects
    """
    messages: list[BaseMessage] = []
    for msg_dict in messages_data:
        msg_type = msg_dict.get("type", "HumanMessage")
        content = msg_dict.get("content", "")

        # Create the appropriate message type
        msg: BaseMessage
        if msg_type == "HumanMessage":
            msg = HumanMessage(content=content)
        elif msg_type == "AIMessage":
            msg = AIMessage(content=content)
        elif msg_type == "ToolMessage":
            msg = ToolMessage(
                content=content, tool_call_id=msg_dict.get("tool_call_id", "")
            )
        else:
            # Default to HumanMessage for unknown types
            msg = HumanMessage(content=content)

        # Restore additional fields if present
        if "id" in msg_dict and msg_dict["id"] is not None:
            msg.id = str(msg_dict["id"])
        if "additional_kwargs" in msg_dict:
            msg.additional_kwargs = dict(msg_dict["additional_kwargs"])
        if "response_metadata" in msg_dict:
            msg.response_metadata = dict(msg_dict["response_metadata"])
        if "tool_calls" in msg_dict and hasattr(msg, "tool_calls"):
            msg.tool_calls = msg_dict["tool_calls"]
        if "name" in msg_dict and hasattr(msg, "name") and msg_dict["name"] is not None:
            msg.name = str(msg_dict["name"])

        messages.append(msg)

    return messages


# Every column states its nullability, so the annotation never decides it: the
# schema is what it was when these used bare Column(). A few columns are
# nullable in the schema but always filled by a default (created_at,
# updated_at, counters, flags); they are annotated without None, which holds
# for every row the app writes. Making them NOT NULL would need a migration.
# JSON columns hold lists or dicts depending on the column, so they are Any.


class Conversation(Base):
    """Model for storing conversation metadata."""

    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String, primary_key=True)  # UUID as session_id
    name: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=True, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=True, default=_utc_now, onupdate=_utc_now
    )
    message_count: Mapped[int] = mapped_column(Integer, nullable=True, default=0)
    pinned: Mapped[bool] = mapped_column(Boolean, nullable=True, default=False)
    # Voice name (e.g. "George" for ElevenLabs, "alloy" for OpenAI, "Kore" for Google)
    voice_id: Mapped[str | None] = mapped_column(String, nullable=True)
    # Voice provider: "elevenlabs", "openai" or "google"
    voice_provider: Mapped[str | None] = mapped_column(String, nullable=True)


class Message(Base):
    """Model for storing individual messages in conversations."""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # Foreign key to conversation
    conversation_id: Mapped[str] = mapped_column(String, nullable=False)
    role: Mapped[str] = mapped_column(String, nullable=False)  # 'user' or 'assistant'
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # List of image data (base64 encoded)
    images: Mapped[Any] = mapped_column(JSON, nullable=True)
    # List of suggested follow-up prompts
    suggested_prompts: Mapped[Any] = mapped_column(JSON, nullable=True)
    # Audio data (base64 encoded) for voice messages
    audio: Mapped[Any] = mapped_column(JSON, nullable=True)
    # What the run did: summary and steps (src/ui/activity.py)
    activity: Mapped[Any] = mapped_column(JSON, nullable=True)
    # The user's rating of an answer: 1 thumbs up, 0 thumbs down, NULL unrated
    feedback: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # The model that wrote the answer
    model: Mapped[str | None] = mapped_column(String(200), nullable=True)
    # Convergence charts (src/ui/charts.py)
    charts: Mapped[Any] = mapped_column(JSON, nullable=True)
    # Parts the answer made or changed (src/ui/cad_card.py)
    cad: Mapped[Any] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=True, default=_utc_now
    )

    # get_messages filters on conversation_id and orders by created_at, so the
    # index covers both. create_all() builds this on new databases; existing
    # ones are handled by _ensure_indexes, because create_all does not add
    # indexes to tables that already exist.
    __table_args__ = (
        Index(_MESSAGES_CONVERSATION_INDEX, "conversation_id", "created_at"),
    )


class ConversationState(Base):
    """Model for storing agent state as JSON."""

    __tablename__ = "conversation_states"

    conversation_id: Mapped[str] = mapped_column(String, primary_key=True)
    # Store agent messages as JSON
    agent_state: Mapped[Any] = mapped_column(JSON, nullable=False)
    config: Mapped[Any] = mapped_column(JSON, nullable=False)  # Store LangGraph config
    # Boolean as int
    waiting_for_confirmation: Mapped[int] = mapped_column(
        Integer, nullable=True, default=0
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=True, default=_utc_now, onupdate=_utc_now
    )


class Settings(Base):
    """Model for storing user settings."""

    __tablename__ = "settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    key: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    # Store any type of value as JSON
    value: Mapped[Any] = mapped_column(JSON, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=True, default=_utc_now, onupdate=_utc_now
    )


# --- Parametric parts (src/cad/store.py reads and writes these) -----------------------------


class CadPart(Base):
    """A parametric part made in a conversation; its versions hold the specs."""

    __tablename__ = "cad_parts"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    conversation_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    current_version: Mapped[int] = mapped_column(Integer, nullable=False)
    created_by: Mapped[str] = mapped_column(String, nullable=False)  # "user" or "agent"
    # The last event the agent has been told about: user edits after it are news.
    agent_synced_event_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # reserved for parts made from a design
    source: Mapped[Any] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=True, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=True, default=_utc_now, onupdate=_utc_now
    )


class CadPartVersion(Base):
    """One state of a part. Never changed: an undo or a restore adds a version."""

    __tablename__ = "cad_part_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    part_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    # create, edit, undo, restore or accept
    origin: Mapped[str] = mapped_column(String, nullable=False)
    # the version it was made from
    parent_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # an undo's or restore's source
    restores_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    spec: Mapped[Any] = mapped_column(JSON, nullable=False)
    spec_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    geometry_key: Mapped[str] = mapped_column(String(64), nullable=False)
    metrics: Mapped[Any] = mapped_column(JSON, nullable=False)
    # who wrote the spec: "user" or "agent"
    actor: Mapped[str] = mapped_column(String, nullable=False)
    # "user" for an accepted proposal
    approved_by: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=True, default=_utc_now
    )

    __table_args__ = (
        UniqueConstraint("part_id", "version", name="uq_cad_part_versions_version"),
    )


class CadPartEvent(Base):
    """Append-only log of everything done to parts, for the part card and studies."""

    __tablename__ = "cad_part_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    # None for a failed create
    part_id: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    kind: Mapped[str] = mapped_column(String, nullable=False)
    # "user", "agent" or "system"
    actor: Mapped[str] = mapped_column(String, nullable=False)
    # the version it made, if any
    version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # the version it was made from
    base_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    proposal_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # the edit operations, as given
    changes: Mapped[Any] = mapped_column(JSON, nullable=True)
    # what changed, one line each
    diff: Mapped[Any] = mapped_column(JSON, nullable=True)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[Any] = mapped_column(JSON, nullable=True)
    # the edit mode in force: apply or propose
    mode: Mapped[str | None] = mapped_column(String, nullable=True)
    model: Mapped[str | None] = mapped_column(String(200), nullable=True)
    message_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    client_session: Mapped[str | None] = mapped_column(String, nullable=True)
    elapsed_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    spec_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=True, default=_utc_now
    )


class CadProposal(Base):
    """A change the agent proposed, waiting for the user to accept or reject it."""

    __tablename__ = "cad_proposals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    part_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    conversation_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    base_version: Mapped[int] = mapped_column(Integer, nullable=False)
    spec: Mapped[Any] = mapped_column(JSON, nullable=False)
    spec_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    geometry_key: Mapped[str] = mapped_column(String(64), nullable=False)
    metrics: Mapped[Any] = mapped_column(JSON, nullable=False)
    changes: Mapped[Any] = mapped_column(JSON, nullable=True)
    diff: Mapped[Any] = mapped_column(JSON, nullable=True)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    # pending, accepted, rejected, superseded (by a newer one) or stale (the part moved on)
    status: Mapped[str] = mapped_column(String, nullable=False)
    model: Mapped[str | None] = mapped_column(String(200), nullable=True)
    resolved_by: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=True, default=_utc_now
    )
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class CadDesign(Base):
    """An optimized design a part is built from, copied in from its .npy file.

    Copied so a part never depends on a file: outputs/ can be cleared from
    Settings. ``design_id`` is a hash of the array, which specs refer to.
    """

    __tablename__ = "cad_designs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    design_id: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    problem: Mapped[str] = mapped_column(String, nullable=False)
    # the array, as np.save writes it
    data: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    # what it was optimized under
    conditions: Mapped[Any] = mapped_column(JSON, nullable=True)
    source_path: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=True, default=_utc_now
    )

    __table_args__ = (
        UniqueConstraint("conversation_id", "design_id", name="uq_cad_designs_design"),
    )


def canvas_scene_key(conversation_id: str) -> str:
    """Settings key holding a conversation's whiteboard scene."""
    return f"canvas_scene:{conversation_id}"


class DatabaseManager:
    """Manager class for database operations."""

    def __init__(self, database_url: str | None = None):
        """Initialize database connection.

        Args:
            database_url: PostgreSQL connection URL. If None, uses DATABASE_URL env var
                         or falls back to SQLite for development
        """
        if database_url is None:
            database_url = os.getenv(
                "DATABASE_URL",
                "sqlite:///data/conversations.db",  # Fallback to SQLite
            )

        # Ensure directory exists for file-based SQLite databases
        if database_url.startswith("sqlite:///") and not database_url.endswith(
            ":memory:"
        ):
            db_path = database_url.replace("sqlite:///", "")
            db_dir = Path(db_path).parent
            if str(db_dir) not in ("", ".") and not db_dir.exists():
                db_dir.mkdir(parents=True, exist_ok=True)

        # Try to connect and create tables
        try:
            self.engine = create_engine(database_url, echo=False)
            self.SessionLocal = sessionmaker(bind=self.engine)

            # Create tables if they don't exist
            # Handle race condition where multiple processes try to create tables simultaneously
            try:
                Base.metadata.create_all(self.engine)
            except Exception as create_error:
                # Check if it's a "table already exists" error (race condition)
                error_msg = str(create_error).lower()
                if "already exists" in error_msg:
                    logger.debug(
                        "Tables already exist (likely created by another process). Continuing..."
                    )
                else:
                    # Re-raise if it's a different error
                    raise

            self._ensure_columns()
            self._ensure_indexes()
        except Exception as e:
            # If PostgreSQL fails (permissions, connection, etc), fall back to SQLite
            logger.warning(
                f"Could not connect to database ({e}). Falling back to SQLite."
            )
            sqlite_url = "sqlite:///data/conversations.db"

            # Ensure directory exists for fallback SQLite database
            db_path = sqlite_url.replace("sqlite:///", "")
            db_dir = Path(db_path).parent
            if str(db_dir) not in ("", ".") and not db_dir.exists():
                db_dir.mkdir(parents=True, exist_ok=True)

            self.engine = create_engine(sqlite_url, echo=False)
            self.SessionLocal = sessionmaker(bind=self.engine)

            # Handle race condition for fallback SQLite as well
            try:
                Base.metadata.create_all(self.engine)
            except Exception as create_error:
                error_msg = str(create_error).lower()
                if "already exists" in error_msg:
                    logger.debug(
                        "Tables already exist (likely created by another process). Continuing..."
                    )
                else:
                    raise

            self._ensure_columns()
            self._ensure_indexes()

    def _ensure_columns(self) -> None:
        """Add columns missing from an already-existing ``messages`` table.

        Unlike a missing index, this is not optional: the model maps the column,
        so every query on an older table fails until it exists. It still never
        raises, because a raise here sends the constructor to its SQLite
        fallback, and the user's conversations would seem to vanish. The
        failure is logged instead, and the queries then fail naming the column.
        """
        url = str(self.engine.url)
        if url in _columns_ensured:
            return

        try:
            existing = {
                column["name"]
                for column in inspect(self.engine).get_columns("messages")
            }
            with self.engine.begin() as connection:
                for name, sql_type in _ADDED_MESSAGE_COLUMNS.items():
                    if name not in existing:
                        connection.execute(
                            text(f"ALTER TABLE messages ADD COLUMN {name} {sql_type}")
                        )
                        logger.info("Added column messages.%s", name)
            _columns_ensured.add(url)
        except Exception:
            logger.exception(
                "Could not add %s to the messages table; loading messages will "
                "fail until it exists",
                ", ".join(_ADDED_MESSAGE_COLUMNS),
            )

    def _ensure_indexes(self) -> None:
        """Create indexes missing from an already-existing schema.

        ``Base.metadata.create_all`` only creates whole tables, so a database
        that predates an index declaration never gets it. ``CREATE INDEX IF NOT
        EXISTS`` is supported by both PostgreSQL and SQLite and is idempotent,
        so this is safe to run repeatedly; it is skipped after the first check
        per engine URL simply to avoid a catalog lookup on every construction.

        Never fatal: an index is an optimisation, and a database the app can
        otherwise use should not be rejected because one could not be created
        (a read-only role, for instance).
        """
        url = str(self.engine.url)
        if url in _indexes_ensured:
            return

        try:
            with self.engine.begin() as connection:
                connection.execute(
                    text(
                        f"CREATE INDEX IF NOT EXISTS {_MESSAGES_CONVERSATION_INDEX} "
                        "ON messages (conversation_id, created_at)"
                    )
                )
            _indexes_ensured.add(url)
        except Exception:
            logger.warning(
                "Could not ensure index %s; queries still work, just slower",
                _MESSAGES_CONVERSATION_INDEX,
                exc_info=True,
            )

    def get_session(self) -> Session:
        """Get a new database session."""
        return self.SessionLocal()

    def create_conversation(
        self,
        name: str,
        session_id: str | None = None,
        voice_id: str | None = None,
        voice_provider: str | None = None,
    ) -> str:
        """Create a new conversation.

        Args:
            name: Name of the conversation
            session_id: Optional UUID for the conversation. Auto-generated if None
            voice_id: Optional voice name (e.g., "George" for ElevenLabs, "alloy" for OpenAI)
            voice_provider: Optional voice provider ("elevenlabs" or "openai")

        Returns:
            The conversation ID (UUID)
        """
        if session_id is None:
            session_id = str(uuid.uuid4())

        with self.get_session() as session:
            # Count messages that already exist for this id rather than starting
            # at 0. A conversation is deliberately not written to the database
            # until it has its first exchange (see create_new_chat), so by the
            # time we get here the opening user and assistant messages are
            # already in `messages` -- and add_message could not count them,
            # because it can only increment a conversation row that exists.
            # Starting at 0 left every conversation short by exactly that
            # opening pair.
            existing_messages = (
                session.query(func.count(Message.id))
                .filter(Message.conversation_id == session_id)
                .scalar()
                or 0
            )

            conversation = Conversation(
                id=session_id,
                name=name,
                created_at=_utc_now(),
                message_count=existing_messages,
                voice_id=voice_id,
                voice_provider=voice_provider,
            )
            session.add(conversation)

            # Initialize empty state
            state = ConversationState(
                conversation_id=session_id,
                agent_state={"messages": []},
                config={"configurable": {"thread_id": session_id}},
                waiting_for_confirmation=0,
            )
            session.add(state)

            session.commit()

        return session_id

    def get_all_conversations(self) -> list[dict[str, Any]]:
        """Get all conversations ordered by pinned first, then by updated time (newest first).

        Returns:
            List of conversation dictionaries
        """
        with self.get_session() as session:
            conversations = (
                session.query(Conversation)
                .order_by(Conversation.pinned.desc(), Conversation.updated_at.desc())
                .all()
            )

            return [
                {
                    "id": conv.id,
                    "name": conv.name,
                    "created_at": conv.created_at,
                    "updated_at": conv.updated_at,
                    "message_count": int(conv.message_count or 0),
                    "pinned": conv.pinned,
                    "voice_id": conv.voice_id,
                    "voice_provider": conv.voice_provider,
                }
                for conv in conversations
            ]

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        """Get a specific conversation by ID.

        Args:
            conversation_id: The conversation UUID

        Returns:
            Conversation dictionary or None if not found
        """
        with self.get_session() as session:
            conv = session.query(Conversation).filter_by(id=conversation_id).first()
            if conv:
                return {
                    "id": conv.id,
                    "name": conv.name,
                    "created_at": conv.created_at,
                    "updated_at": conv.updated_at,
                    "message_count": int(conv.message_count or 0),
                    "pinned": conv.pinned,
                    "voice_id": conv.voice_id,
                    "voice_provider": conv.voice_provider,
                }
        return None

    def add_message(  # noqa: PLR0913
        self,
        conversation_id: str,
        role: str,
        content: str,
        suggested_prompts: list[str] | None = None,
        attachments: dict[str, Any] | None = None,
        activity: dict[str, Any] | None = None,
        model: str | None = None,
        charts: list[dict[str, Any]] | None = None,
        cad: list[dict[str, Any]] | None = None,
    ) -> int:
        """Add a message to a conversation and return its id.

        Args:
            conversation_id: The conversation UUID
            role: 'user' or 'assistant'
            content: Message content
            suggested_prompts: Optional list of suggested follow-up prompts
            attachments: Optional dict with 'images' (list of dicts with 'data' and 'type')
                        and/or 'audio' (dict with 'data' and 'format') keys
            activity: Optional record of the run behind an assistant message,
                      as returned by ``ActivityTracker.finish``
            model: The model that wrote an assistant message, so its rating
                   can be told apart from other models'
            charts: Charts drawn under an assistant message, as built by
                    ``src.ui.charts.convergence_charts``
            cad: The parts the answer made or changed, as ``src.ui.cad_card``
                 records them
        """
        # Extract images and audio from attachments dict
        images = attachments.get("images") if attachments else None
        audio = attachments.get("audio") if attachments else None

        with self.get_session() as session:
            message = Message(
                conversation_id=conversation_id,
                role=role,
                content=content,
                suggested_prompts=suggested_prompts,
                images=images,
                audio=audio,
                activity=activity,
                model=model,
                charts=charts,
                cad=cad,
            )
            session.add(message)

            # Update conversation message count and timestamp
            conv = session.query(Conversation).filter_by(id=conversation_id).first()
            if conv:
                conv.message_count = int((conv.message_count or 0) + 1)
                conv.updated_at = _utc_now()
            else:
                # Expected for the opening exchange of a new chat, which is
                # written before the conversation row exists; create_conversation
                # picks these up by counting. Logged so that an unexpected
                # occurrence (an orphaned write) is visible rather than silent.
                logger.debug(
                    "add_message: no conversation row for %s yet; "
                    "message_count will be set when it is created",
                    conversation_id,
                )

            session.commit()
            return message.id

    def recount_conversation_messages(self) -> dict[str, tuple[int, int]]:
        """Reset every conversation's message_count to its real message total.

        Idempotent maintenance helper for databases written before
        create_conversation counted the opening exchange. Returns only the rows
        it changed, mapping conversation id to ``(stored_before, corrected_to)``.
        """
        corrected: dict[str, tuple[int, int]] = {}

        with self.get_session() as session:
            # Bound to a typed local first. `query()` mixing a column with
            # `func.count()` yields rows typed `Row[Never, int]`, and mypy
            # cannot solve that `Never` into a name, so unpacking it straight
            # into a comprehension asks for an annotation there is nowhere to
            # put. Naming the rows gives the annotation a home.
            counted_rows: Sequence[Row[Any, int]] = (
                session.query(Message.conversation_id, func.count(Message.id))
                .group_by(Message.conversation_id)
                .all()
            )
            actual_counts: dict[str, int] = {
                str(conversation_id): int(count)
                for conversation_id, count in counted_rows
            }

            for conv in session.query(Conversation).all():
                actual = actual_counts.get(conv.id, 0)
                stored = int(conv.message_count or 0)
                if stored != actual:
                    corrected[conv.id] = (stored, actual)

                    # Correcting a count is maintenance, not conversation
                    # activity, so updated_at must not move: get_all_conversations
                    # orders by it, and bumping every row would change which
                    # conversation opens at startup.
                    #
                    # Reassigning the same value is not enough on its own --
                    # SQLAlchemy sees no change, leaves the column out of the
                    # UPDATE, and the column's onupdate fires anyway. Marking it
                    # modified forces the original value into the statement.
                    previous_updated_at = conv.updated_at
                    conv.message_count = actual
                    conv.updated_at = previous_updated_at
                    flag_modified(conv, "updated_at")

            session.commit()

        return corrected

    def get_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        """Get all messages for a conversation.

        Args:
            conversation_id: The conversation UUID

        Returns:
            List of message dictionaries
        """
        with self.get_session() as session:
            messages = (
                session.query(Message)
                .filter_by(conversation_id=conversation_id)
                .order_by(Message.created_at)
                .all()
            )

            return [
                {
                    "id": msg.id,
                    "role": msg.role,
                    "content": msg.content,
                    "created_at": msg.created_at,
                    "suggested_prompts": msg.suggested_prompts,
                    "images": msg.images,
                    "audio": msg.audio,
                    "activity": msg.activity,
                    "feedback": msg.feedback,
                    "model": msg.model,
                    "charts": msg.charts,
                    "cad": msg.cad,
                }
                for msg in messages
            ]

    def set_message_feedback(self, message_id: int, feedback: int | None) -> None:
        """Rate an answer: 1 thumbs up, 0 thumbs down, None to clear the rating."""
        with self.get_session() as session:
            message = session.query(Message).filter_by(id=message_id).first()
            if message:
                message.feedback = feedback
                session.commit()

    def get_rated_answers(self) -> list[dict[str, Any]]:
        """Every rated answer's rating, model and activity record, for the totals."""
        with self.get_session() as session:
            rows: list[Any] = (
                session.query(Message.feedback, Message.model, Message.activity)
                .filter(Message.feedback.isnot(None))
                .all()
            )
            return [
                {"feedback": feedback, "model": model, "activity": activity}
                for feedback, model, activity in rows
            ]

    def save_conversation_state(
        self,
        conversation_id: str,
        agent_state: dict,
        config: dict,
        waiting_for_confirmation: bool = False,
    ) -> None:
        """Save or update the agent state for a conversation.

        Args:
            conversation_id: The conversation UUID
            agent_state: LangGraph agent state dictionary
            config: LangGraph config dictionary
            waiting_for_confirmation: Whether waiting for user confirmation
        """
        with self.get_session() as session:
            # Serialize LangChain messages to JSON-compatible format
            serializable_state = agent_state.copy()
            if "messages" in serializable_state:
                serializable_state["messages"] = _serialize_messages(
                    serializable_state["messages"]
                )

            state = (
                session.query(ConversationState)
                .filter_by(conversation_id=conversation_id)
                .first()
            )

            if state:
                # Update existing state
                state.agent_state = serializable_state
                state.config = config
                state.waiting_for_confirmation = 1 if waiting_for_confirmation else 0
                state.updated_at = _utc_now()
            else:
                # Create new state
                state = ConversationState(
                    conversation_id=conversation_id,
                    agent_state=serializable_state,
                    config=config,
                    waiting_for_confirmation=1 if waiting_for_confirmation else 0,
                )
                session.add(state)

            session.commit()

    def get_conversation_state(self, conversation_id: str) -> dict[str, Any] | None:
        """Get the agent state for a conversation.

        Args:
            conversation_id: The conversation UUID

        Returns:
            Dictionary with agent_state, config, and waiting_for_confirmation
        """
        with self.get_session() as session:
            state = (
                session.query(ConversationState)
                .filter_by(conversation_id=conversation_id)
                .first()
            )

            if state:
                # Deserialize messages back to LangChain objects
                agent_state = dict(state.agent_state)
                messages_data = agent_state.get("messages")
                if messages_data:
                    agent_state["messages"] = _deserialize_messages(messages_data)

                return {
                    "agent_state": agent_state,
                    "config": state.config,
                    "waiting_for_confirmation": bool(state.waiting_for_confirmation),
                }
        return None

    def delete_conversation(self, conversation_id: str) -> None:
        """Delete a conversation and all its messages.

        Args:
            conversation_id: The conversation UUID
        """
        with self.get_session() as session:
            # Delete messages
            session.query(Message).filter_by(conversation_id=conversation_id).delete()

            # Delete state
            session.query(ConversationState).filter_by(
                conversation_id=conversation_id
            ).delete()

            # Delete conversation
            session.query(Conversation).filter_by(id=conversation_id).delete()

            # Delete the whiteboard scene. Scenes live in the Settings KV table
            # rather than a column on ConversationState -- there is no Alembic
            # here, and create_all() does not alter existing tables -- so
            # nothing cascades and they would otherwise be orphaned forever.
            session.query(Settings).filter_by(
                key=canvas_scene_key(conversation_id)
            ).delete()

            # Parts, which have no foreign keys to cascade along either.
            part_rows: list[Any] = (
                session.query(CadPart.id)
                .filter_by(conversation_id=conversation_id)
                .all()
            )
            part_ids = [row.id for row in part_rows]
            if part_ids:
                session.query(CadPartVersion).filter(
                    CadPartVersion.part_id.in_(part_ids)
                ).delete(synchronize_session=False)
            for table in (CadProposal, CadPartEvent, CadPart, CadDesign):
                session.query(table).filter_by(conversation_id=conversation_id).delete()

            session.commit()

        if part_ids:
            from src.cad.files import remove_part_files  # noqa: PLC0415

            remove_part_files(part_ids)

    def update_conversation_name(self, conversation_id: str, name: str) -> None:
        """Update a conversation's name.

        Args:
            conversation_id: The conversation UUID
            name: New name for the conversation
        """
        with self.get_session() as session:
            conv = session.query(Conversation).filter_by(id=conversation_id).first()
            if conv:
                conv.name = name
                conv.updated_at = _utc_now()
                session.commit()

    def update_conversation_voice(
        self,
        conversation_id: str,
        voice_id: str | None,
        voice_provider: str | None = None,
    ) -> None:
        """Update a conversation's voice selection.

        Args:
            conversation_id: The conversation UUID
            voice_id: Voice name (e.g. "George", "alloy", "Kore") or None
            voice_provider: Voice provider ("elevenlabs", "openai" or "google") or None
        """
        with self.get_session() as session:
            conv = session.query(Conversation).filter_by(id=conversation_id).first()
            if conv:
                conv.voice_id = voice_id
                if voice_provider is not None:
                    conv.voice_provider = voice_provider
                conv.updated_at = _utc_now()
                session.commit()

    def get_setting(self, key: str, default: Any = None) -> Any:
        """Get a setting value by key.

        Args:
            key: Setting key
            default: Default value if setting not found

        Returns:
            The setting value or default
        """
        with self.get_session() as session:
            setting = session.query(Settings).filter_by(key=key).first()
            if setting:
                return setting.value
        return default

    def set_setting(self, key: str, value: Any) -> None:
        """Set a setting value.

        Args:
            key: Setting key
            value: Setting value (will be JSON serialized)
        """
        with self.get_session() as session:
            setting = session.query(Settings).filter_by(key=key).first()

            if setting:
                # Update existing setting
                setting.value = value
                setting.updated_at = _utc_now()
            else:
                # Create new setting
                setting = Settings(key=key, value=value)
                session.add(setting)

            session.commit()

    def toggle_pin_conversation(self, conversation_id: str) -> bool:
        """Toggle the pinned status of a conversation.

        Args:
            conversation_id: The conversation UUID

        Returns:
            The new pinned status (True if now pinned, False if now unpinned)
        """
        with self.get_session() as session:
            conv = session.query(Conversation).filter_by(id=conversation_id).first()
            if conv:
                new_status = not conv.pinned
                conv.pinned = new_status
                session.commit()
                return new_status
        return False
