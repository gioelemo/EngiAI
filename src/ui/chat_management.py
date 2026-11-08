"""
Chat management functions for the Streamlit UI.

Handles chat creation, switching, deletion, and state management.
"""

import datetime
import logging
import re
import uuid
from typing import Any

import streamlit as st
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

from config import config
from src.agents.supervisor_agent import SupervisorAgent
from src.ui.database import DatabaseManager, canvas_scene_key

logger = logging.getLogger(__name__)

# Marks a failure to list conversations at all, as opposed to a failure to load
# one particular chat (where `chat_load_error` holds that chat's id).
_CHAT_LIST_LOAD_ERROR = "__conversation_list__"

# The title a chat gets before its first message ("New Chat 3"; "Chat 3" in
# older versions). Only this is replaced by a generated title.
_PLACEHOLDER_TITLE = re.compile(r"(?:New Chat|Chat) \d+")


def get_selected_model() -> str:
    """Return the model selected for this browser session."""
    selected = st.session_state.get("selected_llm_model", config.llm_model)
    if selected not in config.llm_model_options:
        selected = config.llm_model
        st.session_state.selected_llm_model = selected
    return selected


def select_model(model_name: str) -> bool:
    """Select a model and invalidate this session's cached supervisor.

    Returns True when the selection changed. A pending human confirmation must
    stay attached to the agent that raised it, so model changes are deferred
    until that interaction has been resolved.
    """
    if model_name not in config.llm_model_options:
        raise ValueError(f"Model is not enabled for this deployment: {model_name}")
    if st.session_state.get("waiting_for_confirmation", False):
        return False
    if model_name == get_selected_model():
        return False

    st.session_state.selected_llm_model = model_name
    st.session_state.agent = None
    st.session_state.agent_model = None
    return True


# How the sidebar names a provider, and which ones run on this machine rather
# than as a paid cloud API. A provider missing here still works; it is shown
# under its LangChain name.
_PROVIDER_NAMES = {
    "anthropic": "Anthropic",
    "google_genai": "Google",
    "ollama": "Ollama",
    "openai": "OpenAI",
    "openrouter": "OpenRouter",
}
_LOCAL_PROVIDERS = {"ollama"}


def _known_providers() -> set[str]:
    """The provider prefixes ``init_chat_model`` recognises.

    Read from LangChain because a model string whose prefix is not one of these
    is not rejected: LangChain guesses a provider from the model name instead.
    ``gpt-oss:20b``, missing its ``ollama:`` prefix, goes to OpenAI that way.
    The list is private, so fall back to the names above if it moves.
    """
    try:
        from langchain.chat_models.base import (  # noqa: PLC0415
            _BUILTIN_PROVIDERS,
        )
    except ImportError:
        return set(_PROVIDER_NAMES)
    return set(_BUILTIN_PROVIDERS)


def _split_provider(model_name: str) -> tuple[str | None, str]:
    """Split ``provider:model``, but only on a provider LangChain knows."""
    provider, separator, model = model_name.partition(":")
    if separator and provider in _known_providers():
        return provider, model
    return None, model_name


def _utc_to_local(moment: datetime.datetime | None) -> datetime.datetime | None:
    """Convert the database's naive UTC to the naive local time chats use.

    A chat made this session gets ``datetime.datetime.now()``, which is local,
    while the database stores naive UTC. Mixed, they sort a little off and, near
    midnight, land in the wrong "Today"/"Yesterday" group of the chat list.
    """
    if moment is None:
        return None
    return moment.replace(tzinfo=datetime.UTC).astimezone().replace(tzinfo=None)


ChatItem = tuple[str, dict[str, Any]]

# How many days back each date group of the chat list reaches. Older chats are
# grouped by month.
_RECENT_GROUPS = (
    ("Today", 0),
    ("Yesterday", 1),
    ("Previous 7 days", 7),
    ("Previous 30 days", 30),
)


def _date_group(created: datetime.datetime, now: datetime.datetime) -> str:
    days = (now.date() - created.date()).days
    for label, reach in _RECENT_GROUPS:
        if days <= reach:
            return label
    return f"{created:%B %Y}"


def group_chats(
    chats: list[ChatItem], query: str, now: datetime.datetime
) -> list[tuple[str, list[ChatItem]]]:
    """Filter the chat list by ``query`` and group it for the sidebar.

    Pinned chats come first, then the rest by when they were started: Today,
    Yesterday, Previous 7 days, Previous 30 days, then one group per month.
    Newest first throughout. A chat matches when every word of the query is in
    its title, ignoring case. Empty groups are left out.
    """
    terms = query.lower().split()
    matching = [
        item for item in chats if all(t in item[1]["title"].lower() for t in terms)
    ]
    matching.sort(key=lambda item: item[1].get("created_at") or now, reverse=True)

    groups: dict[str, list[ChatItem]] = {}
    for item in matching:
        label = (
            "Pinned"
            if item[1].get("pinned")
            else _date_group(item[1].get("created_at") or now, now)
        )
        groups.setdefault(label, []).append(item)

    # Pinned first; the date groups already arrive in order, newest first.
    pinned = groups.pop("Pinned", None)
    ordered = list(groups.items())
    return [("Pinned", pinned), *ordered] if pinned else ordered


def model_option_label(model_name: str) -> str:
    """Return a deployment-configured label or a readable model identifier."""
    return config.llm_model_labels.get(model_name, _split_provider(model_name)[1])


def describe_model(model_name: str) -> tuple[str, str]:
    """An icon and one line saying where ``model_name`` runs, for the sidebar.

    Whether a model is local or a cloud API is the thing to know before sending
    a prompt: on the shared lab machine one costs money and leaves the machine,
    the other does neither.
    """
    provider, _ = _split_provider(model_name)
    if provider is None:
        return (
            ":material/warning:",
            "Unknown provider, so LangChain guesses one. Add a prefix such as "
            "`ollama:` in `LLM_MODEL_OPTIONS`.",
        )
    name = _PROVIDER_NAMES.get(provider, provider)
    if provider in _LOCAL_PROVIDERS:
        return ":material/computer:", f"Local · {name} — runs on this machine"
    return ":material/cloud:", f"Cloud · {name} — API usage applies"


def create_supervisor(model_name: str | None = None) -> SupervisorAgent:
    """Create a SupervisorAgent.

    Conversations are kept apart by the ``thread_id`` in each chat's config
    rather than by holding separate agents, so one instance serves the whole
    session -- see :func:`ensure_agent`, which is what callers should use.

    Returns:
        New SupervisorAgent instance
    """
    logger.info("Creating SupervisorAgent")

    # Each sub-agent (RAG, ArXiv) uses MMORE, which provides shared knowledge
    return SupervisorAgent(model_name=model_name or get_selected_model())


_supervisor_state: dict[str, str | None] = {"init_error": None}


def get_supervisor_init_error() -> str | None:
    """Return the last SupervisorAgent initialization error message, or None."""
    return _supervisor_state["init_error"]


def _try_create_supervisor(model_name: str) -> "SupervisorAgent | None":
    """Create a SupervisorAgent, returning None if initialization fails (e.g. missing API key).

    Short-circuits after the first failure to avoid repeated attempts and log spam
    when loading many conversations from the database.
    """
    if _supervisor_state["init_error"] is not None:
        return None
    try:
        return create_supervisor(model_name)
    except Exception as e:
        logger.exception("Failed to initialize SupervisorAgent")
        _supervisor_state["init_error"] = str(e)
        return None


def ensure_agent() -> "SupervisorAgent | None":
    """Return this session's SupervisorAgent, building it on first use.

    One agent serves every chat. Agents hold nothing conversation-specific:
    :meth:`SupervisorAgent.invoke` resets its loop-detection fields on entry,
    and conversations are kept apart by the ``thread_id`` in each chat's config,
    which the process-wide checkpointer keys on. Building one per chat was
    therefore N copies of the same thing -- 7 sub-agents, ~8 LLM clients and two
    blocking HTTP calls each, measured at 0.11 s per additional copy.

    Session-scoped rather than a module global on purpose: Streamlit runs each
    browser session in its own thread, so a module-level instance would share
    one agent's in-flight routing state between concurrent users.

    Returns:
        The session's agent, or None if it could not be built.
    """
    model_name = get_selected_model()
    agent = st.session_state.get("agent")
    if agent is not None:
        agent_model = st.session_state.get("agent_model")
        if agent_model is None:
            # Session state can survive a hot reload from a version that did
            # not track the cached agent's model yet.
            st.session_state.agent_model = model_name
            return agent
        if agent_model == model_name:
            return agent

    # Clear any previous failure first. _try_create_supervisor latches the error
    # process-wide to avoid log spam when loading many chats, but construction
    # now happens on the interactive path, where a transient outage -- MMORE or
    # the MCP server briefly unreachable -- would otherwise wedge the session
    # until restart, including making a pending confirmation impossible to
    # answer. Clearing it lets sending again retry.
    _supervisor_state["init_error"] = None

    # The spinner lives here rather than around the call, so it appears only on
    # the run that actually builds something. Construction takes ~0.6 s and
    # makes two blocking HTTP calls, and it happens before the user's message is
    # echoed -- without feedback the first send of a session looks like a dead
    # click. Every later call returns the cached instance above and shows
    # nothing.
    with st.spinner("Starting the assistant..."):
        agent = _try_create_supervisor(model_name)

    st.session_state.agent = agent
    st.session_state.agent_model = model_name if agent is not None else None
    return agent


def generate_chat_title(user_message: str) -> str:
    """Generate a concise title for a chat based on the first user message.

    Uses LangChain's init_chat_model to handle all providers (OpenAI, Google,
    Ollama, etc.) uniformly, consistent with how agents create LLM instances.

    Args:
        user_message: The first user message in the conversation

    Returns:
        A short, summarized title (max 50 characters)
    """
    max_title_length = 50
    truncate_at = 47
    model_name = get_selected_model()

    # A local title-generation request can take longer than the actual answer
    # when a thinking model is active. Use the normalized opening words instead;
    # the title remains useful without extending the visible Thinking spinner.
    if model_name.startswith("ollama:"):
        normalized = " ".join(user_message.split())
        title = " ".join(normalized.split()[:6])
        return title if len(title) <= max_title_length else title[:truncate_at] + "..."

    try:
        llm = init_chat_model(model_name, temperature=0.3)

        prompt = f"""Generate a very short title (maximum 4-5 words) that summarizes this question or request:

"{user_message}"

Reply with ONLY the title, nothing else. No quotes, no punctuation at the end."""

        response = llm.invoke([HumanMessage(content=prompt)])

        # Thinking models (e.g. Gemini 3 Flash) return content as a list of
        # blocks like [{"type": "text", "text": "..."}] instead of a string.
        raw_content = response.content
        if isinstance(raw_content, list):
            content = ""
            for block in raw_content:
                if isinstance(block, dict) and block.get("type") == "text":
                    content = str(block["text"])
                    break
        else:
            content = str(raw_content)
        title = content.strip().strip("\"'")

        if len(title) > max_title_length:
            return title[:truncate_at] + "..."
        else:
            return title
    except Exception:
        logger.exception("Failed to generate chat title")
        if len(user_message) > max_title_length:
            return user_message[:truncate_at] + "..."
        return user_message


def get_db() -> DatabaseManager:
    """Get or create database manager instance.

    Returns:
        DatabaseManager instance
    """
    if "db_manager" not in st.session_state:
        st.session_state.db_manager = DatabaseManager()
    return st.session_state.db_manager


def create_new_chat(name: str | None = None) -> str:
    """Create a new chat and return its ID.

    Args:
        name: Optional name for the chat. Auto-generated if None

    Returns:
        The ID of the newly created chat (UUID)
    """
    # Save current chat before creating new one
    old_chat_id = st.session_state.active_chat_id
    if old_chat_id:
        save_active_chat_to_storage()

        # Delete the old chat if it's empty (no messages).
        #
        # `hydrated` is checked first: a listed-but-unopened conversation has no
        # messages in memory and would otherwise look empty here and be dropped
        # from the sidebar, even though it has a full history in the database.
        if old_chat_id in st.session_state.chats:
            old_chat = st.session_state.chats[old_chat_id]
            if (
                old_chat.get("hydrated", True)
                and len(old_chat.get("messages", [])) == 0
            ):
                # Delete empty chat from memory (not in DB since it was never saved)
                del st.session_state.chats[old_chat_id]

    if name is None:
        st.session_state.chat_counter += 1
        name = f"New Chat {st.session_state.chat_counter}"

    # Generate session ID
    session_id = str(uuid.uuid4())

    # DON'T create in database yet - wait until first message
    # We'll create it when the first message is added

    # Get current voice selection from session state
    current_voice = st.session_state.get("voice_selected", None)

    # Create new chat data in session
    st.session_state.chats[session_id] = {
        "id": session_id,
        "title": name,
        "created_at": datetime.datetime.now(),
        "messages": [],
        "agent_state": {"messages": []},
        "config": {"configurable": {"thread_id": session_id}},
        "waiting_for_confirmation": False,
        "messages_before_confirmation": 0,
        "saved_to_db": False,  # Track if this chat has been saved to DB yet
        "pinned": False,
        "voice_id": current_voice,  # Store voice selection
        "canvas_scene": [],  # Whiteboard elements, persisted per conversation
    }

    # Set as active chat and sync (this will clear the display)
    st.session_state.active_chat_id = session_id
    sync_active_chat_to_session()

    return session_id


def _to_display_message(msg: dict[str, Any]) -> dict[str, Any]:
    """Convert a stored message row into the dict the chat view renders."""
    display_msg: dict[str, Any] = {"role": msg["role"], "content": msg["content"]}
    if msg.get("images"):
        display_msg["images"] = msg["images"]
    if msg.get("suggested_prompts"):
        display_msg["suggested_prompts"] = msg["suggested_prompts"]
    if msg.get("audio"):
        display_msg["audio"] = msg["audio"]
    if msg.get("activity"):
        display_msg["activity"] = msg["activity"]
    # The id is what a rating is saved against; the model is what it rates. The
    # charts and part cards are drawn again from what the answer stored.
    for key in ("id", "feedback", "model", "charts", "cad"):
        if msg.get(key) is not None:
            display_msg[key] = msg[key]
    return display_msg


def hydrate_chat(chat_id: str) -> bool:
    """Load a listed chat's messages and agent state from the database.

    ``load_chats_from_database`` lists conversations from metadata alone, which
    is all the sidebar draws. This fills in the parts that are only needed once
    a conversation is actually opened.

    Already-hydrated chats are returned untouched, so this is safe to call on
    every sync.

    Args:
        chat_id: The chat to load.

    Returns:
        True if the chat is ready to use, False if loading failed.
    """
    chat = st.session_state.chats.get(chat_id)
    if chat is None:
        return False
    if chat.get("hydrated", True):
        return True

    try:
        db = get_db()
        # Both reads complete before anything is written below, so a failure
        # part-way through cannot leave the chat half-loaded.
        messages = db.get_messages(chat_id)
        state_data = db.get_conversation_state(chat_id)
        # Read with the rest, so a failure here cannot leave the chat
        # half-loaded either. A scene is nice to have; the guard below still
        # treats the whole read as one unit.
        canvas_scene = db.get_setting(canvas_scene_key(chat_id), [])
    except Exception:
        logger.exception("Failed to load conversation %s", chat_id)
        # Fresh containers, never another chat's: the caller is about to alias
        # these into session state, and reusing an existing list would let
        # edits made here write into a different conversation. `hydrated` stays
        # False so the retry in the chat view can try again.
        chat.update(
            {
                # Every key the caller reads has to be present, or sync raises
                # from inside itself -- before anything can draw the error or
                # the Retry button, turning a failed load into a hard crash.
                # No `agent` among them: it belongs to the session now, so a
                # chat never carries one.
                "messages": [],
                "agent_state": {"messages": []},
                "config": {"configurable": {"thread_id": chat_id}},
                "waiting_for_confirmation": False,
                "messages_before_confirmation": 0,
                "canvas_scene": [],
            }
        )
        st.session_state.chat_load_error = chat_id
        return False

    if state_data:
        agent_state = state_data["agent_state"]
        config = state_data["config"]
        waiting_for_confirmation = state_data["waiting_for_confirmation"]
    else:
        agent_state = {"messages": []}
        config = {"configurable": {"thread_id": chat_id}}
        waiting_for_confirmation = False

    chat.update(
        {
            "messages": [_to_display_message(msg) for msg in messages],
            "agent_state": agent_state,
            "config": config,
            "waiting_for_confirmation": waiting_for_confirmation,
            # Everything loaded here is history, so a resumed confirmation
            # renders only what the resume itself produces.
            "messages_before_confirmation": len(agent_state.get("messages", [])),
            "canvas_scene": canvas_scene if isinstance(canvas_scene, list) else [],
            "hydrated": True,
        }
    )
    if st.session_state.get("chat_load_error") == chat_id:
        st.session_state.chat_load_error = None
    return True


def _clear_voice_widget_keys(setting: str) -> None:
    """Drop the settings-card widget keys backing ``setting``.

    Call after writing the underlying session value programmatically. Streamlit
    keeps a widget's own value across reruns and gives it precedence over the
    ``index=`` the card computes, so a stale key would otherwise be written
    back over the value just restored.

    The keys are derived from the provider registry so a new provider does not
    need remembering here.
    """
    from src.ui.voices import PROVIDERS  # noqa: PLC0415

    if setting == "voice_provider":
        widget_keys = ["voice_provider_card_widget"]
    else:
        widget_keys = [f"voice_selected_{key}_card_widget" for key in PROVIDERS]

    for widget_key in widget_keys:
        if widget_key in st.session_state:
            del st.session_state[widget_key]


def sync_active_chat_to_session() -> None:
    """Sync the active chat data to session state for backward compatibility."""
    if (
        st.session_state.active_chat_id
        and st.session_state.active_chat_id in st.session_state.chats
    ):
        # Load this chat's content before any of it is aliased below. The lists
        # placed into session state *are* the chat's own lists, so hydration has
        # to replace them first -- otherwise the aliases would point at the
        # placeholders a stub never had.
        hydrate_chat(st.session_state.active_chat_id)

        active_chat = st.session_state.chats[st.session_state.active_chat_id]
        st.session_state.messages = active_chat["messages"]
        st.session_state.agent_state = active_chat["agent_state"]
        # SEEDS the per-chat map the whiteboard column reads from; it does not
        # overwrite. Every other line here aliases a mutable object, so later
        # mutations flow both ways and nothing can be lost -- but scenes are
        # REPLACED by their producers rather than mutated, so an unconditional
        # assignment here is a real overwrite of whatever is currently live.
        #
        # sync is reached without a preceding save from at least two places
        # (toggle_pin_chat, and clicking the already-active chat), so a user who
        # presses "Send to Chat" and then stars the conversation would otherwise
        # have the fresh scene replaced by the last-saved one -- and the next
        # save would persist the stale copy. Hydration is the only case that
        # genuinely needs to seed, and it runs before anything is live.
        st.session_state.setdefault("canvas_scenes", {}).setdefault(
            st.session_state.active_chat_id, active_chat.get("canvas_scene", [])
        )
        st.session_state.config = active_chat["config"]
        st.session_state.waiting_for_confirmation = active_chat[
            "waiting_for_confirmation"
        ]
        # Restored alongside waiting_for_confirmation: the two describe the same
        # pending confirmation. Without this the offset would stay whatever the
        # last-interrupted chat set, and resuming here would slice the wrong
        # range out of this chat's history.
        #
        # A chat dict built before this key existed -- session state survives a
        # code reload -- falls back to the length of its history, matching what
        # confirmation_handler does when the key is absent. Defaulting to 0 would
        # mean a chat restored mid-confirmation re-renders its whole history and
        # appends it again as one duplicate message. When no confirmation is
        # pending the value is never read, so this is safe in every case.
        st.session_state.messages_before_confirmation = active_chat.get(
            "messages_before_confirmation",
            len(active_chat.get("agent_state", {}).get("messages", [])),
        )
        # Restore voice selection for this conversation.
        #
        # The settings card's widget keys have to go with it: Streamlit gives a
        # surviving widget value precedence over the `index=` we compute, so the
        # card would render the old selection, notice it differs from the value
        # restored here, and save it straight back -- silently discarding the
        # conversation's own voice. Deleting the keys makes `index=` win again.
        if "voice_id" in active_chat and active_chat["voice_id"] is not None:
            st.session_state.voice_selected = active_chat["voice_id"]
            _clear_voice_widget_keys("voice_selected")
        if (
            "voice_provider" in active_chat
            and active_chat["voice_provider"] is not None
        ):
            st.session_state.voice_provider = active_chat["voice_provider"]
            _clear_voice_widget_keys("voice_provider")
        # Set flag to prevent auto-playing audio when switching chats
        st.session_state._switching_chat = True
        # Force the whiteboard to re-apply on the next render. Scenes are kept
        # per chat, but the component only writes when scene_version changes --
        # without this the new conversation would keep showing the previous
        # one's drawing until something else happened to bump the counter.
        st.session_state.canvas_apply_seq = (
            st.session_state.get("canvas_apply_seq", 0) + 1
        )


def save_active_chat_to_storage() -> None:
    """Save the current session state back to the active chat storage and database."""
    if (
        st.session_state.active_chat_id
        and st.session_state.active_chat_id in st.session_state.chats
    ):
        active_chat = st.session_state.chats[st.session_state.active_chat_id]

        # Never write a chat whose content failed to load. Its placeholders are
        # empty, and persisting them would overwrite the real messages and agent
        # state that are still safely in the database.
        if not active_chat.get("hydrated", True):
            logger.warning(
                "Refusing to save chat %s: its content was never loaded",
                st.session_state.active_chat_id,
            )
            return

        active_chat["messages"] = st.session_state.messages
        active_chat["agent_state"] = st.session_state.agent_state
        active_chat["config"] = st.session_state.config
        active_chat["waiting_for_confirmation"] = (
            st.session_state.waiting_for_confirmation
        )
        active_chat["messages_before_confirmation"] = st.session_state.get(
            "messages_before_confirmation", 0
        )
        # Save current voice selection and provider
        active_chat["voice_id"] = st.session_state.get("voice_selected", None)
        active_chat["voice_provider"] = st.session_state.get("voice_provider", None)
        active_chat["canvas_scene"] = st.session_state.get("canvas_scenes", {}).get(
            st.session_state.active_chat_id, []
        )
        # Only save to database if chat has at least 1 message
        if len(active_chat["messages"]) < 1:
            return

        # Auto-generate title from first message, replacing only the placeholder
        # a chat is created with: a name the user chose must survive.
        new_title = None
        if _PLACEHOLDER_TITLE.fullmatch(active_chat["title"]):
            first_user_msg = next(
                (
                    msg["content"]
                    for msg in active_chat["messages"]
                    if msg["role"] == "user"
                ),
                None,
            )
            if first_user_msg:
                # Generate a concise title using AI
                new_title = generate_chat_title(first_user_msg)
                active_chat["title"] = new_title

        # Save to database
        db = get_db()

        # Create in database if not already saved
        if not active_chat.get("saved_to_db", False):
            db.create_conversation(
                name=active_chat["title"],
                session_id=st.session_state.active_chat_id,
                voice_id=active_chat.get("voice_id"),
                voice_provider=active_chat.get("voice_provider"),
            )
            active_chat["saved_to_db"] = True
        else:
            # Update voice if it changed
            db.update_conversation_voice(
                st.session_state.active_chat_id,
                active_chat.get("voice_id"),
                active_chat.get("voice_provider"),
            )

        # Update title if changed
        if new_title:
            db.update_conversation_name(st.session_state.active_chat_id, new_title)

        # Save agent state
        db.save_conversation_state(
            conversation_id=st.session_state.active_chat_id,
            agent_state=st.session_state.agent_state,
            config=st.session_state.config,
            waiting_for_confirmation=st.session_state.waiting_for_confirmation,
        )

        # Save the whiteboard. The canvas MCP server keeps its own copy, but
        # that one is bounded: eviction past CANVAS_MAX_SCENES deletes it, and
        # a server run without CANVAS_STATE_DIR holds it only in memory. This
        # is the durable copy, and the reason a drawing outlives both.
        #
        # Written after the message guard above, so the setting's lifetime
        # matches the conversation row's -- delete_conversation removes both,
        # and a chat that never reaches the database leaves nothing behind.
        # Written when there is something to record, or when a row already
        # exists -- so erasing a board still persists, while a user who never
        # opens the whiteboard does not get an empty row per conversation
        # rewritten on every turn. The extra SELECT only happens on the empty
        # path, which is the cheap one.
        scene_key = canvas_scene_key(st.session_state.active_chat_id)
        scene = active_chat.get("canvas_scene", [])
        if scene or db.get_setting(scene_key) is not None:
            db.set_setting(scene_key, scene)


def switch_to_chat(chat_id: str) -> None:
    """Switch to a different chat and navigate to chat page.

    Args:
        chat_id: The ID of the chat to switch to
    """
    if chat_id in st.session_state.chats:
        # Save current chat first
        save_active_chat_to_storage()

        # Switch to new chat
        st.session_state.active_chat_id = chat_id
        sync_active_chat_to_session()

        # Store that we want to navigate to chat page
        st.session_state._switch_to_chat_page = True


def delete_chat(chat_id: str) -> None:
    """Delete a chat from session and database.

    Args:
        chat_id: The ID of the chat to delete
    """
    if chat_id in st.session_state.chats:
        # Delete from session
        del st.session_state.chats[chat_id]

        # Delete from database
        db = get_db()
        db.delete_conversation(chat_id)

        # If deleted chat was active, switch to another or create new
        if st.session_state.active_chat_id == chat_id:
            if st.session_state.chats:
                # Switch to first available chat
                first_chat_id = next(iter(st.session_state.chats.keys()))
                switch_to_chat(first_chat_id)
            else:
                # Create new chat if no chats remain
                create_new_chat()


def load_chats_from_database() -> None:
    """List conversations from the database into session state.

    Metadata only -- title, timestamp, pin state and voice -- which is
    everything the sidebar draws. A conversation's messages and agent state are
    loaded by :func:`hydrate_chat` the first time it is opened, so startup cost
    no longer grows with the number of saved chats.
    """
    try:
        db = get_db()
        conversations = db.get_all_conversations()
    except Exception:
        # Previously an empty `except: pass` around the whole function, which
        # made any failure here indistinguishable from "you have no chats".
        logger.exception("Failed to list conversations from the database")
        st.session_state.chat_load_error = _CHAT_LIST_LOAD_ERROR
        return

    for conv in conversations:
        chat_id = conv["id"]
        metadata = {
            "id": chat_id,
            "title": conv["name"],
            "created_at": _utc_to_local(conv["created_at"]),
            "saved_to_db": True,  # Already in database
            "pinned": conv.get("pinned", False),
            "voice_id": conv.get("voice_id"),  # Restore voice selection
            "voice_provider": conv.get("voice_provider"),  # Restore voice provider
        }

        existing = st.session_state.chats.get(chat_id)
        if existing is not None:
            # Refresh what the sidebar shows without discarding anything already
            # loaded. Only the startup path calls this today, but re-listing
            # must never throw away a hydrated conversation.
            existing.update(metadata)
            continue

        # A stub: no messages, agent_state, config or agent key. Their absence
        # is deliberate -- reading one raises instead of quietly presenting an
        # unloaded conversation as an empty one.
        st.session_state.chats[chat_id] = {**metadata, "hydrated": False}

    # Set the most recently updated as active
    if conversations and not st.session_state.active_chat_id:
        st.session_state.active_chat_id = conversations[0]["id"]
        sync_active_chat_to_session()


def chat_is_listable(
    chat_id: str, chat: dict[str, Any], active_chat_id: str | None
) -> bool:
    """Whether a chat belongs in the sidebar, without needing its messages.

    The sidebar used to test ``len(chat["messages"]) >= 1``, which forced every
    conversation to be loaded before it could be listed. This gives the same
    answer for every reachable state while only touching metadata.

    A listed-but-unopened conversation is always shown: it can only have got
    into the database by having at least one message, because a chat is not
    persisted until its first exchange.

    ``message_count`` is deliberately not used -- it disagreed with the real
    totals on every row until it was repaired, so keying on it would have
    hidden real conversations.
    """
    if chat_id == active_chat_id:
        return True
    if not chat.get("hydrated", True):
        return True
    return len(chat.get("messages", [])) >= 1


def rename_chat(chat_id: str, name: str) -> None:
    """Give a chat a name of the user's choosing.

    A chat not yet in the database (no message sent) keeps the name in session
    state, and is created under it when its first message is saved.
    """
    name = name.strip()
    chat = st.session_state.chats.get(chat_id)
    if chat is None or not name:
        return
    chat["title"] = name
    if chat.get("saved_to_db", True):
        get_db().update_conversation_name(chat_id, name)


def chat_messages(chat_id: str) -> list[dict[str, Any]]:
    """A chat's display messages, loading the chat first if it has not been opened."""
    if chat_id == st.session_state.get("active_chat_id"):
        return list(st.session_state.get("messages") or [])
    hydrate_chat(chat_id)
    return list(st.session_state.chats.get(chat_id, {}).get("messages") or [])


def toggle_pin_chat(chat_id: str) -> None:
    """Toggle the pinned status of a chat.

    Args:
        chat_id: The ID of the chat to pin/unpin
    """
    if chat_id in st.session_state.chats:
        # Toggle pinned status in database
        db = get_db()
        new_status = db.toggle_pin_conversation(chat_id)

        # Update session state
        st.session_state.chats[chat_id]["pinned"] = new_status

        # No reload: the sidebar sorts client-side on `pinned` and `created_at`,
        # both of which are already in session state, so re-reading every
        # conversation (and rebuilding a SupervisorAgent for each one) would
        # change nothing on screen.
        #
        # Pinning does bump `updated_at` -- the column carries
        # `onupdate=_utc_now`, which fires on the UPDATE that writes `pinned` --
        # so the order `get_all_conversations` returns really does change here.
        # Nothing renders from that order, which is why the reload is redundant.
        #
        # The sync stays: it sets `_switching_chat`, which suppresses audio
        # auto-play for the current assistant reply. Without it, starring a chat
        # makes the last response speak again.
        sync_active_chat_to_session()


def initialize_chat_state() -> None:
    """Initialize chat-related session state."""
    # Initialize basic state first
    defaults: dict[str, Any] = {
        "chats": {},
        "active_chat_id": None,
        "chat_counter": 0,
        "messages": [],
        "agent_state": {"messages": []},
        "config": {"configurable": {"thread_id": "streamlit-session"}},
        "waiting_for_confirmation": False,
        "messages_before_confirmation": 0,
        "selected_llm_model": config.llm_model,
        "agent_model": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    # The agent belongs to the browser session and is built on the first send.
    # The key is still defined so call sites can read it before that happens.
    if "agent" not in st.session_state:
        st.session_state.agent = None
