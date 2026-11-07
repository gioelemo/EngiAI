"""Chat page for the EngiAI Streamlit app."""

import json
import sys
from pathlib import Path

import streamlit as st
from streamlit_adjustable_columns import adjustable_columns

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.ui.canvas_bridge import (  # noqa: E402
    get_excalidraw_whiteboard,
    process_canvas_export,
)
from src.ui.chat_management import sync_active_chat_to_session  # noqa: E402
from src.ui.confirmation_handler import render_print_confirmations  # noqa: E402
from src.ui.message_processing import display_message  # noqa: E402
from src.ui.notices import flash  # noqa: E402
from src.ui.voices import (  # noqa: E402
    PROVIDERS,
    configured_providers,
    get_provider,
    resolve_stt_provider,
)

# Sentinel for "no export has been processed yet". A plain None cannot serve:
# a legacy 0.1.x empty export normalizes to exported_at=None, which would
# compare equal to the default and be treated as already handled.
_UNSET = object()


def _render_job_monitoring_prompt() -> None:
    """Render a prompt asking user if they want to monitor submitted jobs."""
    pending_jobs = st.session_state.get("pending_job_monitor", [])
    if not pending_jobs:
        return

    # Show prompt for each pending job
    for job_id in pending_jobs:
        with st.container(border=True):
            st.markdown(f"### 🚀 Job {job_id} Submitted")
            st.markdown("Would you like to monitor this job's status?")

            col1, col2, col3 = st.columns([1, 1, 2])

            with col1:
                if st.button(
                    "✅ Yes, Monitor",
                    key=f"monitor_yes_{job_id}",
                    type="primary",
                    width="stretch",
                ):
                    # Imported here, not at module scope: streamlit_app imports
                    # this module back, and a top-level import makes that cycle
                    # resolve in the wrong order whenever chat.py is the entry
                    # script -- which is how Streamlit's AppTest loads a page.
                    from src.ui.streamlit_app import (  # noqa: PLC0415
                        add_job_to_monitor,
                    )

                    add_job_to_monitor(job_id, "SUBMITTED")
                    st.session_state.pending_job_monitor.remove(job_id)
                    flash(f"Now monitoring job {job_id}", icon="✅")
                    st.rerun()

            with col2:
                if st.button(
                    "❌ No Thanks",
                    key=f"monitor_no_{job_id}",
                    type="secondary",
                    width="stretch",
                ):
                    st.session_state.pending_job_monitor.remove(job_id)
                    flash("You can still add it manually from the job monitor widget")
                    st.rerun()

            with col3:
                st.caption("💡 You can change this preference in Settings")


def _remember_exported_scene(chat_id: str, elements_json: str | None) -> None:
    """Store the exported scene for this chat, for the next push to the server.

    Malformed JSON is dropped rather than raised: the export already succeeded
    as far as the user is concerned -- their drawing is on its way into the
    chat -- and failing here would turn a whiteboard-sync problem into a lost
    message.
    """
    if not elements_json:
        return
    try:
        elements = json.loads(elements_json)
    except json.JSONDecodeError:
        return
    if isinstance(elements, list):
        st.session_state.setdefault("canvas_scenes", {})[chat_id] = elements


def _render_canvas_column() -> None:
    """Render the canvas/whiteboard column."""
    st.subheader("🎨 Whiteboard", text_alignment="center")

    # Check if export was triggered
    trigger_export = st.session_state.get("trigger_canvas_export", False)
    if trigger_export:
        st.session_state.trigger_canvas_export = False

    # The scene the agent drew, if this conversation has one. scene_version is
    # a counter, not a hash of the content: Streamlit re-sends every argument on
    # every rerun -- including the job monitor's 60-second refresh -- and the
    # component only writes when this token CHANGES. A content hash would also
    # re-fire if the user erased back to a previously pushed scene.
    chat_id = st.session_state.get("active_chat_id") or "default"
    scene = st.session_state.get("canvas_scenes", {}).get(chat_id)
    apply_seq = st.session_state.get("canvas_apply_seq", 0)

    # Render the Excalidraw component
    export_data = get_excalidraw_whiteboard(
        height=650,
        key="excalidraw_main",
        trigger_export=trigger_export,
        # `scene or []`, not `None`: None means "leave the canvas alone", so a
        # conversation that has never synced a scene would keep showing the
        # PREVIOUS chat's drawing -- which is what bumping the counter on a
        # switch was supposed to prevent, and could not on its own. An empty
        # list clears, and the counter is what limits that to switches rather
        # than every rerun.
        elements=json.dumps(scene or []),
        scene_version=f"{chat_id}:{apply_seq}",
    )

    if export_data:
        # Keyed on exported_at, which is unique per export, rather than on the
        # payload: comparing the whole thing meant sending the SAME unmodified
        # drawing twice silently did nothing at all -- no message, and not the
        # warning below either, since that only fires when the value is falsy.
        #
        # _UNSET rather than None as the "nothing processed yet" default: a
        # 0.1.x empty export normalizes to exported_at=None and png=None, so a
        # None default would compare equal to it and skip the block -- swallowing
        # the empty-canvas warning again, on the one path the compat shim exists
        # to keep sane.
        last_processed = st.session_state.get("last_processed_export", _UNSET)
        stamp = export_data.get("exported_at") or export_data.get("png")
        if stamp != last_processed:
            st.session_state.last_processed_export = stamp
            if export_data.get("png"):
                st.session_state.pending_canvas_export = export_data
                # Keep the scene as data too. The PNG goes into the chat as an
                # image; this is what gets pushed to the canvas server so the
                # agent can read what the user drew rather than only look at it.
                _remember_exported_scene(chat_id, export_data.get("elements"))
            else:
                # An export that produced no image: the canvas was empty. 0.2.0
                # reports this as png=None rather than returning None outright,
                # which is what finally makes this branch reachable -- under
                # 0.1.x the trigger flag had already been consumed by the time
                # the falsy value came back, so the warning could never show.
                st.warning("Canvas is empty! Draw something first.")

    # Add text input for custom message
    canvas_message = st.text_input(
        "Add a message (optional)",
        key="canvas_message_input",
        placeholder="Describe your drawing or ask a question...",
        label_visibility="collapsed",
    )

    # Add Streamlit button below canvas
    if st.button(
        "📤 Send to Chat",
        key="canvas_send_button",
        width="stretch",
        type="primary",
        shortcut="Ctrl+Enter",
    ):
        # Assigned unconditionally, including when the box is empty. The old
        # guard only wrote a non-empty value, and the message is cleared only
        # after a SUCCESSFUL export -- so typing "hello", sending on an empty
        # canvas, then clearing the box and sending a real drawing attached the
        # stale "hello" to it. Newly reachable now that an empty send warns
        # instead of doing nothing, which is a state users will actually land in.
        st.session_state.canvas_custom_message = canvas_message or None
        # Trigger export by setting a flag
        st.session_state.trigger_canvas_export = True
        st.rerun()


def _get_pending_inputs() -> tuple[str | dict | None, str | None]:
    """Get pending canvas export and suggestion inputs.

    Returns:
        Tuple of (pending_canvas_input, pending_suggestion)
    """
    pending_canvas_input = None
    if st.session_state.get("pending_canvas_export"):
        try:
            # Get custom message if it exists
            custom_message = st.session_state.get("canvas_custom_message")

            # Process the export with custom message
            pending_canvas_input = process_canvas_export(
                st.session_state.pending_canvas_export, custom_message=custom_message
            )
            # Clear the pending export and custom message
            del st.session_state.pending_canvas_export
            if "canvas_custom_message" in st.session_state:
                del st.session_state.canvas_custom_message
        except Exception as e:
            st.error(f"Failed to process canvas export: {e}")
            if "pending_canvas_export" in st.session_state:
                del st.session_state.pending_canvas_export

    pending_suggestion = None
    if (
        hasattr(st.session_state, "selected_suggestion")
        and st.session_state.selected_suggestion
    ):
        pending_suggestion = st.session_state.selected_suggestion
        st.session_state.selected_suggestion = None

    return pending_canvas_input, pending_suggestion


def _render_chat_history() -> None:
    """Render chat message history or welcome message."""
    # A conversation whose content could not be loaded has empty placeholders,
    # so without this it would render as the welcome screen -- indistinguishable
    # from a genuinely new chat, for a conversation with a full history in the
    # database. Someone shown a welcome screen has no reason to suspect a
    # failure, let alone to retry.
    if st.session_state.get("chat_load_error") == st.session_state.get(
        "active_chat_id"
    ):
        st.error(
            "This conversation could not be loaded. Its messages are still "
            "saved and nothing has been overwritten.",
            icon="⚠️",
        )
        if st.button("Retry", key="retry_chat_load", type="primary"):
            sync_active_chat_to_session()
            st.rerun()

        # Stop the whole run rather than just this function. Returning would let
        # render() go on to draw the chat input and hand anything typed to
        # process_user_input, which would work against this conversation's empty
        # placeholders. The Retry button above is already evaluated by this
        # point, so it still responds on the next run.
        st.stop()

    if st.session_state.messages:
        # Display chat history
        for message_idx, message in enumerate(st.session_state.messages):
            display_message(message, message_idx)

        # Show job monitoring prompt if there are pending jobs
        if st.session_state.get("pending_job_monitor"):
            _render_job_monitoring_prompt()

        # Clear the switching chat flag after rendering
        if st.session_state.get("_switching_chat"):
            st.session_state._switching_chat = False
    else:
        # Welcome message for empty chat
        st.space(100)  # Fixed spacing to push content down
        st.header("💬 Start a conversation", text_alignment="center")
        st.caption(
            "Ask me anything about engineering design, optimization, or 3D modeling",
            text_alignment="center",
        )
        st.space(250)  # Spacing before chat input


def render() -> None:
    """Render the chat page with Excalidraw canvas."""
    # Create two adjustable columns: 2/3 for chat, 1/3 for canvas
    chat_col, canvas_col = adjustable_columns(
        [2, 1],
        gap="small",
        vertical_alignment="bottom",
        labels=["💬 Chat", "🎨 Whiteboard"],
        key="chat_canvas_columns",
    )

    # Render canvas column
    with canvas_col:
        _render_canvas_column()

    # Render chat column
    with chat_col:
        # Get pending inputs (canvas export and suggestions)
        pending_canvas_input, pending_suggestion = _get_pending_inputs()

        # Fixed-height scroll container so the chat auto-scrolls to the newest
        # message instead of moving the whole page. Requires Streamlit >= 1.56;
        # autoscroll is enabled by default for containers that hold st.chat_message
        # elements, but we set it explicitly to document intent. The 650px height
        # matches the Whiteboard column so the two columns visually line up —
        # tune this if the viewport feels too tall/short.
        with st.container(height=650, border=False, autoscroll=True):
            # Display chat history or welcome message
            _render_chat_history()

            # Placeholder for in-flight streaming messages. Must live inside the
            # scroll container so autoscroll tracks the streamed content too.
            new_message_placeholder = st.empty()

        # Printer actions held for approval. Directly above the input so the
        # card is the last thing between the user and their next message, and
        # outside the scroll container so it cannot be scrolled out of view.
        render_print_confirmations()

        # Chat input with image upload support and optional audio
        voice_enabled = st.session_state.get("voice_enabled", False)
        voice_input_enabled = st.session_state.get("voice_input_enabled", True)
        accept_audio = voice_enabled and voice_input_enabled

        message = st.chat_input(
            "Ask me anything about engineering design..."
            + (" 🎤" if accept_audio else ""),
            accept_file=True,
            file_type=["png", "jpg", "jpeg", "gif", "webp", "pdf"],
            accept_audio=accept_audio,
            audio_sample_rate=44100,  # Higher quality for better transcription (ElevenLabs recommended)
        )

        # The voice provider is not necessarily the one that transcribes --
        # Google Gemini is wired up for output only -- so say which one will.
        if accept_audio:
            spec = get_provider(st.session_state.get("voice_provider"))
            if not spec.supports_stt:
                stt = resolve_stt_provider(spec.key, configured_providers())
                st.caption(
                    f"🎤 Transcription uses {PROVIDERS[stt].display_name}"
                    if stt
                    else "🎤 No speech-to-text provider configured — type instead."
                )

        # Determine what to process: canvas export > pending suggestion > chat input
        input_to_process = pending_canvas_input or pending_suggestion or message

        # Deferred for the same reason as in _render_job_monitoring_prompt: see
        # the comment there.
        from src.ui.streamlit_app import (  # noqa: PLC0415
            process_user_input,
            render_job_monitor_compact,
        )

        # Process the input if we have any
        if input_to_process:
            with new_message_placeholder.container():
                process_user_input(input_to_process)

        # Render compact job monitor at the bottom if there are jobs
        if st.session_state.get("monitored_jobs"):
            st.markdown("---")
            render_job_monitor_compact()


if __name__ == "__main__":
    render()
