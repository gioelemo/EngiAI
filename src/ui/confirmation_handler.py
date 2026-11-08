"""
CLI command confirmation handling for the Streamlit UI.

Handles the confirmation flow when the agent wants to execute CLI commands.
"""

import logging
import uuid
from typing import cast

import streamlit as st

from src.agents.cli_agent import CLIAgent
from src.models.state import MessagesState
from src.tools import print_confirmation
from src.ui.activity import ActivityTracker
from src.ui.cad_card import turn_parts
from src.ui.canvas_sync import pull_canvas_after_turn
from src.ui.message_processing import format_and_display_messages

logger = logging.getLogger(__name__)


def resolve_messages_before() -> int:
    """Index in ``agent_state["messages"]`` where a resumed reply begins.

    The offset is stored per chat (see ``sync_active_chat_to_session``), so it
    always describes the conversation being resumed.

    If it is missing, fall back to the current history length rather than 0.
    Slicing from 0 would re-render the whole conversation and append it again as
    one duplicate assistant message; slicing from the end merely shows nothing,
    which is the better way to be wrong.

    The fallback is computed only when needed. Passing it as a ``.get`` default
    would evaluate it on every call -- including the normal one where the key is
    present -- and raise from the fallback if ``agent_state`` were missing or
    malformed, which is exactly the case it exists to survive.

    Returns:
        The number of messages that were already present before the resume.
    """
    stored = st.session_state.get("messages_before_confirmation")
    if stored is not None:
        return int(stored)
    return len(st.session_state.agent_state.get("messages", []))


def check_streamlit_interrupt() -> tuple[bool, str]:
    """Check if graph execution was interrupted for confirmation.

    Returns:
        Tuple of (is_interrupted, user_request)
    """
    try:
        snapshot = st.session_state.agent.graph.get_state(st.session_state.config)  # type: ignore[attr-defined]
        if hasattr(snapshot, "next") and snapshot.next:
            next_nodes = str(snapshot.next)

            if "cli_agent" in next_nodes:
                # Before showing confirmation, check if CLI agent will actually call tools
                # If it's just an informational question, auto-resume without confirmation
                command_info = extract_command_info()
                if not command_info:
                    # No tool calls detected - this is just a question, not a command
                    # Auto-resume execution without confirmation
                    # The special marker "AUTO_RESUME" signals the caller to continue
                    return True, "__AUTO_RESUME__"

                # Extract user's original request for context
                user_request = ""
                if st.session_state.agent_state.get("messages"):
                    for msg in reversed(st.session_state.agent_state["messages"]):
                        if hasattr(msg, "type") and msg.type == "human":
                            if isinstance(msg.content, str):
                                user_request = msg.content
                            break
                return True, user_request
    except Exception as e:
        # Log error internally without exposing details to user
        logger.error("Error checking streamlit interrupt: %s", e, exc_info=True)

    return False, ""


def extract_command_info() -> str:
    """Extract command information from pending CLI tool calls.

    Since we interrupt at the supervisor level before cli_agent node,
    we do a dry-run of the CLI agent to see what command it will execute.
    We use a temporary CLI agent with require_confirmation=True so it
    will be interrupted before actually executing the command.

    Returns:
        Formatted string with command details, or empty string if none found
    """
    try:
        # Get the snapshot to access state
        snapshot = st.session_state.agent.graph.get_state(st.session_state.config)

        # Check if CLI agent is about to run
        if (
            hasattr(snapshot, "next")
            and snapshot.next
            and "cli_agent" in str(snapshot.next)
            and hasattr(snapshot, "values")
            and "messages" in snapshot.values
        ):
            messages = snapshot.values["messages"]

            # Create a temporary CLI agent with confirmation enabled
            # This will interrupt before tool execution
            try:
                if hasattr(st.session_state.agent, "cli_agent"):
                    # Get model config from existing agent
                    existing_cli = st.session_state.agent.cli_agent

                    # Create preview agent with confirmation enabled
                    preview_agent = CLIAgent(
                        model_name=existing_cli.model_name,
                        require_confirmation=True,  # This causes interrupt before tools
                        temperature=existing_cli.temperature,
                    )

                    cli_agent_state = cast(MessagesState, {"messages": messages})
                    # Use unique thread_id to avoid checkpoint conflicts
                    cli_config = {
                        "configurable": {
                            "thread_id": f"cli_preview_{uuid.uuid4().hex[:8]}"
                        }
                    }

                    # Invoke - it will be interrupted before tool execution
                    _ = preview_agent.invoke(cli_agent_state, cli_config)

                    # Check the preview agent's state for tool calls
                    cli_snapshot = preview_agent.agent.get_state(cli_config)

                    if (
                        hasattr(cli_snapshot, "values")
                        and "messages" in cli_snapshot.values
                    ):
                        cli_messages = cli_snapshot.values["messages"]

                        # Look for tool calls in the most recent AI message
                        for msg in reversed(cli_messages):
                            if hasattr(msg, "tool_calls") and msg.tool_calls:
                                return format_tool_calls_for_display(msg.tool_calls)

            except Exception:
                # Falling back to the user's request is the right behaviour --
                # the preview is a nicety -- but the reason is worth recording:
                # this path builds a throwaway CLIAgent and invokes it, so a
                # failure here is a real problem, not a missing nicety.
                logger.warning(
                    "CLI command preview failed; falling back to the user request",
                    exc_info=True,
                )

        # Fallback: Show the user's request
        messages = st.session_state.agent_state.get("messages", [])
        for msg in reversed(messages):
            if hasattr(msg, "type") and msg.type == "human":
                user_request = str(msg.content) if hasattr(msg, "content") else ""
                if user_request:
                    return f"**Command request:**\n> {user_request}"

        # Check for tool calls in existing messages
        for msg in reversed(messages):
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                return format_tool_calls_for_display(msg.tool_calls)

    except Exception:
        logger.debug("Could not extract command info", exc_info=True)

    return ""


def format_tool_calls_for_display(tool_calls: list) -> str:
    """Format tool calls into a readable string for display.

    Args:
        tool_calls: List of tool call dictionaries

    Returns:
        Formatted string with command details, or empty string if only safe tools
    """
    # Safe tools that don't require user confirmation
    safe_tools = {
        "open_gui_application",
    }

    info_lines = []
    for tool_call in tool_calls:
        tool_name = tool_call.get("name", "Unknown")
        args = tool_call.get("args", {})

        # Skip safe tools - they don't need confirmation
        if tool_name in safe_tools:
            continue

        if tool_name == "execute_cli_command":
            command = args.get("command", "N/A")
            working_dir = args.get("working_dir")
            timeout = args.get("timeout", 300)

            info_lines.append("**Command to execute:**")
            info_lines.append(f"```bash\n$ {command}\n```")
            if working_dir:
                info_lines.append(f"**Working directory:** `{working_dir}`")
            info_lines.append(f"**Timeout:** {timeout}s")

        else:
            # Unknown tool - show it for safety
            info_lines.append(f"**Tool:** `{tool_name}`")
            if args:
                info_lines.append(f"**Arguments:** `{args}`")

    return "\n".join(info_lines)


def show_confirmation_prompt(user_request: str) -> None:
    """Show confirmation prompt in Streamlit UI.

    Args:
        user_request: The user's original request
    """
    st.session_state.waiting_for_confirmation = True

    # Build confirmation message
    msg_parts = ["⚠️ **CLI Command Execution Pending**\n"]

    if user_request:
        msg_parts.append(f"Based on your request:\n> *{user_request}*\n")

    # Extract and display the command information
    command_info = extract_command_info()
    if command_info:
        msg_parts.append(f"\n{command_info}\n")
    else:
        msg_parts.append("\nThe agent will execute a command-line tool.\n")

    msg_parts.append("\nType **'yes'** to proceed or **'no'** to cancel.")

    confirm_msg = "\n".join(msg_parts)
    st.warning(confirm_msg)
    st.session_state.messages.append({"role": "assistant", "content": confirm_msg})


def handle_confirmation_response(user_input: str) -> None:
    """Handle user's confirmation response (yes/no).

    Args:
        user_input: User's confirmation response
    """
    user_response = user_input.lower().strip()

    # Display the confirmation response
    with st.chat_message("user"):
        st.markdown(user_input)

    if user_response in ["yes", "y", "si", "sì", "ok", "proceed", "confermo", "certo"]:
        # User confirmed - resume execution
        with st.chat_message("assistant"):
            # The same live panel as a first run (src/ui/activity.py), for the
            # command itself and whatever the supervisor routes to after it.
            activity = ActivityTracker(st.status("Running the command…", expanded=True))
            run_config = {**st.session_state.config, "callbacks": [activity]}
            try:
                result = st.session_state.agent.invoke(None, run_config)  # type: ignore[arg-type]
                st.session_state.waiting_for_confirmation = False
                st.session_state.agent_state = result
                activity_record = activity.finish()

                # Display only what the resume produced.
                messages_before = resolve_messages_before()

                # Read back anything this resume drew. The pull in
                # process_user_input only saw the interrupted run, and the
                # supervisor can route to the whiteboard AFTER the CLI step --
                # the likelier ordering, and the one that would otherwise lose
                # the drawing. canvas_sync is imported directly rather than
                # going through streamlit_app, which would close the existing
                # chat <-> streamlit_app import cycle.
                pull_canvas_after_turn(result, messages_before)
                new_messages = st.session_state.agent_state["messages"][
                    messages_before:
                ]

                full_response, suggested_prompts = format_and_display_messages(
                    new_messages
                )
                cad_parts, _ = turn_parts(
                    st.session_state.get("active_chat_id"),
                    st.session_state.pop("cad_mark_before_confirmation", None),
                )
                if full_response:
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": full_response,
                            "suggested_prompts": suggested_prompts,
                            "activity": activity_record,
                            "cad": cad_parts,
                        }
                    )
            except Exception as e:
                activity.fail()
                st.error(f"Error executing command: {e}")
                st.session_state.waiting_for_confirmation = False
    else:
        # User cancelled
        st.session_state.waiting_for_confirmation = False
        with st.chat_message("assistant"):
            cancel_msg = "❌ Command execution cancelled."
            st.markdown(cancel_msg)
            st.session_state.messages.append(
                {"role": "assistant", "content": cancel_msg}
            )


def _identify(args: dict) -> str:
    """A short phrase distinguishing one pending action from another.

    Deliberately only the identifying fields, not every argument: the follow-up
    message asks the agent to reissue its own call, and restating a truncated
    config bundle back at it would invite a paraphrase whose fingerprint no
    longer matches the approval.
    """
    parts = [
        str(args[key])
        for key in ("stl_path", "file_path", "path", "command", "printer_uuid")
        if args.get(key)
    ]
    return f" for {' on '.join(parts)}" if parts else ""


def render_print_confirmations() -> None:
    """Show a Confirm/Cancel card for each printer action awaiting approval.

    Buttons rather than the typed "yes" the CLI flow uses. A click is something
    only a person at the keyboard can produce; chat text is not, and the whole
    point of the gate is that the model cannot approve its own call.

    Rendered on every rerun for as long as something is pending, so the card
    survives the turn that produced it. Confirming re-submits a short message so
    the agent calls the tool again -- this time the gate finds a matching
    approval, consumes it, and lets the call through.
    """
    pending = print_confirmation.pending_confirmations()
    if not pending:
        return

    for token, entry in pending.items():
        with st.container(border=True):
            args = entry.get("args") or {}
            # Unset optional arguments are noise in a safety decision; the
            # server's own defaults apply either way.
            shown = {
                key: value
                for key, value in args.items()
                if value is not None and value != ""
            }
            if print_confirmation.starts_print(entry["tool"], args):
                # The consequence, not the tool name, is what the person is
                # actually deciding about. The model already gets this warning;
                # showing it only there would tell the machine and not the human.
                st.error(
                    "🖨️ **This will START A PRINT on physical hardware.**\n\n"
                    "Nothing has been sent to the printer yet."
                )
            else:
                st.warning(
                    "🖨️ **Printer action awaiting your confirmation.**\n\n"
                    "Nothing has been sent to the printer yet."
                )
            # st.code, not st.markdown: every value below originates in an
            # LLM-generated tool call. Interpolated into Markdown, a value
            # carrying a backtick or a newline escapes its code span and can
            # rewrite the card the user is reading to decide whether to move
            # real hardware. st.code renders its argument literally.
            st.code(
                "\n".join(
                    [f"tool: {entry['tool']}"]
                    + [
                        f"{key}: {print_confirmation._format_value(args[key])}"
                        for key in sorted(shown)
                    ]
                ),
                language=None,
            )
            omitted = len(args) - len(shown)
            if omitted:
                st.caption(f"{omitted} optional argument(s) left at their default.")
            confirm_col, cancel_col = st.columns(2)
            if confirm_col.button(
                "✅ Confirm and run",
                key=f"print_confirm_{token}",
                type="primary",
                width="stretch",
            ):
                print_confirmation.approve(token)
                # Name the action. With two cards open -- especially two calls to
                # the same tool -- a generic "I confirm" leaves the agent unable
                # to tell which was approved, so it may retry the wrong one. The
                # arguments themselves are not restated: the approval is
                # fingerprinted over the exact call, so the agent has to reissue
                # the one it already made rather than a paraphrase of it.
                st.session_state.selected_suggestion = (
                    f"I confirm the {entry['tool']} action"
                    f"{_identify(args)}. Please repeat that exact tool call now, "
                    "with exactly the same arguments as before."
                )
                st.rerun()
            if cancel_col.button(
                "✖️ Cancel",
                key=f"print_cancel_{token}",
                width="stretch",
            ):
                print_confirmation.cancel(token)
                st.rerun()
