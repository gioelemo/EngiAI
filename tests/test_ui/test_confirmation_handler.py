"""
Tests for src/ui/confirmation_handler.py — format_tool_calls_for_display.

format_tool_calls_for_display is a pure function with no Streamlit dependency.
"""

from unittest.mock import patch

import pytest

from src.ui.confirmation_handler import (
    format_tool_calls_for_display,
    resolve_messages_before,
)
from tests.test_ui.conftest import make_st

# --- empty / all-safe input ---


@pytest.mark.unit
def test_empty_list_returns_empty_string():
    """No tool calls → empty string."""
    assert format_tool_calls_for_display([]) == ""


@pytest.mark.unit
def test_only_safe_tool_skipped():
    """open_gui_application is a safe tool and must not appear in output."""
    tool_calls = [{"name": "open_gui_application", "args": {"app": "terminal"}}]
    result = format_tool_calls_for_display(tool_calls)
    assert result == ""


@pytest.mark.unit
def test_multiple_safe_tools_all_skipped():
    """Multiple safe-tool entries → empty output, not an empty-line artifact."""
    tool_calls = [
        {"name": "open_gui_application", "args": {}},
        {"name": "open_gui_application", "args": {}},
    ]
    assert format_tool_calls_for_display(tool_calls) == ""


# --- execute_cli_command ---


@pytest.mark.unit
def test_execute_cli_command_with_all_fields():
    """execute_cli_command → command block, working dir, and timeout all present."""
    tool_calls = [
        {
            "name": "execute_cli_command",
            "args": {
                "command": "ls -la",
                "working_dir": "/home/user",
                "timeout": 60,
            },
        }
    ]
    result = format_tool_calls_for_display(tool_calls)

    assert "ls -la" in result
    assert "/home/user" in result
    assert "60s" in result
    assert "```bash" in result


@pytest.mark.unit
def test_execute_cli_command_without_working_dir():
    """execute_cli_command without working_dir → no working directory line."""
    tool_calls = [
        {
            "name": "execute_cli_command",
            "args": {"command": "pwd"},
        }
    ]
    result = format_tool_calls_for_display(tool_calls)

    assert "pwd" in result
    assert "Working directory" not in result


@pytest.mark.unit
def test_execute_cli_command_default_timeout():
    """execute_cli_command without explicit timeout → default 300s shown."""
    tool_calls = [
        {
            "name": "execute_cli_command",
            "args": {"command": "echo hi"},
        }
    ]
    result = format_tool_calls_for_display(tool_calls)
    assert "300s" in result


# --- unknown tool ---


@pytest.mark.unit
def test_unknown_tool_shows_name_and_args():
    """Unrecognised tool name → tool name and args both appear in output."""
    tool_calls = [
        {
            "name": "run_simulation",
            "args": {"volfrac": 0.35, "rmin": 3.0},
        }
    ]
    result = format_tool_calls_for_display(tool_calls)

    assert "run_simulation" in result
    assert "volfrac" in result


@pytest.mark.unit
def test_unknown_tool_without_args():
    """Unrecognised tool with empty args dict → name shown, no args line."""
    tool_calls = [{"name": "my_tool", "args": {}}]
    result = format_tool_calls_for_display(tool_calls)

    assert "my_tool" in result
    # Empty args dict is falsy — no args line should be added
    assert "Arguments" not in result


# --- mixed tool calls ---


@pytest.mark.unit
def test_safe_tool_mixed_with_cli_command():
    """Safe tool + execute_cli_command → only the command appears in output."""
    tool_calls = [
        {"name": "open_gui_application", "args": {"app": "finder"}},
        {"name": "execute_cli_command", "args": {"command": "make build"}},
    ]
    result = format_tool_calls_for_display(tool_calls)

    assert "make build" in result
    assert "open_gui_application" not in result


# ============================================================================
# resolve_messages_before
# ============================================================================


@pytest.mark.unit
def test_resolve_messages_before_uses_the_stored_offset():
    """The stored per-chat offset wins when it is present."""
    st = make_st(messages_before_confirmation=4, agent_state={"messages": ["a"] * 9})

    with patch("src.ui.confirmation_handler.st", st):
        assert resolve_messages_before() == 4


@pytest.mark.unit
def test_resolve_messages_before_accepts_a_zero_offset():
    """0 is a real offset, not a missing one -- it must not trigger the fallback."""
    st = make_st(messages_before_confirmation=0, agent_state={"messages": ["a"] * 9})

    with patch("src.ui.confirmation_handler.st", st):
        assert resolve_messages_before() == 0


@pytest.mark.unit
def test_resolve_messages_before_falls_back_to_the_history_length():
    """With no stored offset, a resume shows nothing rather than everything.

    Falling back to 0 would slice the entire conversation and append it again
    as one duplicate assistant message.
    """
    st = make_st(agent_state={"messages": ["m1", "m2", "m3"]})

    with patch("src.ui.confirmation_handler.st", st):
        assert resolve_messages_before() == 3


@pytest.mark.unit
def test_resolve_messages_before_does_not_touch_agent_state_when_stored():
    """The fallback must be lazy.

    Regression guard. Passing the fallback as a `.get` default evaluated it
    unconditionally, so a missing or malformed agent_state raised even on the
    normal path where the offset is present -- the exact case the fallback is
    there to survive.
    """
    st = make_st(messages_before_confirmation=4, agent_state=None)

    with patch("src.ui.confirmation_handler.st", st):
        assert resolve_messages_before() == 4


# ============================================================================
# _identify
# ============================================================================


@pytest.mark.unit
def test_identify_names_only_the_identifying_fields():
    """The follow-up names the call by its file and printer, not every argument."""
    from src.ui.confirmation_handler import _identify

    args = {
        "stl_path": "outputs/beam.stl",
        "printer_uuid": "uuid-1",
        "config_ini": "a whole bundle",
    }
    assert _identify(args) == " for outputs/beam.stl on uuid-1"


@pytest.mark.unit
def test_identify_is_empty_without_identifying_fields():
    from src.ui.confirmation_handler import _identify

    assert _identify({"start_print": True, "path": ""}) == ""


# ============================================================================
# show_confirmation_prompt
# ============================================================================


@pytest.mark.unit
def test_confirmation_prompt_shows_the_request_and_the_command():
    from src.ui.confirmation_handler import show_confirmation_prompt

    st = make_st(messages=[])
    with (
        patch("src.ui.confirmation_handler.st", st),
        patch(
            "src.ui.confirmation_handler.extract_command_info",
            return_value="**Command to execute:**\n```bash\n$ ls\n```",
        ),
    ):
        show_confirmation_prompt("list my files")

    assert st.session_state.waiting_for_confirmation is True
    shown = st.warning.call_args.args[0]
    assert "> *list my files*" in shown
    assert "$ ls" in shown
    assert "Type **'yes'** to proceed" in shown
    # The prompt is kept in the history as well as shown.
    assert st.session_state.messages == [{"role": "assistant", "content": shown}]


@pytest.mark.unit
def test_confirmation_prompt_without_command_details():
    """No preview available: say a command-line tool will run, still ask."""
    from src.ui.confirmation_handler import show_confirmation_prompt

    st = make_st(messages=[])
    with (
        patch("src.ui.confirmation_handler.st", st),
        patch("src.ui.confirmation_handler.extract_command_info", return_value=""),
    ):
        show_confirmation_prompt("")

    shown = st.warning.call_args.args[0]
    assert "Based on your request" not in shown
    assert "The agent will execute a command-line tool." in shown


# ============================================================================
# handle_confirmation_response
# ============================================================================


def _resume_st(**extra):
    """A session that is waiting on a confirmation, with a resumable agent."""
    from unittest.mock import MagicMock

    st = make_st(
        messages=[],
        waiting_for_confirmation=True,
        config={"configurable": {"thread_id": "t1"}},
        agent_state={"messages": ["before"]},
        messages_before_confirmation=1,
        agent=MagicMock(),
        **extra,
    )
    return st


@pytest.mark.unit
@pytest.mark.parametrize("answer", ["yes", "  Y ", "sì", "OK", "confermo"])
def test_confirming_resumes_the_run_and_records_the_answer(answer):
    from unittest.mock import MagicMock

    from src.ui.confirmation_handler import handle_confirmation_response

    st = _resume_st()
    result = {"messages": ["before", "after"]}
    st.session_state.agent.invoke.return_value = result
    tracker = MagicMock()
    tracker.finish.return_value = {"summary": "1 step"}
    with (
        patch("src.ui.confirmation_handler.st", st),
        patch("src.ui.confirmation_handler.ActivityTracker", return_value=tracker),
        patch("src.ui.confirmation_handler.pull_canvas_after_turn") as pull,
        patch(
            "src.ui.confirmation_handler.format_and_display_messages",
            return_value=("Done.", ["Next?"]),
        ) as fmt,
    ):
        handle_confirmation_response(answer)

    # Resumed from the interrupt (input None) with the live activity panel.
    (input_state, run_config), _ = st.session_state.agent.invoke.call_args
    assert input_state is None
    assert run_config["callbacks"] == [tracker]
    assert run_config["configurable"] == {"thread_id": "t1"}
    # Only what the resume added is shown, and the canvas is read back.
    fmt.assert_called_once_with(["after"])
    pull.assert_called_once_with(result, 1)
    assert st.session_state.waiting_for_confirmation is False
    assert st.session_state.agent_state is result
    assert st.session_state.messages == [
        {
            "role": "assistant",
            "content": "Done.",
            "suggested_prompts": ["Next?"],
            "activity": {"summary": "1 step"},
            "cad": [],
        }
    ]


@pytest.mark.unit
def test_confirming_with_no_visible_reply_appends_nothing():
    from unittest.mock import MagicMock

    from src.ui.confirmation_handler import handle_confirmation_response

    st = _resume_st()
    st.session_state.agent.invoke.return_value = {"messages": ["before"]}
    with (
        patch("src.ui.confirmation_handler.st", st),
        patch("src.ui.confirmation_handler.ActivityTracker", return_value=MagicMock()),
        patch("src.ui.confirmation_handler.pull_canvas_after_turn"),
        patch(
            "src.ui.confirmation_handler.format_and_display_messages",
            return_value=("", []),
        ),
    ):
        handle_confirmation_response("yes")

    assert st.session_state.messages == []
    assert st.session_state.waiting_for_confirmation is False


@pytest.mark.unit
def test_a_failed_resume_reports_the_error_and_stops_waiting():
    from unittest.mock import MagicMock

    from src.ui.confirmation_handler import handle_confirmation_response

    st = _resume_st()
    st.session_state.agent.invoke.side_effect = RuntimeError("ssh down")
    tracker = MagicMock()
    with (
        patch("src.ui.confirmation_handler.st", st),
        patch("src.ui.confirmation_handler.ActivityTracker", return_value=tracker),
    ):
        handle_confirmation_response("yes")

    tracker.fail.assert_called_once()
    assert "ssh down" in st.error.call_args.args[0]
    assert st.session_state.waiting_for_confirmation is False


@pytest.mark.unit
@pytest.mark.parametrize("answer", ["no", "n", "cancel", "maybe later"])
def test_anything_but_a_yes_cancels_without_running(answer):
    from src.ui.confirmation_handler import handle_confirmation_response

    st = _resume_st()
    with patch("src.ui.confirmation_handler.st", st):
        handle_confirmation_response(answer)

    st.session_state.agent.invoke.assert_not_called()
    assert st.session_state.waiting_for_confirmation is False
    assert st.session_state.messages == [
        {"role": "assistant", "content": "❌ Command execution cancelled."}
    ]


# ============================================================================
# extract_command_info
# ============================================================================


def _cli_snapshot(next_nodes, messages):
    from types import SimpleNamespace

    return SimpleNamespace(next=next_nodes, values={"messages": messages})


def _session_with_graph(snapshot, agent_messages=None):
    from unittest.mock import MagicMock

    agent = MagicMock()
    agent.graph.get_state.return_value = snapshot
    agent.cli_agent.model_name = "openai:gpt-4.1"
    agent.cli_agent.temperature = 0.2
    return make_st(
        agent=agent,
        config={"configurable": {"thread_id": "t1"}},
        agent_state={"messages": agent_messages or []},
    )


@pytest.mark.unit
def test_command_preview_shows_the_tool_call_the_cli_agent_would_make():
    """A throwaway CLI agent, interrupted before its tools run, names the command."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from langchain_core.messages import AIMessage, HumanMessage

    from src.ui.confirmation_handler import extract_command_info

    history = [HumanMessage("list my files")]
    st = _session_with_graph(_cli_snapshot(("cli_agent",), history), history)
    preview = MagicMock()
    preview.agent.get_state.return_value = SimpleNamespace(
        values={
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "execute_cli_command",
                            "args": {"command": "ls"},
                            "id": "1",
                        }
                    ],
                )
            ]
        }
    )
    with (
        patch("src.ui.confirmation_handler.st", st),
        patch("src.ui.confirmation_handler.CLIAgent", return_value=preview) as cli_cls,
    ):
        info = extract_command_info()

    assert "$ ls" in info
    cli_cls.assert_called_once_with(
        model_name="openai:gpt-4.1", require_confirmation=True, temperature=0.2
    )
    # Its own thread, so the preview cannot touch the real conversation's checkpoint.
    (_, preview_config), _ = preview.invoke.call_args
    assert preview_config["configurable"]["thread_id"].startswith("cli_preview_")


@pytest.mark.unit
def test_a_failed_preview_falls_back_to_the_users_request():
    from langchain_core.messages import HumanMessage

    from src.ui.confirmation_handler import extract_command_info

    history = [HumanMessage("free up disk space")]
    st = _session_with_graph(_cli_snapshot(("cli_agent",), history), history)
    with (
        patch("src.ui.confirmation_handler.st", st),
        patch(
            "src.ui.confirmation_handler.CLIAgent", side_effect=RuntimeError("no model")
        ),
    ):
        info = extract_command_info()

    assert info == "**Command request:**\n> free up disk space"


@pytest.mark.unit
def test_without_a_request_the_pending_tool_calls_are_shown():
    from langchain_core.messages import AIMessage

    from src.ui.confirmation_handler import extract_command_info

    history = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "execute_cli_command", "args": {"command": "df -h"}, "id": "1"}
            ],
        )
    ]
    st = _session_with_graph(_cli_snapshot((), history), history)
    with patch("src.ui.confirmation_handler.st", st):
        assert "$ df -h" in extract_command_info()


@pytest.mark.unit
def test_command_info_is_empty_when_there_is_nothing_to_show():
    from src.ui.confirmation_handler import extract_command_info

    st = _session_with_graph(_cli_snapshot((), []), [])
    with patch("src.ui.confirmation_handler.st", st):
        assert extract_command_info() == ""


@pytest.mark.unit
def test_command_info_survives_an_unreadable_graph_state():
    from src.ui.confirmation_handler import extract_command_info

    st = _session_with_graph(None)
    st.session_state.agent.graph.get_state.side_effect = RuntimeError("no checkpoint")
    with patch("src.ui.confirmation_handler.st", st):
        assert extract_command_info() == ""


# ============================================================================
# render_print_confirmations -- the card that decides whether hardware moves
# ============================================================================


def _card_st(confirm=False, cancel=False):
    """A mocked st whose Confirm / Cancel columns report the given clicks."""
    from unittest.mock import MagicMock

    st = make_st()
    confirm_col, cancel_col = MagicMock(), MagicMock()
    confirm_col.button.return_value = confirm
    cancel_col.button.return_value = cancel
    st.columns.return_value = (confirm_col, cancel_col)
    return st


def _render(st, pending):
    from src.tools import print_confirmation
    from src.ui.confirmation_handler import render_print_confirmations

    with (
        patch("src.ui.confirmation_handler.st", st),
        patch.object(print_confirmation, "pending_confirmations", return_value=pending),
        patch.object(print_confirmation, "approve") as approve,
        patch.object(print_confirmation, "cancel") as cancel,
    ):
        render_print_confirmations()
    return approve, cancel


@pytest.mark.unit
def test_no_card_when_nothing_is_pending():
    st = _card_st()
    _render(st, {})
    st.container.assert_not_called()


@pytest.mark.unit
def test_a_call_that_starts_a_print_gets_the_red_warning():
    """slice_and_print defaults start_print=True: the person must see that."""
    st = _card_st()
    _render(
        st,
        {
            "tok": {
                "tool": "slice_and_print",
                "args": {"stl_path": "outputs/b.stl", "printer_uuid": "u1"},
            }
        },
    )

    assert "START A PRINT" in st.error.call_args.args[0]
    st.warning.assert_not_called()


@pytest.mark.unit
def test_an_upload_that_does_not_print_gets_the_plain_warning():
    st = _card_st()
    _render(
        st,
        {
            "tok": {
                "tool": "upload_gcode",
                "args": {"file_path": "outputs/b.bgcode", "printer_uuid": "u1"},
            }
        },
    )

    assert "awaiting your confirmation" in st.warning.call_args.args[0]
    st.error.assert_not_called()


@pytest.mark.unit
def test_the_card_lists_the_set_arguments_literally_and_counts_the_rest():
    """Unset optionals are noise; a multi-line value cannot add fake fields."""
    st = _card_st()
    _render(
        st,
        {
            "tok": {
                "tool": "upload_gcode",
                "args": {
                    "file_path": "outputs/b.bgcode",
                    "printer_uuid": "u1\nstart_print: True",
                    "team_id": "",
                    "tool_mapping": None,
                },
            }
        },
    )

    shown = st.code.call_args.args[0].splitlines()
    assert shown == [
        "tool: upload_gcode",
        "file_path: outputs/b.bgcode",
        "printer_uuid: u1 start_print: True",
    ]
    assert st.code.call_args.kwargs == {"language": None}
    assert "2 optional argument(s)" in st.caption.call_args.args[0]


@pytest.mark.unit
def test_confirm_approves_that_call_and_asks_the_agent_to_repeat_it():
    st = _card_st(confirm=True)
    approve, cancel = _render(
        st,
        {
            "tok": {
                "tool": "slice_and_print",
                "args": {"stl_path": "outputs/b.stl", "printer_uuid": "u1"},
            }
        },
    )

    approve.assert_called_once_with("tok")
    cancel.assert_not_called()
    follow_up = st.session_state.selected_suggestion
    assert "slice_and_print" in follow_up
    assert "outputs/b.stl on u1" in follow_up
    assert "exactly the same arguments" in follow_up
    st.rerun.assert_called_once()


@pytest.mark.unit
def test_cancel_drops_the_call_without_approving_it():
    st = _card_st(cancel=True)
    approve, cancel = _render(
        st,
        {"tok": {"tool": "send_printer_command", "args": {"command": "STOP_PRINT"}}},
    )

    cancel.assert_called_once_with("tok")
    approve.assert_not_called()
    assert "selected_suggestion" not in st.session_state
    st.rerun.assert_called_once()
