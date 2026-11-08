"""One chat turn through ``process_user_input``, branch by branch.

Every collaborator it reaches -- the agent, the database, MMORE, speech, the
canvas and the confirmation flow -- is replaced in ``streamlit_app``'s namespace,
and ``st`` is a mock with a fake session state. Each test sends one message and
checks what the turn leaves behind: the chat history, the agent's state, what
was saved, and what the user was shown.

The turn ends with ``st.rerun()``, which in Streamlit raises a BaseException
(``RerunException``), so the function's ``except Exception`` never sees it. The
stand-in below is a BaseException for the same reason; an ordinary exception
would route every passing turn through the error branch.
"""

from __future__ import annotations

import base64
import io
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.ui import streamlit_app
from tests.test_ui.conftest import make_st


class _StreamlitRerunError(BaseException):
    """Stands in for Streamlit's RerunException, which is not an Exception."""


class _Recording(io.BytesIO):
    """A recorded clip as st.chat_input hands it over: a stream with a type."""

    type = "audio/wav"


class _Turn:
    """A patched-out environment for one ``process_user_input`` call."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, **session: Any) -> None:
        self.agent = MagicMock()
        self.agent.invoke.side_effect = self._invoke
        self.resumed: dict[str, Any] | None = None
        defaults: dict[str, Any] = {
            "waiting_for_confirmation": False,
            "messages": [],
            "agent_state": {"messages": []},
            "config": {"configurable": {"thread_id": "t1"}},
            "active_chat_id": None,
            "agent": self.agent,
        }
        self.st = make_st(**{**defaults, **session})
        self.st.rerun.side_effect = _StreamlitRerunError
        self.tracker = MagicMock()
        self.tracker.finish.return_value = {"summary": "1 step"}
        self.db = MagicMock()
        self.db.add_message.return_value = 42
        self.hpc_callbacks: list[Any] = []
        self.mmore = MagicMock()
        self.patched = {
            "st": self.st,
            "ensure_agent": lambda: self.agent,
            "get_supervisor_init_error": lambda: None,
            "ActivityTracker": lambda *_a, **_k: self.tracker,
            "set_hpc_progress_callback": self.hpc_callbacks.append,
            "set_mmore_progress_callback": MagicMock(),
            "_push_canvas_before_turn": MagicMock(),
            "_pull_canvas_after_turn": MagicMock(),
            "check_streamlit_interrupt": lambda: (False, ""),
            "format_and_display_messages": MagicMock(
                return_value=("The answer.", ["Next?"])
            ),
            "save_active_chat_to_storage": MagicMock(),
            "get_db": lambda: self.db,
            "get_selected_model": lambda: "openai:gpt-4.1",
            "convergence_charts": lambda _msgs: [],
            # The part log is read from the chat's database, which a test never has.
            "turn_mark": lambda _chat: None,
            "turn_parts": lambda _chat, _mark: ([], []),
            "attach_turn_events": MagicMock(),
            "user_changes_note": lambda _chat: None,
            "configured_providers": frozenset,
            "show_confirmation_prompt": MagicMock(),
            "handle_confirmation_response": MagicMock(),
            "transcribe_audio": MagicMock(return_value="transcribed"),
            "process_uploaded_images": MagicMock(return_value=([], [])),
            "MMOREClient": lambda: self.mmore,
            "generate_speech": MagicMock(return_value=None),
            "resolve_voice": MagicMock(return_value=("Alloy", "alloy")),
        }
        for name, value in self.patched.items():
            monkeypatch.setattr(streamlit_app, name, value)

    def _invoke(self, state, _config):
        if state is None:  # resuming an interrupted run
            return self.resumed
        return {"messages": [*state["messages"], AIMessage("The answer.")]}

    @property
    def session(self):
        return self.st.session_state

    def send(self, user_input: Any) -> bool:
        """Run the turn; True when it ended by asking Streamlit to rerun."""
        try:
            streamlit_app.process_user_input(user_input)
        except _StreamlitRerunError:
            return True
        return False


@pytest.fixture
def turn(monkeypatch):
    return lambda **session: _Turn(monkeypatch, **session)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


# --- An agent that would not start -------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("init_error", "phrase"),
    [
        ("Invalid API key", "failed to initialize: Invalid API key"),
        (None, "could not start"),
    ],
)
def test_no_agent_explains_and_runs_nothing(turn, monkeypatch, init_error, phrase):
    t = turn()
    monkeypatch.setattr(streamlit_app, "ensure_agent", lambda: None)
    monkeypatch.setattr(streamlit_app, "get_supervisor_init_error", lambda: init_error)

    assert t.send("hello") is False
    assert phrase in t.st.error.call_args.args[0]
    assert t.session.messages == []


# --- A plain turn ------------------------------------------------------------------


@pytest.mark.unit
def test_a_plain_turn_records_both_sides_and_reruns(turn):
    t = turn()

    assert t.send("What is IoU?") is True

    user, answer = t.session.messages
    assert user == {"role": "user", "content": "What is IoU?"}
    assert answer == {
        "role": "assistant",
        "content": "The answer.",
        "suggested_prompts": ["Next?"],
        "activity": {"summary": "1 step"},
        "model": "openai:gpt-4.1",
        "charts": [],
        "cad": [],
    }
    # The agent saw the message, with the live activity panel in its config.
    (state, config), _ = t.agent.invoke.call_args
    assert isinstance(state["messages"][0], HumanMessage)
    assert config["callbacks"] == [t.tracker]
    assert config["configurable"] == {"thread_id": "t1"}
    # Only this turn's reply is displayed, and the progress callbacks are cleared.
    shown = t.patched["format_and_display_messages"].call_args
    assert [m.content for m in shown.args[0]] == ["The answer."]
    assert shown.kwargs == {"use_streaming": False}
    assert t.hpc_callbacks[-1] is None
    t.patched["save_active_chat_to_storage"].assert_called_once()


@pytest.mark.unit
def test_the_users_part_changes_reach_the_agent_and_not_the_transcript(
    turn, monkeypatch
):
    t = turn(active_chat_id="c1")
    monkeypatch.setattr(
        streamlit_app, "user_changes_note", lambda chat: f"[CAD update] in {chat}"
    )

    assert t.send("Make it thicker") is True

    (state, _), _ = t.agent.invoke.call_args
    assert [m.content for m in state["messages"]] == [
        "[CAD update] in c1",
        "Make it thicker",
    ]
    assert [m["content"] for m in t.session.messages] == [
        "Make it thicker",
        "The answer.",
    ]
    shown = t.patched["format_and_display_messages"].call_args
    assert [m.content for m in shown.args[0]] == ["The answer."]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("user_input", "text"),
    [
        ({"text": "from a dict", "files": []}, "from a dict"),
        (
            SimpleNamespace(text="from chat_input", files=None, audio=None),
            "from chat_input",
        ),
        (SimpleNamespace(text=None, files=None), ""),
        (12345, "12345"),
    ],
    ids=["dict", "chat-input-value", "chat-input-empty", "other"],
)
def test_each_input_form_becomes_the_message_text(turn, user_input, text):
    t = turn()
    t.send(user_input)
    assert t.session.messages[0]["content"] == text


@pytest.mark.unit
def test_a_reply_with_no_text_says_the_agent_is_still_working(turn):
    t = turn()
    t.patched["format_and_display_messages"].return_value = ("", [])

    assert t.send("hi") is True
    assert t.st.info.call_args.args[0] == "Agent is processing... (no response yet)"
    assert [m["role"] for m in t.session.messages] == ["user"]


@pytest.mark.unit
def test_a_failed_run_reports_it_and_drops_the_message_from_the_agents_state(turn):
    t = turn()
    t.agent.invoke.side_effect = RuntimeError("provider timeout")

    assert t.send("hi") is False
    t.tracker.fail.assert_called_once()
    assert t.st.error.call_args.args[0] == "❌ **Error:** provider timeout"
    # Not left half-sent in the agent's history, but still saved for the user.
    assert t.session.agent_state["messages"] == []
    assert t.session.messages[0]["content"] == "hi"
    t.patched["save_active_chat_to_storage"].assert_called_once()


# --- Saving to the database --------------------------------------------------------


@pytest.mark.unit
def test_both_messages_are_saved_and_the_answer_keeps_its_row_id(turn):
    t = turn(active_chat_id="chat-1")
    t.send("hi")

    user_call, answer_call = t.db.add_message.call_args_list
    assert user_call.kwargs == {
        "conversation_id": "chat-1",
        "role": "user",
        "content": "hi",
        "attachments": None,
    }
    assert answer_call.kwargs["model"] == "openai:gpt-4.1"
    assert answer_call.kwargs["activity"] == {"summary": "1 step"}
    assert answer_call.kwargs["charts"] is None  # an empty list is stored as NULL
    # The rating widget is keyed by this id.
    assert t.session.messages[1]["id"] == 42


# --- A confirmation, an interrupt, an auto-resume ----------------------------------


@pytest.mark.unit
def test_a_pending_confirmation_takes_the_message_as_the_answer(turn):
    t = turn(waiting_for_confirmation=True)

    assert t.send("yes") is False
    t.patched["handle_confirmation_response"].assert_called_once_with("yes")
    t.agent.invoke.assert_not_called()
    assert t.session.messages == []


@pytest.mark.unit
def test_a_command_waits_for_confirmation_instead_of_answering(turn, monkeypatch):
    t = turn()
    monkeypatch.setattr(
        streamlit_app, "check_streamlit_interrupt", lambda: (True, "clean the logs")
    )

    assert t.send("clean the logs") is False
    t.patched["show_confirmation_prompt"].assert_called_once_with("clean the logs")
    t.tracker.finish.assert_called_once_with(waiting=True)
    # Where the resumed run's messages will start.
    assert t.session.messages_before_confirmation == 1
    assert [m["role"] for m in t.session.messages] == ["user"]


@pytest.mark.unit
def test_a_question_routed_to_the_cli_agent_resumes_on_its_own(turn, monkeypatch):
    t = turn()
    t.resumed = {"messages": [HumanMessage("q"), AIMessage("Resumed answer.")]}
    monkeypatch.setattr(
        streamlit_app, "check_streamlit_interrupt", lambda: (True, "__AUTO_RESUME__")
    )

    assert t.send("what does ls do?") is True
    assert t.agent.invoke.call_count == 2
    assert t.agent.invoke.call_args.args[0] is None  # resumed, not restarted
    # Both runs are read back for drawings.
    assert t.patched["_pull_canvas_after_turn"].call_count == 2
    t.patched["show_confirmation_prompt"].assert_not_called()
    assert t.session.agent_state is t.resumed


# --- Voice -------------------------------------------------------------------------


@pytest.mark.unit
def test_a_recording_is_transcribed_and_kept_with_the_message(turn):
    t = turn(voice_enabled=True, voice_input_enabled=True, active_chat_id="chat-1")
    recording = _Recording(b"RIFF-wav-bytes")

    t.send({"text": "", "files": [], "audio": recording})

    message = t.session.messages[0]
    assert message["content"] == "transcribed"
    assert message["audio"] == {
        "data": _b64(b"RIFF-wav-bytes"),
        "format": "audio/wav",
        "transcribed": True,
    }
    # The database keeps only the base64 and the bare format.
    saved = t.db.add_message.call_args_list[0].kwargs["attachments"]
    assert saved == {"audio": {"data": _b64(b"RIFF-wav-bytes"), "format": "wav"}}


@pytest.mark.unit
def test_a_silent_recording_is_labelled_as_such(turn):
    t = turn(voice_enabled=True, voice_input_enabled=True)
    t.patched["transcribe_audio"].return_value = "   "

    t.send({"text": "", "files": [], "audio": _Recording(b"x")})
    assert t.session.messages[0]["content"] == "[Voice message - no speech detected]"


@pytest.mark.unit
def test_recordings_are_ignored_while_voice_input_is_off(turn):
    t = turn(voice_enabled=True, voice_input_enabled=False)
    t.send({"text": "typed", "files": [], "audio": _Recording(b"x")})

    t.patched["transcribe_audio"].assert_not_called()
    assert t.session.messages[0] == {"role": "user", "content": "typed"}


@pytest.mark.unit
def test_the_answer_is_spoken_when_voice_output_is_on(turn, monkeypatch):
    t = turn(voice_enabled=True, voice_output_enabled=True, voice_provider="openai")
    monkeypatch.setattr(
        streamlit_app, "configured_providers", lambda: frozenset({"openai"})
    )
    t.patched["generate_speech"].return_value = (b"mp3-bytes", "mp3")

    t.send("hi")

    t.patched["generate_speech"].assert_called_once_with("The answer.", "alloy")
    assert t.session.messages[1]["audio"] == {
        "data": _b64(b"mp3-bytes"),
        "format": "mp3",
        "voice": "Alloy",
    }


# --- Attachments ---------------------------------------------------------------------


@pytest.mark.unit
def test_an_image_reaches_the_agent_as_a_multimodal_message(turn):
    t = turn()
    png = _b64(b"\x89PNG")
    t.patched["process_uploaded_images"].return_value = (
        [{"type": "image/png", "name": "beam.png", "data": png}],
        [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}}],
    )

    t.send({"text": "what is this?", "files": ["upload"]})

    content = t.session.agent_state["messages"][0].content
    assert content[0] == {"type": "text", "text": "what is this?"}
    assert content[1]["type"] == "image_url"
    t.st.image.assert_called_once()
    assert t.session.messages[0]["images"][0]["name"] == "beam.png"


def _pdf_upload(t):
    pdf = _b64(b"%PDF-1.4")
    t.patched["process_uploaded_images"].return_value = (
        [{"type": "application/pdf", "name": "paper.pdf", "data": pdf}],
        [
            {
                "type": "image_url",
                "image_url": {"url": f"data:application/pdf;base64,{pdf}"},
            }
        ],
    )


@pytest.mark.unit
def test_add_to_knowledge_indexes_the_pdf_without_running_the_agent(turn):
    t = turn(active_chat_id="chat-1")
    _pdf_upload(t)

    assert t.send({"text": "Add to knowledge base", "files": ["upload"]}) is False

    kwargs = t.mmore.upload_file.call_args.kwargs
    assert (kwargs["file_id"], kwargs["original_name"]) == ("paper", "paper.pdf")
    t.agent.invoke.assert_not_called()
    reply = t.session.messages[-1]["content"]
    assert reply.startswith("✅ Successfully added 'paper.pdf'")
    assert t.db.add_message.call_args.kwargs["role"] == "assistant"


@pytest.mark.unit
def test_a_pdf_with_a_question_is_indexed_and_then_answered(turn):
    """Not the shortcut: the PDF is uploaded, and the agent answers -- text only."""
    t = turn()
    _pdf_upload(t)

    assert t.send({"text": "summarise it", "files": ["upload"]}) is True
    t.mmore.upload_file.assert_called_once()
    # PDFs reach the agent through MMORE, never as an image part.
    assert t.session.agent_state["messages"][0].content == "summarise it"


@pytest.mark.unit
def test_a_failed_pdf_upload_is_reported_and_the_turn_goes_on(turn):
    t = turn()
    _pdf_upload(t)
    t.mmore.upload_file.side_effect = RuntimeError("MMORE is down")

    assert t.send({"text": "summarise it", "files": ["upload"]}) is True
    assert (
        "Error uploading 'paper.pdf' to MMORE: MMORE is down"
        in t.st.error.call_args.args[0]
    )


# --- Progress from tools inside the run ---------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("auto_add", "expect_pending", "expect_monitored"),
    [(False, ["4242"], {}), (True, None, {"4242"})],
)
def test_a_submitted_job_is_offered_or_added_to_the_monitor(
    turn, auto_add, expect_pending, expect_monitored
):
    t = turn(job_monitor_auto_add=auto_add)
    t.send("train the model")
    callback = t.hpc_callbacks[0]  # the one set before the run, not the cleared None

    callback("transfer", "Transferring train.slurm to Euler")
    callback("complete", "Job submitted successfully! Job ID: 4242")

    assert t.session.get("pending_job_monitor") == expect_pending
    assert set(t.session.get("monitored_jobs", {})) == set(expect_monitored)


@pytest.mark.unit
def test_a_recording_given_as_raw_bytes_is_stored_too(turn):
    t = turn(voice_enabled=True, voice_input_enabled=True)
    t.send({"text": "", "files": [], "audio": b"raw-wav"})

    audio = t.session.messages[0]["audio"]
    assert audio["data"] == _b64(b"raw-wav")
    assert audio["format"] == "audio/wav"  # bytes carry no type, so the default


@pytest.mark.unit
def test_a_named_sized_upload_is_transcribed_like_any_recording(turn):
    class _NamedRecording(_Recording):
        name = "voice.wav"
        size = 9

    t = turn(voice_enabled=True, voice_input_enabled=True)
    t.send({"text": "", "files": [], "audio": _NamedRecording(b"RIFF-data")})
    assert t.session.messages[0]["content"] == "transcribed"


@pytest.mark.unit
def test_mmore_failing_to_start_is_reported_and_the_turn_goes_on(turn, monkeypatch):
    t = turn()
    _pdf_upload(t)

    def _no_mmore():
        raise ConnectionError("MMORE_RAG_URL unreachable")

    monkeypatch.setattr(streamlit_app, "MMOREClient", _no_mmore)

    assert t.send({"text": "summarise it", "files": ["upload"]}) is True
    assert (
        t.st.error.call_args.args[0]
        == "Error processing PDF: MMORE_RAG_URL unreachable"
    )


@pytest.mark.unit
def test_spoken_audio_is_saved_with_the_answer(turn, monkeypatch):
    t = turn(
        voice_enabled=True,
        voice_output_enabled=True,
        voice_provider="openai",
        active_chat_id="chat-1",
    )
    monkeypatch.setattr(
        streamlit_app, "configured_providers", lambda: frozenset({"openai"})
    )
    t.patched["generate_speech"].return_value = (b"mp3-bytes", "mp3")

    t.send("hi")

    saved = t.db.add_message.call_args_list[-1].kwargs["attachments"]
    assert saved == {
        "audio": {"data": _b64(b"mp3-bytes"), "format": "mp3", "voice": "Alloy"}
    }
