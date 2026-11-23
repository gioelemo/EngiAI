"""Voice input and output through each provider, and how each failure is told.

The provider SDK clients live in session state, so these replace them with
mocks: nothing calls OpenAI, ElevenLabs or Google. What they pin is what the
user sees -- a transcript, silence with a reason, or audio -- for a missing
client, an empty transcript, an exhausted quota, a rejected key and anything
else.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.ui import streamlit_app
from tests.test_ui.conftest import make_st

_ERRORS = [
    ("Error code: 429 - insufficient_quota", "warning", "quota exceeded"),
    ("Error code: 401 - Unauthorized", "error", "authentication failed"),
    ("connection reset by peer", "warning", "failed"),
]


def _run(st, fn, *args):
    with patch.object(streamlit_app, "st", st):
        return fn(*args)


def _shown(st, level: str) -> str:
    return getattr(st, level).call_args.args[0]


# --- OpenAI speech-to-text --------------------------------------------------------


def _openai_st(text="hello world"):
    client = MagicMock()
    client.audio.transcriptions.create.return_value = SimpleNamespace(text=text)
    return make_st(openai_client=client), client


@pytest.mark.unit
def test_openai_transcription_needs_a_client():
    st = make_st(openai_client=None)
    assert _run(st, streamlit_app.transcribe_audio_openai, b"wav") is None


@pytest.mark.unit
def test_a_named_upload_is_sent_as_it_is():
    st, client = _openai_st()
    upload = io.BytesIO(b"RIFF....")
    upload.name = "recording.wav"

    assert _run(st, streamlit_app.transcribe_audio_openai, upload) == "hello world"
    assert client.audio.transcriptions.create.call_args.kwargs["file"] is upload


@pytest.mark.unit
@pytest.mark.parametrize(
    "audio", [b"RIFF....", io.BytesIO(b"RIFF....")], ids=["bytes", "stream"]
)
def test_raw_audio_goes_through_a_temp_wav_that_is_then_removed(audio):
    """Whisper needs a named file; the temp copy must not outlive the call."""
    st, client = _openai_st()
    seen = {}

    def _create(*, file, **_):
        seen["path"] = Path(file.name)
        seen["content"] = file.read()
        return SimpleNamespace(text="hi")

    client.audio.transcriptions.create.side_effect = _create

    assert _run(st, streamlit_app.transcribe_audio_openai, audio) == "hi"
    assert seen["path"].suffix == ".wav"
    assert seen["content"] == b"RIFF...."
    assert not seen["path"].exists()


@pytest.mark.unit
@pytest.mark.parametrize("text", [None, "", "   "])
def test_an_empty_openai_transcript_says_no_speech_was_heard(text):
    st, _ = _openai_st(text)
    upload = io.BytesIO(b"x")
    upload.name = "r.wav"

    assert _run(st, streamlit_app.transcribe_audio_openai, upload) is None
    assert "No speech detected" in _shown(st, "warning")


@pytest.mark.unit
@pytest.mark.parametrize(("error", "level", "phrase"), _ERRORS)
def test_openai_transcription_failures_are_explained(error, level, phrase):
    st, client = _openai_st()
    client.audio.transcriptions.create.side_effect = RuntimeError(error)
    upload = io.BytesIO(b"x")
    upload.name = "r.wav"

    assert _run(st, streamlit_app.transcribe_audio_openai, upload) is None
    assert phrase in _shown(st, level)


# --- ElevenLabs speech-to-text ----------------------------------------------------


def _elevenlabs_st(text="hello"):
    client = MagicMock()
    client.speech_to_text.convert.return_value = SimpleNamespace(text=text)
    return make_st(elevenlabs_client=client), client


@pytest.mark.unit
def test_elevenlabs_transcription_needs_a_client():
    st = make_st(elevenlabs_client=None)
    assert _run(st, streamlit_app.transcribe_audio_elevenlabs, b"x") is None


@pytest.mark.unit
def test_elevenlabs_transcribes_with_its_stt_model():
    st, client = _elevenlabs_st()
    audio = io.BytesIO(b"x")

    assert _run(st, streamlit_app.transcribe_audio_elevenlabs, audio) == "hello"
    kwargs = client.speech_to_text.convert.call_args.kwargs
    assert kwargs == {"file": audio, "model_id": streamlit_app.ELEVENLABS_STT_MODEL}


@pytest.mark.unit
@pytest.mark.parametrize("text", [None, "", "  "])
def test_an_empty_elevenlabs_transcript_says_no_speech_was_heard(text):
    st, _ = _elevenlabs_st(text)
    assert _run(st, streamlit_app.transcribe_audio_elevenlabs, io.BytesIO(b"x")) is None
    assert "No speech detected" in _shown(st, "warning")


@pytest.mark.unit
@pytest.mark.parametrize("provider", ["openai", "elevenlabs"])
def test_what_was_said_is_not_logged(provider, caplog):
    """Only the length: on a shared machine everyone can read the logs."""
    said = "my euler password is hunter2"
    if provider == "openai":
        st, _ = _openai_st(said)
        audio = io.BytesIO(b"x")
        audio.name = "r.wav"
        fn = streamlit_app.transcribe_audio_openai
    else:
        st, _ = _elevenlabs_st(said)
        audio = io.BytesIO(b"x")
        fn = streamlit_app.transcribe_audio_elevenlabs

    with caplog.at_level(logging.DEBUG):
        assert _run(st, fn, audio) == said

    assert "hunter2" not in caplog.text
    assert f"{len(said)} characters" in caplog.text


@pytest.mark.unit
@pytest.mark.parametrize(
    ("error", "level", "phrase"),
    [
        ("quota_exceeded", "warning", "quota exceeded"),
        ("status_code: 401", "error", "authentication failed"),
        ("timeout", "warning", "transcription failed"),
    ],
)
def test_elevenlabs_transcription_failures_are_explained(error, level, phrase):
    st, client = _elevenlabs_st()
    client.speech_to_text.convert.side_effect = RuntimeError(error)

    assert _run(st, streamlit_app.transcribe_audio_elevenlabs, io.BytesIO(b"x")) is None
    assert phrase in _shown(st, level)


# --- Text-to-speech ---------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("fn", "client_key", "env_var"),
    [
        (streamlit_app.generate_speech_openai, "openai_client", "OPENAI_API_KEY"),
        (
            streamlit_app.generate_speech_elevenlabs,
            "elevenlabs_client",
            "ELEVENLABS_API_KEY",
        ),
    ],
)
def test_speech_without_a_client_explains_instead_of_staying_silent(
    fn, client_key, env_var
):
    st = make_st(**{client_key: None})
    assert _run(st, fn, "hi", "voice") is None
    assert env_var in _shown(st, "warning")


@pytest.mark.unit
@pytest.mark.parametrize(("error", "level", "phrase"), _ERRORS)
def test_openai_speech_failures_are_explained(error, level, phrase):
    client = MagicMock()
    client.audio.speech.create.side_effect = RuntimeError(error)
    st = make_st(openai_client=client)

    assert _run(st, streamlit_app.generate_speech_openai, "hi", "alloy") is None
    assert phrase in _shown(st, level).lower()


@pytest.mark.unit
def test_elevenlabs_speech_joins_the_streamed_chunks():
    client = MagicMock()
    client.text_to_speech.convert.return_value = iter([b"ID3", b"..", b"!"])
    st = make_st(elevenlabs_client=client)

    assert _run(st, streamlit_app.generate_speech_elevenlabs, "hi", "v1") == (
        b"ID3..!",
        "mp3",
    )
    kwargs = client.text_to_speech.convert.call_args.kwargs
    assert (kwargs["voice_id"], kwargs["output_format"]) == ("v1", "mp3_44100_128")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("error", "level", "phrase"),
    [
        ("quota_exceeded", "warning", "quota exceeded"),
        ("401 Unauthorized", "error", "authentication failed"),
        ("timeout", "warning", "voice generation failed"),
    ],
)
def test_elevenlabs_speech_failures_are_explained(error, level, phrase):
    client = MagicMock()
    client.text_to_speech.convert.side_effect = RuntimeError(error)
    st = make_st(elevenlabs_client=client)

    assert _run(st, streamlit_app.generate_speech_elevenlabs, "hi", "v1") is None
    assert phrase in _shown(st, level).lower()


# --- The lazily built Gemini client -----------------------------------------------


@pytest.mark.unit
def test_an_existing_google_client_is_reused():
    sentinel = object()
    st = make_st(google_client=sentinel)
    assert _run(st, streamlit_app._get_google_client) is sentinel


@pytest.mark.unit
def test_no_google_client_without_a_real_key():
    st = make_st(google_client=None)
    with patch.object(streamlit_app.config, "google_api_key", "replace-me"):
        assert _run(st, streamlit_app._get_google_client) is None


@pytest.mark.unit
def test_the_google_client_is_built_once_with_the_explicit_key_on_v1beta():
    """google-genai 3 defaults to v1, which rejects speechConfig: TTS needs v1beta."""
    from google import genai
    from google.genai import types

    st = make_st(google_client=None)
    with (
        patch.object(streamlit_app.config, "google_api_key", "AIza-real-looking-key"),
        patch.object(genai, "Client", return_value="client") as client_cls,
    ):
        assert _run(st, streamlit_app._get_google_client) == "client"
        assert _run(st, streamlit_app._get_google_client) == "client"

    client_cls.assert_called_once_with(
        api_key="AIza-real-looking-key",
        http_options=types.HttpOptions(api_version="v1beta"),
    )
