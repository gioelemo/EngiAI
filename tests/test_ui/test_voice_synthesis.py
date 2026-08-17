"""
Tests for the speech synthesis and transcription routing in streamlit_app.py.

These are the first tests to exercise generate_speech* directly. They matter
most for the Gemini path, which has three failure modes the other providers do
not: a request that has to read as a transcript, a response whose audio part is
not necessarily first, and a candidate that is intermittently empty with no
exception raised.
"""

import sys
import wave
from unittest.mock import MagicMock, patch

import pytest

from src.ui.voices import PROVIDERS
from tests.test_ui.conftest import make_st

# ---------------------------------------------------------------------------
# streamlit_app.py has a circular import chain (chat <-> streamlit_app).
# Break it by pre-loading lightweight mock modules before the real import.
# ---------------------------------------------------------------------------
_STUBBED = []
for _mod in ("src.ui.chat", "src.ui.home", "src.ui.wandb_report"):
    if _mod not in sys.modules:
        sys.modules[_mod] = MagicMock()
        _STUBBED.append(_mod)

import src.ui  # noqa: E402
from src.ui import streamlit_app  # noqa: E402

# Drop the stubs now the circular import is resolved -- including
# src.ui.streamlit_app itself, which was constructed while they were installed.
# Leaving either behind poisons later tests in a collection-order-dependent way.
# This module keeps its own reference above, so nothing here is affected.
for _mod in [*_STUBBED, "src.ui.streamlit_app"]:
    sys.modules.pop(_mod, None)

# Popping sys.modules is not enough on its own: importing a submodule also sets
# it as an attribute of its parent package, and `from src.ui import
# streamlit_app` resolves that attribute without re-importing. A later test
# using that form would get this poisoned module back. (The three stubs above
# need no equivalent -- they were injected into sys.modules rather than
# imported, so no parent attribute was ever set.)
src.ui.__dict__.pop("streamlit_app", None)


PCM = b"\x00\x01" * 1000
GEMINI_MIME = "audio/L16;codec=pcm;rate=24000"


def _google_response(pcm: bytes = PCM, mime: str = GEMINI_MIME) -> MagicMock:
    """A generate_content response carrying one inline audio part."""
    blob = MagicMock(data=pcm, mime_type=mime)
    part = MagicMock(inline_data=blob)
    return MagicMock(candidates=[MagicMock(content=MagicMock(parts=[part]))])


def _empty_response() -> MagicMock:
    """The failure Gemini returns intermittently: a candidate with no content."""
    return MagicMock(candidates=[MagicMock(content=None)])


def _google_client(*responses) -> MagicMock:
    client = MagicMock()
    client.models.generate_content.side_effect = list(responses)
    return client


# --- the dispatch tables must match the registry ---


@pytest.mark.unit
def test_every_registered_provider_has_a_synthesis_function():
    """voices.py tells contributors to add one; nothing enforced it.

    generate_speech indexes _TTS_FUNCS after resolve_provider has guaranteed
    membership in PROVIDERS, so a missing entry surfaces as a KeyError on the
    first spoken reply rather than as graceful degradation.
    """
    assert set(streamlit_app._TTS_FUNCS) == set(PROVIDERS)


@pytest.mark.unit
def test_every_stt_capable_provider_has_a_transcribe_function():
    stt_capable = {key for key, spec in PROVIDERS.items() if spec.supports_stt}
    assert stt_capable <= set(streamlit_app._STT_FUNCS)


# --- generate_speech_google: the happy path ---


@pytest.mark.unit
def test_google_returns_wav_bytes_and_format():
    st = make_st(voice_provider="google")
    with (
        patch.object(streamlit_app, "st", st),
        patch.object(
            streamlit_app,
            "_get_google_client",
            return_value=_google_client(_google_response()),
        ),
    ):
        result = streamlit_app.generate_speech_google("Hello there.", "Kore")

    assert result is not None
    audio_bytes, audio_format = result
    assert audio_format == "wav"
    assert audio_bytes[:4] == b"RIFF"


@pytest.mark.unit
def test_google_prefixes_a_read_aloud_instruction():
    """Without this Gemini tries to answer the text and the request 400s."""
    st = make_st(voice_provider="google")
    client = _google_client(_google_response())
    with (
        patch.object(streamlit_app, "st", st),
        patch.object(streamlit_app, "_get_google_client", return_value=client),
    ):
        streamlit_app.generate_speech_google("The beam is optimized.", "Kore")

    contents = client.models.generate_content.call_args.kwargs["contents"]
    assert contents.startswith(streamlit_app.GOOGLE_TTS_INSTRUCTION)
    assert contents.endswith("The beam is optimized.")


@pytest.mark.unit
def test_google_passes_the_selected_voice():
    st = make_st(voice_provider="google")
    client = _google_client(_google_response())
    with (
        patch.object(streamlit_app, "st", st),
        patch.object(streamlit_app, "_get_google_client", return_value=client),
    ):
        streamlit_app.generate_speech_google("Hi there.", "Puck")

    config = client.models.generate_content.call_args.kwargs["config"]
    prebuilt = config.speech_config.voice_config.prebuilt_voice_config
    assert prebuilt.voice_name == "Puck"
    assert config.response_modalities == ["AUDIO"]


@pytest.mark.unit
def test_google_uses_the_selected_model():
    st = make_st(
        voice_provider="google", voice_model_google="gemini-2.5-pro-preview-tts"
    )
    client = _google_client(_google_response())
    with (
        patch.object(streamlit_app, "st", st),
        patch.object(streamlit_app, "_get_google_client", return_value=client),
    ):
        streamlit_app.generate_speech_google("Hi there.", "Kore")

    assert (
        client.models.generate_content.call_args.kwargs["model"]
        == "gemini-2.5-pro-preview-tts"
    )


@pytest.mark.unit
def test_google_ignores_a_model_belonging_to_another_provider():
    st = make_st(voice_provider="google", voice_model_google="tts-1")
    client = _google_client(_google_response())
    with (
        patch.object(streamlit_app, "st", st),
        patch.object(streamlit_app, "_get_google_client", return_value=client),
    ):
        streamlit_app.generate_speech_google("Hi there.", "Kore")

    assert client.models.generate_content.call_args.kwargs["model"].startswith("gemini")


@pytest.mark.unit
def test_google_uses_the_rate_from_the_mime_type():
    """Proves the rate is parsed, not hardcoded -- 16k played as 24k is chipmunk audio."""
    st = make_st(voice_provider="google")
    response = _google_response(mime="audio/l16; rate=16000; channels=1")
    with (
        patch.object(streamlit_app, "st", st),
        patch.object(
            streamlit_app, "_get_google_client", return_value=_google_client(response)
        ),
    ):
        result = streamlit_app.generate_speech_google("Hi there.", "Kore")

    assert result is not None
    import io

    with wave.open(io.BytesIO(result[0]), "rb") as wav:
        assert wav.getframerate() == 16000


@pytest.mark.unit
def test_google_skips_a_leading_non_audio_part():
    """The model can emit a thought/text part before the audio one."""
    st = make_st(voice_provider="google")
    audio_part = MagicMock(inline_data=MagicMock(data=PCM, mime_type=GEMINI_MIME))
    text_part = MagicMock(inline_data=None)
    response = MagicMock(
        candidates=[MagicMock(content=MagicMock(parts=[text_part, audio_part]))]
    )
    with (
        patch.object(streamlit_app, "st", st),
        patch.object(
            streamlit_app, "_get_google_client", return_value=_google_client(response)
        ),
    ):
        result = streamlit_app.generate_speech_google("Hi there.", "Kore")

    assert result is not None
    assert result[0][:4] == b"RIFF"


# --- generate_speech_google: failure handling ---


@pytest.mark.unit
def test_google_retries_an_empty_candidate_then_succeeds():
    st = make_st(voice_provider="google")
    client = _google_client(_empty_response(), _google_response())
    with (
        patch.object(streamlit_app, "st", st),
        patch.object(streamlit_app, "_get_google_client", return_value=client),
    ):
        result = streamlit_app.generate_speech_google("Hi there.", "Kore")

    assert result is not None
    assert client.models.generate_content.call_count == 2


@pytest.mark.unit
def test_google_gives_up_after_the_retry():
    st = make_st(voice_provider="google")
    client = _google_client(_empty_response(), _empty_response())
    with (
        patch.object(streamlit_app, "st", st),
        patch.object(streamlit_app, "_get_google_client", return_value=client),
    ):
        result = streamlit_app.generate_speech_google("Hi there.", "Kore")

    assert result is None
    assert (
        client.models.generate_content.call_count == streamlit_app.GOOGLE_TTS_ATTEMPTS
    )
    st.warning.assert_called_once()


@pytest.mark.unit
def test_google_returns_none_without_a_client():
    st = make_st(voice_provider="google")
    with (
        patch.object(streamlit_app, "st", st),
        patch.object(streamlit_app, "_get_google_client", return_value=None),
    ):
        assert streamlit_app.generate_speech_google("Hi there.", "Kore") is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ("error", "expects_error_box"),
    [
        ("429 RESOURCE_EXHAUSTED", False),
        ("403 PERMISSION_DENIED", True),
        ("API key not valid", True),
        ("404 NOT_FOUND", False),
        ("400 INVALID_ARGUMENT", False),
        ("something entirely unexpected", False),
    ],
)
def test_google_maps_api_errors_without_raising(error, expects_error_box):
    st = make_st(voice_provider="google")
    client = MagicMock()
    client.models.generate_content.side_effect = Exception(error)
    with (
        patch.object(streamlit_app, "st", st),
        patch.object(streamlit_app, "_get_google_client", return_value=client),
    ):
        result = streamlit_app.generate_speech_google("Hi there.", "Kore")

    assert result is None
    assert st.error.called is expects_error_box
    # Every branch tells the user something.
    assert st.error.called or st.warning.called


# --- the other providers now carry a format too ---


@pytest.mark.unit
def test_openai_returns_the_mp3_format():
    st = make_st(voice_provider="openai")
    st.session_state.openai_client = MagicMock()
    st.session_state.openai_client.audio.speech.create.return_value = MagicMock(
        content=b"ID3fake"
    )
    with patch.object(streamlit_app, "st", st):
        result = streamlit_app.generate_speech_openai("Hi there.", "alloy")

    assert result == (b"ID3fake", "mp3")


@pytest.mark.unit
def test_openai_uses_the_selected_model():
    st = make_st(voice_provider="openai", voice_model_openai="tts-1-hd")
    st.session_state.openai_client = MagicMock()
    st.session_state.openai_client.audio.speech.create.return_value = MagicMock(
        content=b"ID3fake"
    )
    with patch.object(streamlit_app, "st", st):
        streamlit_app.generate_speech_openai("Hi there.", "alloy")

    kwargs = st.session_state.openai_client.audio.speech.create.call_args.kwargs
    assert kwargs["model"] == "tts-1-hd"


@pytest.mark.unit
def test_elevenlabs_returns_the_mp3_format():
    st = make_st(voice_provider="elevenlabs")
    st.session_state.elevenlabs_client = MagicMock()
    st.session_state.elevenlabs_client.text_to_speech.convert.return_value = iter(
        [b"ID3", b"fake"]
    )
    with patch.object(streamlit_app, "st", st):
        result = streamlit_app.generate_speech_elevenlabs("Hi there.", "voice-id")

    assert result == (b"ID3fake", "mp3")


# --- generate_speech routing ---


@pytest.mark.unit
@pytest.mark.parametrize("provider", ["elevenlabs", "openai", "google"])
def test_generate_speech_routes_to_the_session_provider(provider):
    st = make_st(voice_provider=provider)
    impls = {
        key: MagicMock(return_value=(b"audio", "mp3"))
        for key in ("elevenlabs", "openai", "google")
    }
    with (
        patch.object(streamlit_app, "st", st),
        patch.dict(streamlit_app._TTS_FUNCS, impls, clear=True),
    ):
        streamlit_app.generate_speech("Hello.", "some-voice")

    impls[provider].assert_called_once()
    for key, impl in impls.items():
        if key != provider:
            impl.assert_not_called()


@pytest.mark.unit
def test_generate_speech_falls_back_for_an_unknown_provider():
    st = make_st(voice_provider="azure")
    impls = {
        key: MagicMock(return_value=(b"audio", "mp3"))
        for key in ("elevenlabs", "openai", "google")
    }
    with (
        patch.object(streamlit_app, "st", st),
        patch.dict(streamlit_app._TTS_FUNCS, impls, clear=True),
    ):
        streamlit_app.generate_speech("Hello.", "some-voice")

    impls["elevenlabs"].assert_called_once()


@pytest.mark.unit
def test_generate_speech_truncates_over_limit_text_for_openai():
    """OpenAI rejects input over 4096 chars outright -- this used to just fail."""
    st = make_st(voice_provider="openai")
    impl = MagicMock(return_value=(b"audio", "mp3"))
    with (
        patch.object(streamlit_app, "st", st),
        patch.dict(streamlit_app._TTS_FUNCS, {"openai": impl}, clear=True),
    ):
        streamlit_app.generate_speech("A sentence about beams. " * 500, "alloy")

    spoken = impl.call_args.args[0]
    assert len(spoken) <= 4096
    st.caption.assert_called_once()


@pytest.mark.unit
def test_generate_speech_does_not_truncate_normal_length_text():
    st = make_st(voice_provider="openai")
    impl = MagicMock(return_value=(b"audio", "mp3"))
    with (
        patch.object(streamlit_app, "st", st),
        patch.dict(streamlit_app._TTS_FUNCS, {"openai": impl}, clear=True),
    ):
        streamlit_app.generate_speech("The beam is optimized.", "alloy")

    assert impl.call_args.args[0] == "The beam is optimized."
    st.caption.assert_not_called()


# --- transcribe_audio routing and fallback ---


@pytest.mark.unit
def test_transcription_falls_back_to_whisper_when_provider_is_google():
    st = make_st(voice_provider="google")
    openai_impl = MagicMock(return_value="transcript")
    elevenlabs_impl = MagicMock()
    with (
        patch.object(streamlit_app, "st", st),
        patch.object(
            streamlit_app, "configured_providers", return_value={"google", "openai"}
        ),
        patch.dict(
            streamlit_app._STT_FUNCS,
            {"openai": openai_impl, "elevenlabs": elevenlabs_impl},
            clear=True,
        ),
    ):
        assert streamlit_app.transcribe_audio(b"audio") == "transcript"

    openai_impl.assert_called_once()
    elevenlabs_impl.assert_not_called()


@pytest.mark.unit
def test_transcription_warns_and_calls_nothing_when_no_stt_is_configured():
    """The regression: this used to hit ElevenLabs with a None client and go quiet."""
    st = make_st(voice_provider="google")
    impls = {"openai": MagicMock(), "elevenlabs": MagicMock()}
    with (
        patch.object(streamlit_app, "st", st),
        patch.object(streamlit_app, "configured_providers", return_value={"google"}),
        patch.dict(streamlit_app._STT_FUNCS, impls, clear=True),
    ):
        assert streamlit_app.transcribe_audio(b"audio") is None

    st.warning.assert_called_once()
    for impl in impls.values():
        impl.assert_not_called()


@pytest.mark.unit
def test_transcription_uses_the_provider_itself_when_it_supports_stt():
    st = make_st(voice_provider="openai")
    openai_impl = MagicMock(return_value="transcript")
    with (
        patch.object(streamlit_app, "st", st),
        patch.object(
            streamlit_app, "configured_providers", return_value={"openai", "elevenlabs"}
        ),
        patch.dict(streamlit_app._STT_FUNCS, {"openai": openai_impl}, clear=True),
    ):
        assert streamlit_app.transcribe_audio(b"audio") == "transcript"

    openai_impl.assert_called_once()
