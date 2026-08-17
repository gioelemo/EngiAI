"""
Tests for the voice section of the settings page.

The provider picker used to be hardcoded to two options with a binary ternary
mapping the stored value to a label, so a third provider rendered as "OpenAI".
These cover the registry-driven replacement, plus the widget-key pruning that
keeps Streamlit from raising when narrowing the model narrows the voice list.
"""

from unittest.mock import MagicMock, patch

import pytest

from src.ui import settings
from src.ui.voices import PROVIDERS
from tests.test_ui.conftest import make_st


def _st_for_card(**session) -> MagicMock:
    """A mock ``st`` whose widgets return the first option offered."""
    st = make_st(**session)
    st.radio.side_effect = lambda *_a, **kw: kw["options"][kw.get("index", 0)]
    st.selectbox.side_effect = lambda *_a, **kw: kw["options"][kw.get("index", 0)]
    st.checkbox.side_effect = lambda *_a, **kw: kw.get("value", False)
    st.columns.return_value = (MagicMock(), MagicMock())
    return st


def _render(st: MagicMock, saver: MagicMock) -> None:
    with (
        patch.object(settings, "st", st),
        patch.object(settings, "_save_setting_to_db", saver),
    ):
        settings._render_voice_provider_controls()


# --- provider radio ---


@pytest.mark.unit
def test_card_offers_every_registered_provider():
    st, saver = _st_for_card(voice_provider="elevenlabs"), MagicMock()
    _render(st, saver)

    assert st.radio.call_args.kwargs["options"] == [
        "ElevenLabs",
        "OpenAI",
        "Google Gemini",
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("provider", "expected_index"),
    [("elevenlabs", 0), ("openai", 1), ("google", 2)],
)
def test_card_preselects_the_stored_provider(provider, expected_index):
    """Google used to render as "OpenAI" because the label map was a ternary."""
    st, saver = _st_for_card(voice_provider=provider), MagicMock()
    _render(st, saver)

    assert st.radio.call_args.kwargs["index"] == expected_index


@pytest.mark.unit
def test_card_falls_back_to_the_default_for_a_stored_garbage_provider():
    st, saver = _st_for_card(voice_provider="azure"), MagicMock()
    _render(st, saver)

    assert st.radio.call_args.kwargs["index"] == 0


# --- TTS model selectbox ---


@pytest.mark.unit
def test_card_shows_a_model_selectbox_for_openai():
    st, saver = _st_for_card(voice_provider="openai"), MagicMock()
    _render(st, saver)

    labels = [call.args[0] for call in st.selectbox.call_args_list]
    assert "TTS Model" in labels


@pytest.mark.unit
def test_card_shows_a_model_selectbox_for_google():
    st, saver = _st_for_card(voice_provider="google"), MagicMock()
    _render(st, saver)

    model_call = next(
        call for call in st.selectbox.call_args_list if call.args[0] == "TTS Model"
    )
    assert all(m.startswith("gemini") for m in model_call.kwargs["options"])


@pytest.mark.unit
def test_card_omits_the_model_selectbox_for_elevenlabs():
    """ElevenLabs takes its model from the environment, so there is no choice."""
    st, saver = _st_for_card(voice_provider="elevenlabs"), MagicMock()
    _render(st, saver)

    labels = [call.args[0] for call in st.selectbox.call_args_list]
    assert "TTS Model" not in labels


# --- voice selectbox and per-model narrowing ---


@pytest.mark.unit
def test_card_narrows_the_voice_list_for_a_legacy_openai_model():
    st, saver = (
        _st_for_card(voice_provider="openai", voice_model_openai="tts-1"),
        MagicMock(),
    )
    _render(st, saver)

    voice_call = next(
        call
        for call in st.selectbox.call_args_list
        if call.args[0] == "Assistant Voice"
    )
    assert {"ballad", "verse", "marin", "cedar"}.isdisjoint(
        voice_call.kwargs["options"]
    )


@pytest.mark.unit
def test_card_prunes_a_voice_widget_value_the_model_no_longer_allows():
    """Streamlit raises if a widget's stored value is not among its options."""
    st, saver = (
        _st_for_card(
            voice_provider="openai",
            voice_model_openai="tts-1",
            voice_selected_openai_card_widget="ballad",
        ),
        MagicMock(),
    )
    _render(st, saver)

    assert "voice_selected_openai_card_widget" not in st.session_state


@pytest.mark.unit
def test_card_keeps_a_voice_widget_value_the_model_still_allows():
    st, saver = (
        _st_for_card(
            voice_provider="openai",
            voice_model_openai="tts-1",
            voice_selected_openai_card_widget="alloy",
        ),
        MagicMock(),
    )
    _render(st, saver)

    assert "voice_selected_openai_card_widget" in st.session_state


@pytest.mark.unit
def test_card_uses_a_separate_voice_widget_key_per_provider():
    st, saver = _st_for_card(voice_provider="google"), MagicMock()
    _render(st, saver)

    voice_call = next(
        call
        for call in st.selectbox.call_args_list
        if call.args[0] == "Assistant Voice"
    )
    assert voice_call.kwargs["key"] == "voice_selected_google_card_widget"


@pytest.mark.unit
def test_card_resets_the_voice_when_the_provider_changes():
    """A voice name from the old provider means nothing to the new one."""
    st, saver = _st_for_card(voice_provider="google"), MagicMock()
    # The radio reports ElevenLabs (index 0) while the stored value is google.
    st.radio.side_effect = lambda *_a, **_kw: "ElevenLabs"
    _render(st, saver)

    saved = dict(call.args for call in saver.call_args_list)
    assert saved["voice_provider"] == "elevenlabs"
    assert saved["voice_selected"] in PROVIDERS["elevenlabs"].voices


# --- speech-to-text note ---


@pytest.mark.unit
def test_card_names_the_fallback_transcriber_for_google():
    st, saver = _st_for_card(voice_provider="google"), MagicMock()
    with (
        patch.object(settings, "_save_setting_to_db", saver),
        patch.object(settings, "st", st),
        patch("src.ui.voices.configured_providers", return_value={"google", "openai"}),
    ):
        settings._render_voice_provider_controls()

    assert "OpenAI" in st.info.call_args.args[0]


@pytest.mark.unit
def test_card_warns_when_google_has_no_transcription_fallback():
    st, saver = _st_for_card(voice_provider="google"), MagicMock()
    with (
        patch.object(settings, "_save_setting_to_db", saver),
        patch.object(settings, "st", st),
        patch("src.ui.voices.configured_providers", return_value={"google"}),
    ):
        settings._render_voice_provider_controls()

    assert "ELEVENLABS_API_KEY" in st.warning.call_args.args[0]


@pytest.mark.unit
@pytest.mark.parametrize("provider", ["openai", "elevenlabs"])
def test_card_shows_no_stt_note_for_providers_that_transcribe(provider):
    st, saver = _st_for_card(voice_provider=provider), MagicMock()
    _render(st, saver)

    st.info.assert_not_called()
    st.warning.assert_not_called()
