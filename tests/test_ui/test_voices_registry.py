"""
Tests for the voice provider registry in src/ui/voices.py.

The registry is what makes "one file to update" true for adding a voice
provider, so most of these are invariants over PROVIDERS rather than tests of a
single function: they fail when a new entry forgets a piece of wiring.

Nothing here imports Streamlit -- the helpers under test are deliberately pure
so they can be exercised without the sys.modules stubbing that importing
streamlit_app requires.
"""

import importlib
import os
from unittest.mock import patch

import pytest

from src.ui import voices
from src.ui.message_processing import AUDIO_MIME_TYPES
from src.ui.voices import (
    DEFAULT_VOICE_PROVIDER,
    PROVIDERS,
    configured_providers,
    get_provider,
    resolve_provider,
    resolve_stt_provider,
    resolve_tts_model,
    resolve_voice,
    voice_setting_defaults,
    voices_for,
)

ALL_SPECS = list(PROVIDERS.values())
SPEC_IDS = [spec.key for spec in ALL_SPECS]


# --- registry invariants ---


@pytest.mark.unit
def test_registry_contains_the_three_providers():
    assert set(PROVIDERS) == {"elevenlabs", "openai", "google"}


@pytest.mark.unit
@pytest.mark.parametrize("spec", ALL_SPECS, ids=SPEC_IDS)
def test_default_voice_is_in_the_voice_map(spec):
    assert spec.default_voice in spec.voices


@pytest.mark.unit
@pytest.mark.parametrize("spec", ALL_SPECS, ids=SPEC_IDS)
def test_default_tts_model_is_selectable(spec):
    assert spec.default_tts_model in spec.tts_models


@pytest.mark.unit
@pytest.mark.parametrize("spec", ALL_SPECS, ids=SPEC_IDS)
def test_audio_format_is_renderable(spec):
    """A provider whose format has no MIME mapping would produce silent audio."""
    assert spec.audio_format in AUDIO_MIME_TYPES


@pytest.mark.unit
@pytest.mark.parametrize("spec", ALL_SPECS, ids=SPEC_IDS)
def test_max_input_chars_is_positive(spec):
    assert spec.max_input_chars > 0


@pytest.mark.unit
def test_wav_providers_are_capped_tightest():
    """WAV is ~3x the stored bytes of MP3, and audio is base64 in the DB row.

    So the provider that emits WAV must not also carry the loosest character
    budget, which is how this shipped originally.
    """
    wav_caps = [s.max_input_chars for s in ALL_SPECS if s.audio_format == "wav"]
    mp3_caps = [s.max_input_chars for s in ALL_SPECS if s.audio_format == "mp3"]

    assert wav_caps, "expected at least one WAV provider"
    assert max(wav_caps) <= min(mp3_caps)


@pytest.mark.unit
@pytest.mark.parametrize("spec", ALL_SPECS, ids=SPEC_IDS)
def test_model_voice_overrides_are_subsets_of_the_voice_map(spec):
    for model, allowed in spec.model_voice_overrides.items():
        assert model in spec.tts_models
        assert set(allowed) <= set(spec.voices)


@pytest.mark.unit
@pytest.mark.parametrize("spec", ALL_SPECS, ids=SPEC_IDS)
def test_stt_fallbacks_can_actually_transcribe(spec):
    for key in spec.stt_fallbacks:
        assert PROVIDERS[key].supports_stt


@pytest.mark.unit
def test_client_state_keys_are_unique():
    keys = [spec.client_state_key for spec in ALL_SPECS]
    assert len(keys) == len(set(keys))


@pytest.mark.unit
def test_model_setting_keys_are_namespaced_per_provider():
    assert PROVIDERS["openai"].model_setting_key == "voice_model_openai"
    assert PROVIDERS["google"].model_setting_key == "voice_model_google"


# --- provider resolution ---


@pytest.mark.unit
@pytest.mark.parametrize("value", ["google", "Google", "  GOOGLE  "])
def test_resolve_provider_normalises_case_and_whitespace(value):
    assert resolve_provider(value) == "google"


@pytest.mark.unit
def test_resolve_provider_falls_back_on_an_unknown_value(caplog):
    """An unsupported value is ignored loudly rather than silently."""
    with caplog.at_level("WARNING"):
        assert resolve_provider("azure") == DEFAULT_VOICE_PROVIDER
    assert "azure" in caplog.text


@pytest.mark.unit
@pytest.mark.parametrize("value", [None, "", "   "])
def test_resolve_provider_falls_back_silently_on_empty(value, caplog):
    """An unset value is the normal case and should not warn."""
    with caplog.at_level("WARNING"):
        assert resolve_provider(value) == DEFAULT_VOICE_PROVIDER
    assert caplog.text == ""


@pytest.mark.unit
def test_get_provider_returns_the_default_spec_for_garbage():
    assert get_provider("nonsense").key == DEFAULT_VOICE_PROVIDER


# --- voice resolution ---


@pytest.mark.unit
def test_resolve_voice_maps_an_elevenlabs_name_to_its_id():
    assert resolve_voice("elevenlabs", "George") == ("George", "JBFqnCBsd6RMkjVDRZzb")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("provider", "voice"), [("openai", "alloy"), ("google", "Kore")]
)
def test_resolve_voice_is_identity_for_openai_and_google(provider, voice):
    assert resolve_voice(provider, voice) == (voice, voice)


@pytest.mark.unit
def test_resolve_voice_coerces_a_voice_from_another_provider():
    """A conversation saved under ElevenLabs must not send 'George' to OpenAI."""
    name, api_value = resolve_voice("openai", "George")
    assert name in PROVIDERS["openai"].voices
    assert api_value == name


@pytest.mark.unit
def test_resolve_voice_coerces_a_voice_the_selected_model_rejects():
    """ballad is gpt-4o-mini-tts only; asking for it under tts-1 must not pass through."""
    name, _ = resolve_voice("openai", "ballad", "tts-1")
    assert name != "ballad"
    assert name in voices_for("openai", "tts-1")


# --- model resolution and per-model voice narrowing ---


@pytest.mark.unit
def test_resolve_tts_model_rejects_a_model_from_another_provider():
    assert resolve_tts_model("google", "tts-1") == PROVIDERS["google"].default_tts_model


@pytest.mark.unit
def test_resolve_tts_model_accepts_a_valid_model():
    assert resolve_tts_model("openai", "tts-1-hd") == "tts-1-hd"


@pytest.mark.unit
@pytest.mark.parametrize("model", ["tts-1", "tts-1-hd"])
def test_legacy_openai_models_exclude_the_newer_voices(model):
    """Verified against the API: these four return 400 on tts-1/tts-1-hd."""
    options = voices_for("openai", model)
    assert {"ballad", "verse", "marin", "cedar"}.isdisjoint(options)
    assert "alloy" in options


@pytest.mark.unit
def test_gpt_4o_mini_tts_accepts_every_voice():
    assert set(voices_for("openai", "gpt-4o-mini-tts")) == set(
        PROVIDERS["openai"].voices
    )


@pytest.mark.unit
def test_voices_for_google_does_not_narrow_by_model():
    assert set(voices_for("google", "gemini-2.5-pro-preview-tts")) == set(
        PROVIDERS["google"].voices
    )


# --- speech-to-text routing ---


@pytest.mark.unit
def test_stt_provider_is_itself_when_supported_and_configured():
    assert resolve_stt_provider("openai", {"openai", "google"}) == "openai"


@pytest.mark.unit
def test_google_falls_back_to_openai_for_transcription():
    """Google is deliberately output-only here."""
    assert resolve_stt_provider("google", {"google", "openai"}) == "openai"


@pytest.mark.unit
def test_google_falls_back_to_elevenlabs_when_openai_is_absent():
    assert resolve_stt_provider("google", {"google", "elevenlabs"}) == "elevenlabs"


@pytest.mark.unit
def test_stt_provider_is_none_when_only_google_is_configured():
    """The regression: this used to silently hit ElevenLabs with a None client."""
    assert resolve_stt_provider("google", {"google"}) is None


@pytest.mark.unit
def test_stt_provider_is_none_when_the_selected_one_is_unconfigured():
    assert resolve_stt_provider("openai", set()) is None


# --- key detection ---


@pytest.mark.unit
def test_configured_providers_reads_the_api_key_env_vars():
    with patch.dict(
        os.environ,
        {
            "OPENAI_API_KEY": "sk-real",
            "GOOGLE_API_KEY": "AIzaReal",
            "ELEVENLABS_API_KEY": "",
        },
        clear=False,
    ):
        assert configured_providers() == {"openai", "google"}


@pytest.mark.unit
def test_configured_providers_ignores_placeholder_keys():
    """Reuses is_api_key_configured, so .env.example values do not count."""
    with patch.dict(
        os.environ,
        {
            "OPENAI_API_KEY": "your-openai-api-key",
            "GOOGLE_API_KEY": "replace-me",
            "ELEVENLABS_API_KEY": "",
        },
        clear=False,
    ):
        assert configured_providers() == frozenset()


# --- environment overrides survive the registry ---


def _reload_voices(env: dict[str, str]):
    """Reload src.ui.voices under ``env`` and return the fresh module."""
    with patch.dict(os.environ, env, clear=False):
        return importlib.reload(voices)


@pytest.fixture(autouse=True)
def _restore_voices_module():
    """Reload the module from the real environment after any test mutates it."""
    yield
    importlib.reload(voices)


@pytest.mark.unit
def test_elevenlabs_voices_env_override_reaches_the_registry():
    reloaded = _reload_voices({"ELEVENLABS_VOICES": "Solo:xyz789"})
    assert dict(reloaded.PROVIDERS["elevenlabs"].voices) == {"Solo": "xyz789"}


@pytest.mark.unit
def test_google_tts_voice_env_override_becomes_the_default():
    reloaded = _reload_voices({"GOOGLE_TTS_VOICE": "Puck"})
    assert reloaded.PROVIDERS["google"].default_voice == "Puck"


@pytest.mark.unit
def test_openai_tts_model_env_override_becomes_the_default():
    reloaded = _reload_voices({"OPENAI_TTS_MODEL": "tts-1-hd"})
    assert reloaded.PROVIDERS["openai"].default_tts_model == "tts-1-hd"


@pytest.mark.unit
def test_unknown_voice_provider_env_falls_back_to_the_default():
    reloaded = _reload_voices({"VOICE_PROVIDER": "azure"})
    assert reloaded.VOICE_PROVIDER == DEFAULT_VOICE_PROVIDER


@pytest.mark.unit
def test_backward_compat_aliases_still_point_at_elevenlabs():
    assert voices.VOICE_IDS == voices.ELEVENLABS_VOICE_IDS
    assert voices.DEFAULT_VOICE == voices.ELEVENLABS_DEFAULT_VOICE
    assert voices.STT_MODEL == voices.ELEVENLABS_STT_MODEL
    assert voices.TTS_MODEL == voices.ELEVENLABS_TTS_MODEL


# --- shared settings defaults ---


@pytest.mark.unit
def test_voice_setting_defaults_includes_the_provider_key():
    """settings._load_settings_from_db used to omit this entirely."""
    assert "voice_provider" in voice_setting_defaults()


@pytest.mark.unit
def test_voice_setting_defaults_tracks_the_configured_provider():
    """The default voice used to be hardcoded to an ElevenLabs name."""
    reloaded = _reload_voices({"VOICE_PROVIDER": "openai"})
    defaults = reloaded.voice_setting_defaults()
    assert defaults["voice_provider"] == "openai"
    assert defaults["voice_selected"] in reloaded.PROVIDERS["openai"].voices


@pytest.mark.unit
def test_voice_setting_defaults_seeds_a_model_key_per_provider():
    defaults = voice_setting_defaults()
    for spec in ALL_SPECS:
        assert defaults[spec.model_setting_key] == spec.default_tts_model


@pytest.mark.unit
def test_elevenlabs_stt_default_is_a_speech_to_text_model(monkeypatch):
    """Unset, STT must not fall back to the TTS id, which STT does not accept."""
    monkeypatch.delenv("ELEVENLABS_STT_MODEL", raising=False)
    reloaded = importlib.reload(voices)

    assert reloaded.ELEVENLABS_STT_MODEL == "scribe_v2"
    assert reloaded.ELEVENLABS_STT_MODEL != reloaded.ELEVENLABS_TTS_MODEL
