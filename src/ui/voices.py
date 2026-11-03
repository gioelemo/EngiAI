"""Voice configuration for text-to-speech and speech-to-text.

This is the SINGLE FILE to update when adding a voice provider:

1. Add the provider's constants below (voices, models, env overrides)
2. Add a ``VoiceProvider`` entry to ``PROVIDERS``
3. Add the synthesis function to ``_TTS_FUNCS`` in ``streamlit_app.py``

Everything else is derived from the registry: the settings-card provider radio,
the voice and TTS-model selectboxes, the speech-to-text fallback chain, the
persisted audio format and the client gating.

Constants are read from the environment at import time and the registry is built
from them, so the existing ``ELEVENLABS_VOICES`` / ``OPENAI_TTS_MODEL`` style
overrides keep working unchanged.

The pure helpers here (``resolve_*``, ``pcm_to_wav``, ``truncate_for_tts``) live
in this module rather than in ``streamlit_app.py`` deliberately: they carry the
logic worth testing, and ``streamlit_app`` cannot be imported in a unit test
without the ``sys.modules`` stubbing dance that ``tests/test_ui/test_pure_logic``
documents.
"""

from __future__ import annotations

import contextlib
import io
import logging
import os
import wave
from collections.abc import Container, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_VOICE_PROVIDER = "elevenlabs"

# ===== ElevenLabs Configuration =====

# Default voice mappings (fallback if not configured in .env)
_DEFAULT_ELEVENLABS_VOICE_IDS = {
    "Rachel": "21m00Tcm4TlvDq8ikWAM",
    "Domi": "AZnzlk1XvdvUeBnXmlld",
    "Bella": "EXAVITQu4vr4xnSDxMaL",
    "Antoni": "ErXwobaYiN019PkySvjV",
    "Josh": "TxGEqnHWrfWFTfGW9XjX",
    "George": "JBFqnCBsd6RMkjVDRZzb",
}


def _parse_voices_from_env() -> dict[str, str]:
    """Parse voice mappings from ELEVENLABS_VOICES environment variable.

    Format: VoiceName:voice_id,AnotherVoice:voice_id
    Returns: Dictionary mapping voice names to IDs
    """
    voices_str = os.getenv("ELEVENLABS_VOICES", "")
    if not voices_str:
        return _DEFAULT_ELEVENLABS_VOICE_IDS.copy()

    voices = {}
    for pair_str in voices_str.split(","):
        cleaned = pair_str.strip()
        if ":" in cleaned:
            name, voice_id = cleaned.split(":", 1)
            voices[name.strip()] = voice_id.strip()

    return voices or _DEFAULT_ELEVENLABS_VOICE_IDS.copy()


# ElevenLabs voice ID mappings (loaded from env or defaults)
ELEVENLABS_VOICE_IDS = _parse_voices_from_env()

# ElevenLabs default voice (from env or fallback)
ELEVENLABS_DEFAULT_VOICE = os.getenv("ELEVENLABS_DEFAULT_VOICE", "George")

# ElevenLabs model configurations
# The STT default must be a speech-to-text model: it used to be the TTS id
# below, which speech_to_text.convert does not accept.
ELEVENLABS_STT_MODEL = os.getenv("ELEVENLABS_STT_MODEL", "scribe_v2")
ELEVENLABS_TTS_MODEL = os.getenv("ELEVENLABS_TTS_MODEL", "eleven_multilingual_v2")

# ===== OpenAI Configuration =====

# OpenAI TTS models. gpt-4o-mini-tts leads because it is the only one that
# accepts every voice below; tts-1/tts-1-hd reject the four newer ones.
OPENAI_TTS_MODELS = ["gpt-4o-mini-tts", "tts-1", "tts-1-hd"]

# Voices the legacy tts-1 / tts-1-hd models accept. Verified against the API:
# ballad, verse, marin and cedar return 400 on those models and only work on
# gpt-4o-mini-tts, so the model selection has to narrow the voice list.
_OPENAI_LEGACY_VOICES = (
    "alloy",
    "ash",
    "coral",
    "echo",
    "fable",
    "nova",
    "onyx",
    "sage",
    "shimmer",
)

# Every OpenAI voice, in the order shown in the UI.
OPENAI_TTS_VOICES = [*_OPENAI_LEGACY_VOICES, "ballad", "verse", "marin", "cedar"]

# OpenAI STT models (Speech-to-Text via Whisper)
OPENAI_STT_MODELS = ["whisper-1"]

# OpenAI default configurations from env
OPENAI_TTS_MODEL = os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts")
OPENAI_TTS_VOICE = os.getenv("OPENAI_TTS_VOICE", "alloy")
OPENAI_STT_MODEL = os.getenv("OPENAI_STT_MODEL", "whisper-1")

# ===== Google Gemini Configuration (text-to-speech only) =====

# Gemini TTS models, newest first.
#
# gemini-3.1-flash-tts-preview is the default for a measured reason, not for
# novelty: on short inputs gemini-2.5-flash-preview-tts returns an empty
# candidate most of the time (1 success in 5 attempts) while 3.1-flash
# succeeded 5/5. Both are reliable on long inputs. Short assistant replies are
# routine here, so do not "modernise" this back to the 2.5 model.
#
# The *-native-audio-* models the API also lists are Live-API (bidirectional
# streaming) models and do not work through generate_content.
GOOGLE_TTS_MODELS = [
    "gemini-3.1-flash-tts-preview",
    "gemini-2.5-flash-preview-tts",
    "gemini-2.5-pro-preview-tts",
]

# Gemini prebuilt voices. The API has no endpoint that enumerates these -- an
# unknown name fails with a bare 404 -- so this list was validated by
# synthesising a phrase with each name and keeping the ones that worked.
GOOGLE_TTS_VOICES = [
    "Zephyr",
    "Puck",
    "Charon",
    "Kore",
    "Fenrir",
    "Leda",
    "Orus",
    "Aoede",
    "Callirrhoe",
    "Autonoe",
    "Enceladus",
    "Iapetus",
    "Umbriel",
    "Algieba",
    "Despina",
    "Erinome",
    "Algenib",
    "Rasalgethi",
    "Laomedeia",
    "Achernar",
    "Alnilam",
    "Schedar",
    "Gacrux",
    "Pulcherrima",
    "Achird",
    "Zubenelgenubi",
    "Vindemiatrix",
    "Sadachbia",
    "Sadaltager",
    "Sulafat",
]

GOOGLE_TTS_MODEL = os.getenv("GOOGLE_TTS_MODEL", GOOGLE_TTS_MODELS[0])
GOOGLE_TTS_VOICE = os.getenv("GOOGLE_TTS_VOICE", "Kore")

# Gemini refuses to synthesise text that reads like a prompt rather than a
# transcript: sending the assistant's reply on its own returns
# "400 INVALID_ARGUMENT: Model tried to generate text, but it should only be
# used for TTS". This instruction is what makes it read instead of answer.
GOOGLE_TTS_INSTRUCTION = (
    "Read the following text aloud verbatim, in a clear and natural voice:\n\n"
)

# Gemini intermittently answers with a candidate carrying no content and
# raises nothing, markedly more often on short inputs. The failure is
# transient, so the synthesis call is attempted this many times before giving
# up. Two is enough in practice; more would just add latency to a real outage.
GOOGLE_TTS_ATTEMPTS = 2

# Gemini returns headerless PCM. These are the fallbacks used when the response
# mime_type is missing or unparsable; the real values are read out of it by
# parse_pcm_mime so a model that changes rate is picked up without a code edit.
GOOGLE_TTS_SAMPLE_RATE = 24_000
GOOGLE_TTS_SAMPLE_WIDTH = 2  # bytes (16-bit)
GOOGLE_TTS_CHANNELS = 1


@dataclass(frozen=True, slots=True)
class VoiceProvider:
    """Everything the UI needs to know about one voice provider."""

    key: str
    """Internal id, also the persisted ``voice_provider`` setting value."""

    display_name: str
    """Label shown in the settings radio."""

    voices: Mapping[str, str]
    """Display name -> API voice value.

    Identity for OpenAI and Google, name -> UUID for ElevenLabs. Keeping the
    shape uniform is what lets the call site look a voice up without branching
    on the provider.
    """

    default_voice: str
    """A key of ``voices``."""

    tts_models: tuple[str, ...]
    """User-selectable TTS models. A 1-tuple renders no selectbox."""

    default_tts_model: str
    """A member of ``tts_models``."""

    model_voice_overrides: Mapping[str, tuple[str, ...]]
    """Model id -> the subset of ``voices`` that model accepts.

    A model absent from this mapping accepts every voice.
    """

    audio_format: str
    """The ``format`` value stored on the message dict.

    Must be a key of ``src.ui.message_processing.AUDIO_MIME_TYPES``.
    """

    max_input_chars: int
    """Per-request input cap. Over-limit text is truncated, not chunked."""

    supports_stt: bool
    stt_fallbacks: tuple[str, ...]
    """Ordered provider keys to try for speech-to-text when this one has none."""

    api_key_env: str
    client_state_key: str
    """``st.session_state`` key holding this provider's SDK client."""

    @property
    def model_setting_key(self) -> str:
        """Settings-table key holding this provider's chosen TTS model."""
        return f"voice_model_{self.key}"


PROVIDERS: Mapping[str, VoiceProvider] = MappingProxyType(
    {
        "elevenlabs": VoiceProvider(
            key="elevenlabs",
            display_name="ElevenLabs",
            voices=ELEVENLABS_VOICE_IDS,
            default_voice=ELEVENLABS_DEFAULT_VOICE,
            # ElevenLabs' model is env-driven rather than a UI choice, so the
            # settings card renders no selectbox for it.
            tts_models=(ELEVENLABS_TTS_MODEL,),
            default_tts_model=ELEVENLABS_TTS_MODEL,
            model_voice_overrides={},
            audio_format="mp3",
            # eleven_multilingual_v2 accepts 10k characters per request; the
            # turbo and flash models accept 40k. Pinned to the tightest of them
            # because the model is env-driven and may be any of the three.
            max_input_chars=10_000,
            supports_stt=True,
            stt_fallbacks=(),
            api_key_env="ELEVENLABS_API_KEY",
            client_state_key="elevenlabs_client",
        ),
        "openai": VoiceProvider(
            key="openai",
            display_name="OpenAI",
            voices={voice: voice for voice in OPENAI_TTS_VOICES},
            default_voice=OPENAI_TTS_VOICE,
            tts_models=tuple(OPENAI_TTS_MODELS),
            default_tts_model=OPENAI_TTS_MODEL,
            model_voice_overrides={
                "tts-1": _OPENAI_LEGACY_VOICES,
                "tts-1-hd": _OPENAI_LEGACY_VOICES,
            },
            audio_format="mp3",
            # /v1/audio/speech rejects input longer than this outright.
            max_input_chars=4_096,
            supports_stt=True,
            stt_fallbacks=(),
            api_key_env="OPENAI_API_KEY",
            client_state_key="openai_client",
        ),
        "google": VoiceProvider(
            key="google",
            display_name="Google Gemini",
            voices={voice: voice for voice in GOOGLE_TTS_VOICES},
            default_voice=GOOGLE_TTS_VOICE,
            tts_models=tuple(GOOGLE_TTS_MODELS),
            default_tts_model=GOOGLE_TTS_MODEL,
            model_voice_overrides={},
            # Gemini returns raw PCM, which is wrapped in a WAV container
            # locally; every other provider already returns MP3.
            audio_format="wav",
            # The tightest cap of the three, despite Gemini's own request limit
            # being the loosest -- this one is bounding stored bytes, not the
            # API. WAV here is 24kHz x 16-bit mono = 48 KB/s, and the audio is
            # base64-encoded into both st.session_state.messages and the
            # messages.audio JSON column, so it is ~64 KB of stored text per
            # second of speech against roughly 21 KB for 128kbps MP3. Measured
            # speech runs about 10 characters per second, so 2000 characters is
            # ~3.5 minutes and ~13 MB base64; the 8000 this started at would
            # have been ~13 minutes and ~50 MB in a single database row.
            max_input_chars=2_000,
            # Deliberately output-only: Gemini transcription is not wired up
            # here, so recordings route to the fallbacks below instead.
            supports_stt=False,
            stt_fallbacks=("openai", "elevenlabs"),
            api_key_env="GOOGLE_API_KEY",
            client_state_key="google_client",
        ),
    }
)


def resolve_provider(value: str | None) -> str:
    """Normalise a provider value, falling back when it is not supported.

    An unusable value in the environment or in the settings table is ignored
    loudly rather than silently binding voice to a provider that does not
    exist -- which is what used to happen, since the old dispatch treated
    "anything that is not openai" as ElevenLabs.
    """
    normalized = (value or "").strip().lower()
    if normalized in PROVIDERS:
        return normalized
    if normalized:
        logger.warning(
            "Ignoring voice provider %r (supported: %s); using %r instead.",
            value,
            ", ".join(PROVIDERS),
            DEFAULT_VOICE_PROVIDER,
        )
    return DEFAULT_VOICE_PROVIDER


VOICE_PROVIDER = resolve_provider(os.getenv("VOICE_PROVIDER", DEFAULT_VOICE_PROVIDER))


def get_provider(key: str | None) -> VoiceProvider:
    """Return the spec for ``key``, falling back to the default provider."""
    return PROVIDERS[resolve_provider(key)]


def voices_for(provider: str, model: str | None = None) -> list[str]:
    """Voice display names valid for ``provider`` with ``model`` selected."""
    spec = get_provider(provider)
    allowed = spec.model_voice_overrides.get(model or spec.default_tts_model)
    return list(allowed) if allowed else list(spec.voices)


def resolve_tts_model(provider: str, value: str | None) -> str:
    """Return a TTS model valid for ``provider``, ignoring a foreign one."""
    spec = get_provider(provider)
    return value if value in spec.tts_models else spec.default_tts_model


def resolve_voice(
    provider: str, name: str | None, model: str | None = None
) -> tuple[str, str]:
    """Return ``(display name, API voice value)``, coercing an invalid name.

    A conversation saved under ElevenLabs restores ``voice_selected="George"``;
    if the provider is now OpenAI that name means nothing, so it collapses to
    the provider default rather than failing the request.
    """
    spec = get_provider(provider)
    valid = voices_for(spec.key, model)
    chosen = (
        name
        if name in valid
        else (spec.default_voice if spec.default_voice in valid else valid[0])
    )
    return chosen, spec.voices[chosen]


def configured_providers() -> frozenset[str]:
    """Provider keys whose API key is present and is not a placeholder.

    A function rather than a constant because ``config._set_env_vars()``
    re-exports the keys into ``os.environ`` after this module is imported.
    """
    # Imported here rather than at module scope to keep this module -- which is
    # pure configuration, imported by every voice-aware page -- from pulling in
    # requests through src.utils.api_usage at import time.
    from src.utils.api_usage import is_api_key_configured  # noqa: PLC0415

    return frozenset(
        key
        for key, spec in PROVIDERS.items()
        if is_api_key_configured(os.getenv(spec.api_key_env))
    )


def resolve_stt_provider(provider: str, available: Container[str]) -> str | None:
    """Which provider should transcribe, given the selection and what is configured.

    Returns ``None`` when nothing usable is configured, so the caller can say
    so instead of silently producing no transcript.
    """
    spec = get_provider(provider)
    if spec.supports_stt and spec.key in available:
        return spec.key
    return next(
        (
            key
            for key in spec.stt_fallbacks
            if PROVIDERS[key].supports_stt and key in available
        ),
        None,
    )


def voice_setting_defaults() -> dict[str, Any]:
    """The single source of truth for the voice keys in the settings table.

    Both ``streamlit_app._initialize_stl_settings`` and
    ``settings._load_settings_from_db`` load from this, so the two defaults
    dicts can no longer drift -- the second used to omit ``voice_provider``
    entirely and hardcode ``voice_selected="George"``.
    """
    return {
        "voice_enabled": False,
        "voice_provider": VOICE_PROVIDER,
        "voice_auto_play": True,
        "voice_selected": PROVIDERS[VOICE_PROVIDER].default_voice,
        "voice_input_enabled": True,
        "voice_output_enabled": True,
        **{
            spec.model_setting_key: spec.default_tts_model
            for spec in PROVIDERS.values()
        },
    }


def parse_pcm_mime(mime_type: str) -> tuple[int, int]:
    """Parse a raw-PCM mime type into ``(sample_rate, sample_width_bytes)``.

    Parsed rather than hardcoded because the rate is a property of the
    response: a model that switched to 16 kHz would otherwise be played back at
    the wrong pitch with no error raised anywhere.

    Tolerant on purpose -- Gemini spells this two different ways depending on
    the model (``audio/L16;codec=pcm;rate=24000`` on 2.5-pro versus
    ``audio/l16; rate=24000; channels=1`` on 3.1-flash). Anything unrecognised
    falls back to the documented 24 kHz / 16-bit.
    """
    rate = GOOGLE_TTS_SAMPLE_RATE
    width = GOOGLE_TTS_SAMPLE_WIDTH

    segments = mime_type.split(";")
    subtype = segments[0].strip().lower()
    if subtype.startswith("audio/l"):
        with contextlib.suppress(ValueError):
            bits = int(subtype.removeprefix("audio/l"))
            if bits > 0 and bits % 8 == 0:
                width = bits // 8
    else:
        # Not linear PCM. The caller wraps the bytes in a WAV header
        # regardless, so a container format arriving here (audio/wav,
        # audio/mpeg) would be double-wrapped and play as noise. Say so rather
        # than silently assuming the defaults.
        logger.warning(
            "Unexpected TTS mime type %r; assuming %d Hz / %d-bit PCM.",
            mime_type,
            rate,
            width * 8,
        )

    for segment in segments[1:]:
        key, separator, value = segment.partition("=")
        if separator and key.strip().lower() == "rate":
            with contextlib.suppress(ValueError):
                rate = int(value.strip())

    return rate, width


def pcm_to_wav(
    pcm_data: bytes,
    *,
    sample_rate: int = GOOGLE_TTS_SAMPLE_RATE,
    sample_width: int = GOOGLE_TTS_SAMPLE_WIDTH,
    channels: int = GOOGLE_TTS_CHANNELS,
) -> bytes:
    """Wrap raw little-endian PCM in a RIFF/WAVE container.

    Uses the stdlib ``wave`` module deliberately: the runtime images install no
    ffmpeg or libsndfile, so pydub and soundfile are not available. ``wave``
    patches the RIFF and data chunk sizes on close, which is why ``getvalue()``
    has to come after the ``with`` block.
    """
    frame_size = sample_width * channels
    # writeframes accepts a partial trailing frame and then declares a frame
    # count that disagrees with the data chunk size, which some players reject.
    usable = len(pcm_data) - (len(pcm_data) % frame_size)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_data[:usable])
    return buffer.getvalue()


_SENTENCE_ENDS = (". ", "! ", "? ", ".\n", "!\n", "?\n", "\n\n")


def truncate_for_tts(text: str, limit: int) -> tuple[str, bool]:
    """Return ``(text to speak, was truncated)`` for a provider character limit.

    Every provider rejects over-limit input with an error rather than
    truncating it, so the cut has to happen here. Chunking is not an option:
    joining MP3 responses back together would need ffmpeg, which the images do
    not have.

    The cut lands on the last sentence boundary in the final quarter of the
    budget, else the last space, so speech never stops mid-word.
    """
    if len(text) <= limit:
        return text, False

    window = text[:limit]
    ends = [
        found + len(marker)
        for marker in _SENTENCE_ENDS
        if (found := window.rfind(marker)) != -1
    ]
    cut = max(ends) if ends else -1
    if cut < limit * 3 // 4:
        # Take the word boundary only when it is actually later than the
        # sentence one. Replacing unconditionally threw away a good cut
        # whenever the last sentence ended early and the tail was a long
        # unspaced run -- a table, a URL, a base64 blob -- truncating the
        # reply far harder than the budget required.
        cut = max(cut, window.rfind(" ") + 1)
    if cut <= 0:
        cut = limit
    return window[:cut].rstrip(), True


# ===== Backward Compatibility (deprecated) =====
# These alias ElevenLabs unconditionally, which is wrong whenever another
# provider is selected. Nothing under src/ routes through them any more -- the
# registry above replaced every use. Kept for out-of-tree importers.
VOICE_IDS = ELEVENLABS_VOICE_IDS
DEFAULT_VOICE = ELEVENLABS_DEFAULT_VOICE
STT_MODEL = ELEVENLABS_STT_MODEL
TTS_MODEL = ELEVENLABS_TTS_MODEL
