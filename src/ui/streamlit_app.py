"""
Streamlit UI for the EngiAI chatbot.

This provides a web-based chat interface for interacting with the multi-agent system.
"""

import base64
import datetime
import logging
import os
import re
import secrets
import sys
import tempfile
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import streamlit as st
from elevenlabs.client import ElevenLabs
from langchain_core.messages import HumanMessage
from openai import OpenAI

logger = logging.getLogger(__name__)

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from config import config  # noqa: E402
from src.cad import cad_setting_defaults  # noqa: E402
from src.tools import MMOREClient  # noqa: E402
from src.tools.hpc import (  # noqa: E402
    set_current_session_id,
    set_hpc_progress_callback,
)
from src.tools.mmore_client import set_mmore_progress_callback  # noqa: E402
from src.tools.print_confirmation import (  # noqa: E402
    bind_session as bind_print_session,
)
from src.ui import chat, home, settings, wandb_report  # noqa: E402
from src.ui.activity import ActivityTracker  # noqa: E402
from src.ui.cad_card import (  # noqa: E402
    attach_turn_events,
    cad_log_csv,
    cad_log_exists,
    turn_mark,
    turn_parts,
    user_changes_note,
)
from src.ui.canvas_sync import (  # noqa: E402
    pull_canvas_after_turn as _pull_canvas_after_turn,
)
from src.ui.canvas_sync import (  # noqa: E402
    push_canvas_before_turn as _push_canvas_before_turn,
)
from src.ui.charts import convergence_charts  # noqa: E402
from src.ui.chat_export import file_stem, to_json, to_markdown, to_pdf  # noqa: E402
from src.ui.chat_management import (  # noqa: E402
    chat_is_listable,
    chat_messages,
    create_new_chat,
    delete_chat,
    describe_model,
    ensure_agent,
    get_db,
    get_selected_model,
    get_supervisor_init_error,
    group_chats,
    initialize_chat_state,
    load_chats_from_database,
    model_option_label,
    rename_chat,
    save_active_chat_to_storage,
    select_model,
    switch_to_chat,
    sync_active_chat_to_session,
    toggle_pin_chat,
)
from src.ui.confirmation_handler import (  # noqa: E402
    check_streamlit_interrupt,
    handle_confirmation_response,
    show_confirmation_prompt,
)
from src.ui.database import DatabaseManager, DatabaseUnavailableError  # noqa: E402
from src.ui.file_processing import (  # noqa: E402
    process_uploaded_images,
)
from src.ui.job_badges import job_state_badge  # noqa: E402
from src.ui.message_processing import (  # noqa: E402
    format_and_display_messages,
)
from src.ui.notices import show_flashed  # noqa: E402
from src.ui.voices import (  # noqa: E402
    ELEVENLABS_STT_MODEL,
    ELEVENLABS_TTS_MODEL,
    GOOGLE_TTS_ATTEMPTS,
    GOOGLE_TTS_INSTRUCTION,
    OPENAI_STT_MODEL,
    PROVIDERS,
    VOICE_PROVIDER,
    configured_providers,
    parse_pcm_mime,
    pcm_to_wav,
    resolve_provider,
    resolve_stt_provider,
    resolve_tts_model,
    resolve_voice,
    truncate_for_tts,
    voice_setting_defaults,
)
from src.utils.api_usage import (  # noqa: E402
    UNLIMITED_LIMIT_VALUE,
    USAGE_THRESHOLD_CRITICAL,
    USAGE_THRESHOLD_WARNING,
    get_tavily_usage,
    is_api_key_configured,
)
from src.utils.weave_integration import init_weave  # noqa: E402

# Suppress Pydantic field attribute warnings from dependencies (LangChain, Weave)
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module="pydantic._internal._generate_schema",
)


def _initialize_stl_settings() -> None:
    """Initialize STL viewer settings from database."""
    # Get database manager
    if "db_manager" not in st.session_state:
        st.session_state.db_manager = DatabaseManager()

    db = st.session_state.db_manager

    # Default values - consolidated from all settings
    defaults: dict[str, Any] = {
        # STL and media settings
        "stl_color": "#0069B4",
        "stl_material": "material",
        "stl_height": 400,
        "stl_auto_rotate": True,
        "stl_opacity": 1.0,
        "stl_shininess": 100,
        "media_save_dir": str(Path(__file__).parent.parent.parent / "outputs"),
        "media_auto_save": False,
        # Chat and streaming
        # Avoid delaying completed local responses with the fixed-speed
        # typewriter animation. Users can opt back in from Settings.
        "enable_streaming": False,
        # Job monitoring
        "job_monitor_refresh_interval": 60,  # seconds
        "job_monitor_auto_add": False,  # Ask before monitoring by default
        # SLURM/HPC configuration
        "slurm_venv_path": "~/venvs/engiai",
        "slurm_project_path": "$HOME/EngiOpt",
        "slurm_email_user": "",
        "slurm_logs_dir": "$SCRATCH/logs",
        "slurm_wandb_entity": "",
        "slurm_wandb_project": "engiopt",
        "hf_home_remote": "$SCRATCH/models",
        "hf_datasets_cache_remote": "$SCRATCH/datasets",
        # Voice interaction settings. Shared with settings._load_settings_from_db
        # so the two loaders cannot drift apart.
        **voice_setting_defaults(),
        **cad_setting_defaults(),
    }

    # Load from database or use defaults
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = db.get_setting(key, value)


def initialize_session_state() -> None:
    """Initialize Streamlit session state variables."""
    # Initialize chat state
    initialize_chat_state()

    # Try to load chats from database on first run
    if "chats_loaded" not in st.session_state:
        load_chats_from_database()
        st.session_state.chats_loaded = True

    # Create first chat if none exists
    if not st.session_state.chats:
        create_new_chat()

    # Page navigation
    if "current_page" not in st.session_state:
        st.session_state.current_page = "chat"

    # Initialize session ID for SSH credential isolation
    if "session_id" not in st.session_state:
        st.session_state.session_id = secrets.token_hex(16)

    # Set session ID for HPC tools
    set_current_session_id(st.session_state.session_id)

    # Scope printer confirmations to this browser session AND the open chat.
    # Must happen here, before the agent runs: Streamlit serves every session
    # from one process and the approval store is process-global, so without this
    # one user could see and approve another user's print. The chat id is part of
    # it because one browser switches between conversations -- a request raised in
    # chat A must not appear in, or be approvable from, chat B.
    bind_print_session(
        f"{st.session_state.session_id}:{st.session_state.get('active_chat_id')}"
    )

    # Initialize STL viewer settings
    _initialize_stl_settings()

    # Voice clients. These go through is_api_key_configured rather than a bare
    # truthiness check so a placeholder such as OPENAI_API_KEY=replace-me does
    # not build a live client that then 401s on every message.
    if "elevenlabs_client" not in st.session_state:
        api_key = os.getenv("ELEVENLABS_API_KEY")
        st.session_state.elevenlabs_client = (
            ElevenLabs(api_key=api_key) if is_api_key_configured(api_key) else None
        )

    if "openai_client" not in st.session_state:
        api_key = os.getenv("OPENAI_API_KEY")
        st.session_state.openai_client = (
            OpenAI(api_key=api_key) if is_api_key_configured(api_key) else None
        )

    # The Gemini client is built lazily by _get_google_client(): importing
    # google.genai costs ~0.7s and nothing else in this app imports it, so an
    # app opened without using voice output should not pay for it.
    st.session_state.setdefault("google_client", None)


def transcribe_audio_openai(audio_data) -> str | None:
    """Transcribe audio using OpenAI Whisper STT.

    Args:
        audio_data: Audio file object (UploadedFile from Streamlit) or bytes

    Returns:
        Transcribed text or None if failed
    """
    if not st.session_state.openai_client:
        logger.warning("OpenAI client not initialized, skipping transcription")
        return None

    try:
        # Log audio properties before transcription
        if hasattr(audio_data, "read"):
            audio_data.seek(0, 2)  # Seek to end
            file_size = audio_data.tell()
            audio_data.seek(0)  # Reset to beginning
            logger.info(f"Audio file size before transcription: {file_size} bytes")

        # Prepare file for transcription
        transcription = _transcribe_with_openai(audio_data)

        # Validate transcription result
        return _validate_transcription_result(transcription)

    except Exception as e:
        _handle_openai_error(e, "transcription")
        return None


def _transcribe_with_openai(audio_data) -> Any:
    """Helper to transcribe audio with OpenAI, handling temporary files."""
    # OpenAI Whisper expects file-like objects with a name attribute
    if hasattr(audio_data, "name"):
        # It's already a file-like object with a name
        return st.session_state.openai_client.audio.transcriptions.create(
            model=OPENAI_STT_MODEL,
            file=audio_data,
        )

    # Create a temporary file for bytes data
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
        # Write audio data to temp file
        if hasattr(audio_data, "read"):
            audio_data.seek(0)
            temp_file.write(audio_data.read())
        else:
            temp_file.write(audio_data)
        temp_path = Path(temp_file.name)

    try:
        # Transcribe using temp file
        with temp_path.open("rb") as f:
            return st.session_state.openai_client.audio.transcriptions.create(
                model=OPENAI_STT_MODEL,
                file=f,
            )
    finally:
        # Clean up temp file
        if temp_path.exists():
            temp_path.unlink()


def _validate_transcription_result(transcription: Any) -> str | None:
    """Return the transcript, or None after telling the user no speech was heard.

    Only its length is logged: the text is what the user said, and the logs are
    readable by everyone with access to the container. The empty check comes
    first so a missing transcript gets this message, not a TypeError from len().
    """
    text = transcription.text
    if not text or not text.strip():
        logger.warning(
            "Transcription returned empty text - possible causes: "
            "1) No speech in audio, 2) Audio quality too low, "
            "3) Background noise, 4) Unsupported audio format/codec"
        )
        st.warning(
            "⚠️ No speech detected in audio. Possible issues:\n"
            "- Audio quality too low or too much background noise\n"
            "- Microphone not working properly\n"
            "- Speech was too quiet or unclear\n\n"
            "Please try again, speak more clearly, or type your message."
        )
        return None

    logger.info("Transcription received (%d characters)", len(text))
    return text


def _handle_openai_error(e: Exception, operation: str) -> None:
    """Handle OpenAI API errors with appropriate user messages."""
    error_str = str(e)
    if "quota_exceeded" in error_str or "insufficient_quota" in error_str:
        logger.warning(f"OpenAI quota exceeded: {e}")
        st.warning(
            f"⚠️ OpenAI quota exceeded. Voice {operation} disabled for this message."
        )
    elif "Unauthorized" in error_str or "401" in error_str:
        logger.error("OpenAI authentication failed")
        st.error("❌ OpenAI API authentication failed. Check your API key.")
    else:
        logger.error(f"OpenAI {operation} failed")
        st.warning(
            f"⚠️ Voice {operation} failed. Please try again or type your message."
        )


def transcribe_audio_elevenlabs(audio_data) -> str | None:
    """Transcribe audio using ElevenLabs STT.

    Args:
        audio_data: Audio file object (UploadedFile from Streamlit) or bytes

    Returns:
        Transcribed text or None if failed
    """
    if not st.session_state.elevenlabs_client:
        logger.warning("ElevenLabs client not initialized, skipping transcription")
        return None

    try:
        # Log audio properties before transcription
        if hasattr(audio_data, "read"):
            # Get file size
            audio_data.seek(0, 2)  # Seek to end
            file_size = audio_data.tell()
            audio_data.seek(0)  # Reset to beginning
            logger.info(f"Audio file size before transcription: {file_size} bytes")

        # Pass the audio_data directly to ElevenLabs
        # It can handle both UploadedFile objects and BytesIO
        # Note: ElevenLabs STT may struggle with:
        # - Very short audio clips (< 1 second)
        # - Low sample rates (< 16kHz recommended)
        # - High background noise
        # - Non-standard WAV formats
        transcription = st.session_state.elevenlabs_client.speech_to_text.convert(
            file=audio_data,
            model_id=ELEVENLABS_STT_MODEL,
        )

        return _validate_transcription_result(transcription)

    except Exception as e:
        # Check for specific API errors
        error_str = str(e)
        if "quota_exceeded" in error_str:
            logger.warning(f"ElevenLabs quota exceeded: {e}")
            st.warning(
                "⚠️ ElevenLabs quota exceeded. Voice input disabled for this message."
            )
        elif "Unauthorized" in error_str or "401" in error_str:
            logger.exception("ElevenLabs authentication failed")
            st.error("❌ ElevenLabs API authentication failed. Check your API key.")
        else:
            logger.exception("STT failed")
            st.warning(
                "⚠️ Voice transcription failed. Please try again or type your message."
            )
        return None


_STT_FUNCS: dict[str, Callable[[Any], str | None]] = {
    "openai": transcribe_audio_openai,
    "elevenlabs": transcribe_audio_elevenlabs,
}


def transcribe_audio(audio_data) -> str | None:
    """Transcribe audio, falling back when the voice provider has no STT.

    Google Gemini is wired up for speech *output* only, so selecting it must
    not route recordings into the ElevenLabs branch with a client that is very
    likely None. ``resolve_stt_provider`` picks the first configured fallback
    (OpenAI Whisper, then ElevenLabs) instead.

    Args:
        audio_data: Audio file object (UploadedFile from Streamlit) or bytes

    Returns:
        Transcribed text or None if failed
    """
    provider = resolve_provider(st.session_state.get("voice_provider", VOICE_PROVIDER))
    stt_provider = resolve_stt_provider(provider, configured_providers())

    if stt_provider is None:
        logger.warning(
            "No speech-to-text provider configured (voice provider: %s)", provider
        )
        st.warning(
            f"⚠️ **Voice input unavailable.** {PROVIDERS[provider].display_name} "
            "does not provide speech-to-text and no fallback is configured. "
            "Set `OPENAI_API_KEY` or `ELEVENLABS_API_KEY`, or type your message."
        )
        return None

    if stt_provider != provider:
        logger.info(
            "%s has no speech-to-text; transcribing with %s", provider, stt_provider
        )
    else:
        logger.info("Using voice provider for STT: %s", stt_provider)

    return _STT_FUNCS[stt_provider](audio_data)


def generate_speech_openai(text: str, voice: str) -> tuple[bytes, str] | None:
    """Generate speech audio using OpenAI TTS.

    Args:
        text: Text to convert to speech
        voice: OpenAI voice name (e.g., "alloy", "echo", "ballad", "marin")

    Returns:
        ``(audio bytes, "mp3")`` or None if failed
    """
    if not st.session_state.openai_client:
        logger.warning("OpenAI client not initialized, skipping TTS")
        # The call site gates on configured_providers(), which reads the
        # environment; this gates on the client built at session start.
        # When they disagree the user would otherwise just get silence.
        st.warning("⚠️ OpenAI voice output is not configured. Check `OPENAI_API_KEY`.")
        return None

    model = resolve_tts_model("openai", st.session_state.get("voice_model_openai"))

    try:
        # Generate speech using OpenAI TTS
        response = st.session_state.openai_client.audio.speech.create(
            model=model,
            voice=voice,
            input=text,
        )

        # Convert response to bytes
        audio_bytes = response.content

    except Exception as e:
        # Check if it's an API error with quota exceeded
        error_str = str(e)
        if "quota_exceeded" in error_str or "insufficient_quota" in error_str:
            logger.warning(f"OpenAI quota exceeded: {e}")
            st.warning(
                "⚠️ OpenAI quota exceeded. Voice output disabled for this message."
            )
        elif "Unauthorized" in error_str or "401" in error_str:
            logger.exception("OpenAI authentication failed")
            st.error("❌ OpenAI API authentication failed. Check your API key.")
        else:
            logger.exception("TTS failed")
            st.warning("⚠️ Voice generation failed. Continuing without audio.")
        return None
    else:
        return audio_bytes, "mp3"


def generate_speech_elevenlabs(text: str, voice_id: str) -> tuple[bytes, str] | None:
    """Generate speech audio using ElevenLabs TTS.

    Args:
        text: Text to convert to speech
        voice_id: ElevenLabs voice ID

    Returns:
        ``(audio bytes, "mp3")`` or None if failed
    """
    if not st.session_state.elevenlabs_client:
        logger.warning("ElevenLabs client not initialized, skipping TTS")
        # The call site gates on configured_providers(), which reads the
        # environment; this gates on the client built at session start.
        # When they disagree the user would otherwise just get silence.
        st.warning(
            "⚠️ ElevenLabs voice output is not configured. Check `ELEVENLABS_API_KEY`."
        )
        return None

    try:
        audio_generator = st.session_state.elevenlabs_client.text_to_speech.convert(
            text=text,
            voice_id=voice_id,
            model_id=ELEVENLABS_TTS_MODEL,
            output_format="mp3_44100_128",
        )
        # Convert generator to bytes
        audio_bytes = b"".join(audio_generator)
    except Exception as e:
        # Check if it's an API error with quota exceeded
        error_str = str(e)
        if "quota_exceeded" in error_str:
            logger.warning(f"ElevenLabs quota exceeded: {e}")
            st.warning(
                "⚠️ ElevenLabs quota exceeded. Voice output disabled for this message."
            )
        elif "Unauthorized" in error_str or "401" in error_str:
            logger.exception("ElevenLabs authentication failed")
            st.error("❌ ElevenLabs API authentication failed. Check your API key.")
        else:
            logger.exception("TTS failed")
            st.warning("⚠️ Voice generation failed. Continuing without audio.")
        return None
    else:
        return audio_bytes, "mp3"


# Gemini's speech generation is served only on v1beta (see _get_google_client).
GEMINI_SPEECH_API_VERSION = "v1beta"


def _get_google_client() -> Any | None:
    """Return the cached google-genai client, creating it on first use.

    Built lazily because ``from google import genai`` costs roughly 0.7s and
    nothing else in this app imports it -- LangChain resolves
    langchain-google-genai only when LLM_MODEL names a Google model.

    ``api_key`` is passed explicitly rather than relying on ambient pickup:
    google-genai reads both GOOGLE_API_KEY and GEMINI_API_KEY and warns when
    both are set, and ``config._set_env_vars()`` writes GOOGLE_API_KEY
    unconditionally, including as an empty string.

    The API version is pinned to ``v1beta``. google-genai 3 defaults to the
    stable ``v1``, which serves no speech: it rejects ``speechConfig`` and has
    no TTS model, so every reply read aloud would fail with a 400.
    """
    client = st.session_state.get("google_client")
    if client is not None:
        return client
    if not is_api_key_configured(config.google_api_key):
        return None

    from google import genai  # noqa: PLC0415
    from google.genai import types  # noqa: PLC0415

    client = genai.Client(
        api_key=config.google_api_key,
        http_options=types.HttpOptions(api_version=GEMINI_SPEECH_API_VERSION),
    )
    st.session_state.google_client = client
    return client


def _first_audio_blob(response: Any) -> Any | None:
    """Return the first inline-data part carrying audio bytes, or None.

    The Google samples index ``candidates[0].content.parts[0]`` directly. That
    breaks in two ways seen in practice: the model can emit a non-audio part
    first, and ``content`` itself is sometimes None (with finish_reason=OTHER)
    without an exception being raised. Every hop is Optional in the SDK types,
    so this walks the structure rather than indexing into it.
    """
    for candidate in getattr(response, "candidates", None) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            blob = getattr(part, "inline_data", None)
            if blob is None or not getattr(blob, "data", None):
                continue
            # The mime check is the point of the walk: an inline part that
            # carries bytes but is not audio would otherwise be handed to
            # pcm_to_wav and play as noise.
            if str(getattr(blob, "mime_type", "") or "").lower().startswith("audio/"):
                return blob
    return None


def generate_speech_google(text: str, voice: str) -> tuple[bytes, str] | None:
    """Generate speech audio using Google Gemini TTS.

    Args:
        text: Text to convert to speech
        voice: Gemini prebuilt voice name (e.g. "Kore", "Puck", "Zephyr")

    Returns:
        ``(audio bytes, "wav")`` or None if failed

    Gemini returns headerless 16-bit PCM rather than a container format, so the
    bytes are wrapped in a RIFF/WAVE header here before the browser sees them.
    """
    client = _get_google_client()
    if client is None:
        logger.warning("Google client not initialized, skipping TTS")
        # The call site gates on configured_providers(), which reads the
        # environment; this gates on the client built at session start.
        # When they disagree the user would otherwise just get silence.
        st.warning(
            "⚠️ Google Gemini voice output is not configured. Check `GOOGLE_API_KEY`."
        )
        return None

    model = resolve_tts_model("google", st.session_state.get("voice_model_google"))

    try:
        from google.genai import types  # noqa: PLC0415

        config_ = types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=voice,
                    )
                )
            ),
        )
        blob = None
        # Gemini intermittently answers with a candidate that carries no
        # content at all and raises nothing -- markedly more often on short
        # inputs. The failure is transient, so one retry recovers it.
        for attempt in range(GOOGLE_TTS_ATTEMPTS):
            response = client.models.generate_content(
                # The instruction prefix is required, not cosmetic: sending the
                # reply on its own makes Gemini try to *answer* it, and the
                # request fails with "Model tried to generate text, but it
                # should only be used for TTS".
                model=model,
                contents=GOOGLE_TTS_INSTRUCTION + text,
                config=config_,
            )
            blob = _first_audio_blob(response)
            if blob is not None:
                break
            logger.warning(
                "Gemini TTS returned no audio part (model=%s, attempt %d/%d)",
                model,
                attempt + 1,
                GOOGLE_TTS_ATTEMPTS,
            )

        if blob is None:
            st.warning("⚠️ Voice generation failed. Continuing without audio.")
            return None

        sample_rate, sample_width = parse_pcm_mime(blob.mime_type or "")
        audio_bytes = pcm_to_wav(
            blob.data, sample_rate=sample_rate, sample_width=sample_width
        )

    except Exception as e:
        # google.genai.errors.APIError carries .status ("RESOURCE_EXHAUSTED")
        # and .code (429); a plain exception carries neither, so both are
        # folded into one haystack rather than importing the errors module on
        # the hot path.
        haystack = f"{getattr(e, 'status', '')} {getattr(e, 'code', '')} {e}"
        if "RESOURCE_EXHAUSTED" in haystack or "429" in haystack:
            logger.warning(f"Google Gemini quota exceeded: {e}")
            st.warning(
                "⚠️ Google Gemini quota exceeded. "
                "Voice output disabled for this message."
            )
        elif (
            "PERMISSION_DENIED" in haystack
            or "UNAUTHENTICATED" in haystack
            or "API key not valid" in haystack
            or "401" in haystack
            or "403" in haystack
        ):
            logger.exception("Google Gemini authentication failed")
            st.error(
                "❌ Google Gemini authentication failed. Check your GOOGLE_API_KEY."
            )
        elif "404" in haystack or "NOT_FOUND" in haystack:
            # An unrecognised voice name 404s rather than returning a 400, so
            # without this arm a bad voice reads as a generic outage.
            logger.exception("Gemini rejected the model or voice")
            st.warning(
                f"⚠️ Google Gemini does not recognise model `{model}` or voice "
                f"`{voice}`. Continuing without audio."
            )
        elif "INVALID_ARGUMENT" in haystack or "400" in haystack:
            logger.exception("Google Gemini rejected the TTS request")
            st.warning(
                "⚠️ Google Gemini rejected the request. Continuing without audio."
            )
        else:
            logger.exception("TTS failed")
            st.warning("⚠️ Voice generation failed. Continuing without audio.")
        return None
    else:
        return audio_bytes, "wav"


_TTS_FUNCS: dict[str, Callable[[str, str], tuple[bytes, str] | None]] = {
    "elevenlabs": generate_speech_elevenlabs,
    "openai": generate_speech_openai,
    "google": generate_speech_google,
}


def generate_speech(text: str, voice_id: str) -> tuple[bytes, str] | None:
    """Generate speech audio using the configured voice provider.

    Args:
        text: Text to convert to speech
        voice_id: Voice ID or name (depends on provider)

    Returns:
        ``(audio bytes, container format)`` or None if failed.

    The format is returned rather than looked up by the caller so the bytes can
    never be labelled with a provider the user switched to mid-request.
    """
    provider = resolve_provider(st.session_state.get("voice_provider", VOICE_PROVIDER))
    spec = PROVIDERS[provider]

    speech_text, truncated = truncate_for_tts(text, spec.max_input_chars)
    if truncated:
        logger.info(
            "Truncated TTS input from %d to %d characters for %s",
            len(text),
            len(speech_text),
            provider,
        )
        st.caption(
            f"🔊 Only the first {len(speech_text):,} characters were read aloud "
            f"({spec.display_name} accepts {spec.max_input_chars:,} per request)."
        )

    logger.info(f"Using voice provider for TTS: {provider} with voice: {voice_id}")

    # Each provider function reports its own failure to the user, so there is
    # deliberately no warning here.
    return _TTS_FUNCS[provider](speech_text, voice_id)


def process_user_input(user_input: str | dict[str, Any] | Any) -> None:  # noqa: PLR0912, PLR0915
    """Process user input and generate response.

    Args:
        user_input: The user's message (string) or dict with 'text' and 'files' keys
    """
    # Built here rather than at startup, so opening the app costs nothing when
    # no message is sent. Returns immediately once built; ensure_agent shows its
    # own spinner on the run that actually constructs one.
    agent = ensure_agent()

    if agent is None:
        init_error = get_supervisor_init_error()
        if init_error:
            st.error(
                f"The assistant failed to initialize: {init_error}\n\n"
                "Check your `.env` configuration (LLM provider keys, model name) "
                "and the application logs for details, then restart.",
                icon="🚫",
            )
        else:
            st.error(
                "The assistant could not start. "
                "Check your `.env` configuration and the application logs, then restart.",
                icon="🚫",
            )
        return

    # Parse input - handle both string and dict formats
    # st.chat_input with files returns a ChatInputValue object with 'text' and 'files' attributes
    if isinstance(user_input, str):
        text_content = user_input
        files = []
        audio_data = None
    elif hasattr(user_input, "text") and hasattr(user_input, "files"):
        # ChatInputValue object from Streamlit
        text_content = str(user_input.text) if user_input.text else ""
        files = list(user_input.files) if user_input.files else []
        # Check for audio attribute (Streamlit chat_input with accept_audio=True)
        audio_data = user_input.audio if hasattr(user_input, "audio") else None
    elif isinstance(user_input, dict):
        text_content = user_input.get("text", "")
        files = user_input.get("files", [])
        audio_data = user_input.get("audio")
    else:
        # Fallback: convert to string
        text_content = str(user_input)
        files = []
        audio_data = None

    # Process images if any
    images_for_display: list[dict[str, str]] = []
    images_for_agent: list[dict[str, Any]] = []
    if files:
        images_for_display, images_for_agent = process_uploaded_images(files)

    # Handle voice input (STT)
    audio_base64 = None
    transcribed_text = None
    if (
        audio_data
        and st.session_state.get("voice_enabled")
        and st.session_state.get("voice_input_enabled")
    ):
        with st.spinner("🎤 Transcribing your audio..."):
            # Log audio info for debugging
            logger.info(f"Audio data type: {type(audio_data)}")
            if hasattr(audio_data, "type"):
                logger.info(f"Audio MIME type: {audio_data.type}")
            if hasattr(audio_data, "name"):
                logger.info(f"Audio name: {audio_data.name}")
            if hasattr(audio_data, "size"):
                logger.info(f"Audio size: {audio_data.size} bytes")

            # Pass the audio_data to transcribe_audio(), which routes to ElevenLabs or OpenAI based on the provider setting
            transcribed_text = transcribe_audio(audio_data)

            if transcribed_text is not None:
                # Use transcription as text content (even if empty)
                text_content = transcribed_text

                # Read audio bytes for storage (after transcription)
                if hasattr(audio_data, "read"):
                    # Reset file pointer if it was read during transcription
                    if hasattr(audio_data, "seek"):
                        audio_data.seek(0)
                    audio_bytes = audio_data.read()
                else:
                    audio_bytes = audio_data

                # Convert audio to base64 for storage
                audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")

                # If transcription is empty, notify user
                if not text_content.strip():
                    text_content = "[Voice message - no speech detected]"

    # Check if we're waiting for confirmation from a previous interrupt
    if st.session_state.waiting_for_confirmation:
        handle_confirmation_response(text_content)
        save_active_chat_to_storage()  # Save after confirmation response
        return

    # Check if this is a simple "add to knowledge" request with PDF attachments
    has_pdfs = any(f.get("type") == "application/pdf" for f in images_for_display)
    is_knowledge_upload = has_pdfs and text_content.lower().strip() in [
        "add to my knowledge",
        "add to knowledge",
        "add to my knowledge base",
        "add to knowledge base",
        "upload to knowledge",
        "upload to knowledge base",
    ]

    # Normal flow - add user message to display
    message_dict: dict[str, Any] = {"role": "user", "content": text_content}
    if images_for_display:
        message_dict["images"] = images_for_display
    if audio_base64:
        audio_format = getattr(audio_data, "type", "audio/wav")
        message_dict["audio"] = {
            "data": audio_base64,
            "format": audio_format,
            "transcribed": True,
        }
    st.session_state.messages.append(message_dict)

    # Save user message to database (strip 'bytes' field - only store base64)
    if st.session_state.active_chat_id:
        db = get_db()
        # Remove 'bytes' field before saving to database (only keep base64)
        images_for_db = (
            [
                {k: v for k, v in img.items() if k != "bytes"}
                for img in images_for_display
            ]
            if images_for_display
            else None
        )
        audio_for_db = (
            {
                "data": audio_base64,
                "format": getattr(audio_data, "type", "audio/wav").split("/")[-1],
            }
            if audio_base64
            else None
        )
        # Prepare attachments dict
        attachments: dict[str, Any] = {}
        if images_for_db:
            attachments["images"] = images_for_db
        if audio_for_db:
            attachments["audio"] = audio_for_db
        db.add_message(
            conversation_id=st.session_state.active_chat_id,
            role="user",
            content=text_content,
            attachments=attachments or None,
        )

    # Filter out PDFs from images_for_agent (PDFs are handled separately via text extraction)
    non_pdf_images = (
        [
            img
            for img in images_for_agent
            if not any(
                f.get("type") == "application/pdf"
                and f.get("data") in img.get("image_url", {}).get("url", "")
                for f in images_for_display
            )
        ]
        if has_pdfs
        else images_for_agent
    )

    # Create LangChain message with multimodal content if images present (no PDFs)
    if non_pdf_images:
        # Create multimodal content: [text, image1, image2, ...]
        message_content: list[dict[str, Any]] = [
            {"type": "text", "text": text_content},
            *non_pdf_images,
        ]
        human_message = HumanMessage(
            content=cast(str | list[str | dict[Any, Any]], message_content)
        )
    else:
        human_message = HumanMessage(content=text_content)

    # What the user changed in a part card since the agent last looked: for the
    # agent's history only, ahead of the message it may well be about.
    cad_note = user_changes_note(st.session_state.active_chat_id)
    if cad_note:
        st.session_state.agent_state["messages"].append(HumanMessage(content=cad_note))

    # Add user message to agent state (PDFs will be added via text extraction later)
    st.session_state.agent_state["messages"].append(human_message)

    # Display user message
    with st.chat_message("user"):
        st.markdown(text_content)
        # Display uploaded files
        if images_for_display:
            for file_data in images_for_display:
                file_type = file_data.get("type", "")
                file_name = file_data.get("name", "file")

                if file_type == "application/pdf":
                    # Display PDF as info (will be sent to AI)
                    st.info(f"📄 Attached: {file_name}")
                else:
                    # Display as image
                    img_bytes = base64.b64decode(file_data["data"])
                    st.image(img_bytes, width=400)

    # Generate response
    with st.chat_message("assistant"):
        # What the run is doing -- the agent the supervisor picked, the tools it
        # runs -- in place of a bare spinner; see src/ui/activity.py. It sits in
        # a slot so the knowledge-upload path, which runs no agent, can clear it.
        activity_slot = st.empty()
        activity = ActivityTracker(activity_slot.status("Working…", expanded=True))
        # A copy: st.session_state.config is saved with the chat, and the
        # tracker must not be.
        run_config = {**st.session_state.config, "callbacks": [activity]}
        try:
            # Check if we have PDFs - extract and add to RAG system
            pdf_files = [
                f for f in images_for_display if f.get("type") == "application/pdf"
            ]

            # Track messages before invocation
            messages_before = len(st.session_state.agent_state["messages"])

            # Create progress status placeholders FIRST
            hpc_status_placeholder = st.empty()
            hpc_progress_messages = []
            mmore_status_placeholder = st.empty()
            mmore_progress_messages = []

            def hpc_progress_callback(step: str, message: str) -> None:
                """Callback to display HPC operation progress."""
                # Map steps to emoji icons
                step_icons = {
                    "prepare": "📁",
                    "transfer": "📤",
                    "submit": "🚀",
                    "complete": "✅",
                }
                icon = step_icons.get(step, "⚙️")

                # Add to progress messages
                progress_line = f"{icon} {message}"
                hpc_progress_messages.append(progress_line)

                # Display all progress in the placeholder
                with hpc_status_placeholder.container():
                    st.info("\n\n".join(hpc_progress_messages))

                # If job was submitted, handle monitoring based on user preference
                if step == "complete" and "Job ID:" in message:
                    job_id = extract_job_id_from_response(message)
                    if job_id:
                        # Check if auto-add is enabled
                        auto_add = st.session_state.get("job_monitor_auto_add", False)
                        if auto_add:
                            # Automatically add to monitor
                            add_job_to_monitor(job_id, "SUBMITTED")
                            logger.info(f"Job {job_id} automatically added to monitor")
                        else:
                            # Store the job ID temporarily for the prompt
                            if "pending_job_monitor" not in st.session_state:
                                st.session_state.pending_job_monitor = []
                            st.session_state.pending_job_monitor.append(job_id)
                            logger.info(
                                f"Job {job_id} submitted, will prompt user to monitor"
                            )

            def mmore_progress_callback(step: str, message: str) -> None:
                """Callback to display MMORE operation progress."""
                # Map steps to emoji icons
                step_icons = {
                    "prepare": "📄",
                    "upload": "📤",
                    "process": "⚙️",
                    "download": "⬇️",
                    "complete": "✅",
                    "error": "❌",
                }
                icon = step_icons.get(step, "📝")

                # Add to progress messages
                progress_line = f"{icon} {message}"
                mmore_progress_messages.append(progress_line)

                # Display all progress in the placeholder
                with mmore_status_placeholder.container():
                    st.info("\n\n".join(mmore_progress_messages))

            # Set progress callback for HPC operations
            set_hpc_progress_callback(hpc_progress_callback)

            # Set progress callback for MMORE operations
            set_mmore_progress_callback(mmore_progress_callback)

            # Upload PDFs to MMORE AFTER setting up progress callbacks
            if pdf_files:
                try:
                    mmore_client = MMOREClient()
                    db = get_db()  # Get database instance

                    # Process and store each PDF in MMORE
                    for pdf_file in pdf_files:
                        # Use original bytes if available (avoids decode), otherwise decode from base64
                        pdf_bytes: bytes = (
                            cast(bytes, pdf_file["bytes"])
                            if "bytes" in pdf_file and pdf_file["bytes"] is not None
                            else base64.b64decode(pdf_file["data"])
                        )
                        file_name = pdf_file.get("name", "document.pdf")

                        # Write to temporary file for MMORE upload
                        with tempfile.NamedTemporaryFile(
                            suffix=".pdf", delete=False
                        ) as tmp_file:
                            tmp_file.write(pdf_bytes)
                            tmp_path = tmp_file.name

                        try:
                            # Upload to MMORE (uses file stem as ID)
                            file_id = Path(file_name).stem
                            mmore_client.upload_file(
                                file_path=tmp_path,
                                file_id=file_id,
                                original_name=file_name,
                            )

                            # Report completion through progress callback
                            mmore_progress_callback(
                                "complete",
                                f"✓ Successfully indexed '{file_name}' - ready for queries!",
                            )

                            st.success(
                                f"✓ Added '{file_name}' to MMORE knowledge base (ID: {file_id})"
                            )
                            logger.info(
                                f"Uploaded {file_name} to MMORE with ID {file_id}"
                            )

                        except Exception as e:
                            st.error(f"Error uploading '{file_name}' to MMORE: {e!s}")
                            logger.exception(f"Failed to upload {file_name} to MMORE")
                        finally:
                            # Clean up temp file
                            tmp_file_path = Path(tmp_path)
                            if tmp_file_path.exists():
                                tmp_file_path.unlink()

                except Exception as e:
                    st.error(f"Error processing PDF: {e!s}")
                    # Continue with regular processing

            # If this was just a simple knowledge upload request, provide a direct response
            if is_knowledge_upload:
                activity_slot.empty()
                # Provide a helpful response without invoking the agent
                uploaded_names = ", ".join(
                    [f"'{f.get('name', 'document.pdf')}'" for f in pdf_files]
                )
                response_text = (
                    f"✅ Successfully added {uploaded_names} to the MMORE knowledge base!\n\n"
                    f"You can now ask questions about {'this document' if len(pdf_files) == 1 else 'these documents'}. "
                    f"For example:\n"
                    f'- "What is this paper about?"\n'
                    f'- "Summarize the key findings"\n'
                    f'- "What methods did they use?"'
                )

                # Display the response
                st.markdown(response_text)

                # Add to display history
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response_text,
                    }
                )

                # Save assistant message to database
                if st.session_state.active_chat_id:
                    db = get_db()
                    db.add_message(
                        conversation_id=st.session_state.active_chat_id,
                        role="assistant",
                        content=response_text,
                        attachments=None,
                    )

                # Save chat state
                save_active_chat_to_storage()
                return

            # Hand the user's drawing to the canvas server before the agent
            # runs, so get_canvas can see it. Gated on the scene having changed:
            # in practice this fires only after "Send to Chat" or a server
            # restart, and costs nothing otherwise.
            _push_canvas_before_turn()
            # The part log's position, so the parts this turn changes are its own.
            cad_mark = turn_mark(st.session_state.active_chat_id)

            try:
                # Invoke the agent
                result = st.session_state.agent.invoke(
                    st.session_state.agent_state, run_config
                )
            finally:
                # Clear progress callbacks after invocation
                set_hpc_progress_callback(None)
                set_mmore_progress_callback(None)
                # Clear the status placeholders
                hpc_status_placeholder.empty()
                mmore_status_placeholder.empty()

            # Read anything the agent drew back out, HERE rather than near the
            # st.rerun() at the end of this function. Three paths below return
            # early -- most importantly the CLI confirmation branch -- and a
            # pull placed after them would silently lose a drawing whenever the
            # turn also asked to run a command.
            #
            # This only observes the FIRST invoke. Every path that resumes the
            # graph needs its own pull: the auto-resume below, and
            # handle_confirmation_response once the user answers.
            _pull_canvas_after_turn(result, messages_before)

            # Check if graph was interrupted for confirmation
            is_interrupted, user_request = check_streamlit_interrupt()

            if is_interrupted:
                # Update state
                st.session_state.agent_state = result

                # Check if this is an auto-resume (question, not command)
                if user_request == "__AUTO_RESUME__":
                    # No tool calls detected - auto-resume without confirmation
                    result = st.session_state.agent.invoke(None, run_config)
                    st.session_state.agent_state = result
                    # Pull again: the first pull above only saw the run that was
                    # interrupted. Anything the resumed run drew would otherwise
                    # never be read back.
                    _pull_canvas_after_turn(result, messages_before)
                    # Continue to display messages normally (don't return early)
                else:
                    # Store messages_before for use after confirmation
                    st.session_state.messages_before_confirmation = messages_before
                    # And the part log's position, for the parts the resumed run changes.
                    st.session_state.cad_mark_before_confirmation = cad_mark
                    activity.finish(waiting=True)
                    # Show confirmation prompt and wait for user response
                    show_confirmation_prompt(user_request)
                    save_active_chat_to_storage()  # Save before waiting
                    return  # Wait for user's confirmation response

            # Update agent state
            st.session_state.agent_state = result
            activity_record = activity.finish()

            # Get and display new messages with streaming (based on user preference)
            new_messages = st.session_state.agent_state["messages"][messages_before:]
            use_streaming = st.session_state.get("enable_streaming", False)
            full_response, suggested_prompts = format_and_display_messages(
                new_messages, use_streaming=use_streaming
            )

            if full_response:
                # Generate voice output (TTS)
                assistant_audio: dict[str, Any] | None = None
                provider = resolve_provider(
                    st.session_state.get("voice_provider", VOICE_PROVIDER)
                )
                spec = PROVIDERS[provider]

                if (
                    st.session_state.get("voice_enabled")
                    and st.session_state.get("voice_output_enabled")
                    and provider in configured_providers()
                ):
                    with st.spinner("🔊 Generating audio response..."):
                        # The registry maps a display name to whatever the
                        # provider's API wants -- a UUID for ElevenLabs, the
                        # name itself for OpenAI and Google -- and coerces a
                        # name left over from a different provider.
                        voice_name, voice_id = resolve_voice(
                            provider,
                            st.session_state.get("voice_selected"),
                            st.session_state.get(spec.model_setting_key),
                        )

                        result = generate_speech(full_response, voice_id)
                        if result is not None:
                            audio_bytes, audio_format = result
                            assistant_audio = {
                                "data": base64.b64encode(audio_bytes).decode("utf-8"),
                                "format": audio_format,
                                # Stored so the player can name the voice this
                                # message was actually spoken in, rather than
                                # whichever one happens to be selected later.
                                "voice": voice_name,
                            }

                cad_parts, cad_events = turn_parts(
                    st.session_state.active_chat_id, cad_mark
                )
                # Save to display history
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": full_response,
                    "suggested_prompts": suggested_prompts,
                    "activity": activity_record,
                    "model": get_selected_model(),
                    # The optimizations this turn ran, drawn under the answer.
                    "charts": convergence_charts(new_messages),
                    # The parts it made or changed, each shown as a part card.
                    "cad": cad_parts,
                }
                if assistant_audio:
                    assistant_msg["audio"] = assistant_audio
                st.session_state.messages.append(assistant_msg)

                # Save assistant message to database
                if st.session_state.active_chat_id:
                    db = get_db()
                    # Prepare attachments dict
                    assistant_attachments: dict[str, Any] = {}
                    if assistant_audio:
                        assistant_attachments["audio"] = dict(assistant_audio)
                    # Kept on the message: a rating is saved against it.
                    assistant_msg["id"] = db.add_message(
                        conversation_id=st.session_state.active_chat_id,
                        role="assistant",
                        content=full_response,
                        suggested_prompts=suggested_prompts,
                        attachments=assistant_attachments or None,
                        activity=activity_record,
                        model=assistant_msg["model"],
                        charts=assistant_msg["charts"] or None,
                        cad=assistant_msg["cad"] or None,
                    )
                    attach_turn_events(
                        cad_events,
                        assistant_msg["id"],
                        st.session_state.get("session_id"),
                    )
            else:
                st.info("Agent is processing... (no response yet)")

            # Save chat state after successful interaction
            save_active_chat_to_storage()

            # Trigger rerun so that chat.py renders all messages with buttons
            st.rerun()

        except Exception as e:
            activity.fail()
            error_msg = f"❌ **Error:** {e!s}"
            st.error(error_msg)
            # Remove the last user message on error
            if st.session_state.agent_state["messages"]:
                st.session_state.agent_state["messages"].pop()
            # Save even on error
            save_active_chat_to_storage()


def _get_usage_status(max_percentage: float) -> tuple[str, str]:
    """Get status color and text based on usage percentage."""
    if max_percentage > USAGE_THRESHOLD_CRITICAL:
        return "🔴", "Critical"
    if max_percentage > USAGE_THRESHOLD_WARNING:
        return "🟡", "High"
    return "🟢", "Good"


def _format_usage_text(usage: int, limit: int, percentage: float) -> str:
    """Format usage text with or without limit."""
    if limit == UNLIMITED_LIMIT_VALUE:
        return f"{usage:,} requests"
    return f"{usage:,}/{limit:,} ({percentage:.0f}%)"


def render_tavily_usage_widget() -> None:
    """Render a compact Tavily API usage widget in the sidebar."""
    if config.search_provider != "tavily":
        return

    try:
        # Fetch usage data (with caching to avoid too many requests)
        cache_key = "tavily_usage_cache"
        cache_time_key = "tavily_usage_cache_time"
        cache_duration = 300  # 5 minutes

        # Check if we need to fetch fresh data
        current_time = datetime.datetime.now()
        should_fetch = True

        if cache_time_key in st.session_state:
            last_fetch = st.session_state[cache_time_key]
            time_diff = (current_time - last_fetch).total_seconds()
            if time_diff < cache_duration and cache_key in st.session_state:
                should_fetch = False

        if should_fetch:
            usage = get_tavily_usage(config.tavily_api_key)
            st.session_state[cache_key] = usage
            st.session_state[cache_time_key] = current_time
        else:
            usage = st.session_state.get(cache_key)

        if usage:
            # Determine status based on usage percentage
            max_percentage = max(usage.key_percentage, usage.plan_percentage)
            status_color, status_text = _get_usage_status(max_percentage)

            # Display compact usage info
            with st.expander(
                f"{status_color} Tavily API: {status_text}", expanded=False
            ):
                # Key usage
                key_text = _format_usage_text(
                    usage.key_usage, usage.key_limit, usage.key_percentage
                )
                st.caption(f"**Key:** {key_text}")

                # Plan usage
                plan_text = _format_usage_text(
                    usage.plan_usage, usage.plan_limit, usage.plan_percentage
                )
                st.caption(f"**Monthly:** {plan_text}")

                # Link to settings
                st.caption("[View details in Settings →](settings#tavily-search-api)")

    except Exception as e:
        logger.debug(f"Failed to fetch Tavily usage for sidebar: {e}")
        # Silently fail - don't show error in sidebar


def extract_job_id_from_response(response: str) -> str | None:
    """Extract SLURM job ID from agent response text."""
    # Look for patterns like "Job ID: 12345678" or "job_id: 12345678"
    match = re.search(r"[Jj]ob\s*[Ii][Dd][:\s]+(\d+)", response)
    if match:
        return match.group(1)
    # Also look for standalone numbers that might be job IDs (8-10 digits)
    match = re.search(r"\b(\d{7,10})\b", response)
    if match:
        return match.group(1)
    return None


def get_orcreate_hpc_connection(host_alias: str | None = None):
    """Get or create a persistent HPC connection for job monitoring.

    This maintains a single SSH connection in session state to avoid
    reconnecting for every status check. Without connection reuse,
    each job status check would create a new SSH connection, leading
    to inefficient reconnections every ~12 seconds.

    Args:
        host_alias: Host alias from ~/.ssh/config. If not provided, uses HPC_HOST_ALIAS from .env

    Returns:
        HPCConnection instance (reused across multiple status checks)
    """
    from config import config  # noqa: PLC0415
    from src.tools.hpc import create_hpc_connection  # noqa: PLC0415

    # Use configured host alias if not provided
    if host_alias is None:
        host_alias = config.hpc_host_alias

    # Initialize connections dict if it doesn't exist
    if "hpc_connections" not in st.session_state:
        st.session_state.hpc_connections = {}

    # Create connection if it doesn't exist for this host
    if host_alias not in st.session_state.hpc_connections:
        logger.info(f"Creating persistent HPC connection for {host_alias}")
        # The session is passed, not left to set_current_session_id: the job
        # monitor calls this from a fragment, and a fragment rerun does not run
        # main(), so nothing is bound there.
        st.session_state.hpc_connections[host_alias] = create_hpc_connection(
            host_alias, session_id=st.session_state.get("session_id")
        )
    else:
        logger.debug(f"Reusing existing HPC connection for {host_alias}")

    return st.session_state.hpc_connections[host_alias]


# How HPCConnection.get_job_status words a failed check.
_JOB_STATUS_ERROR_PREFIX = "Error getting job status:"


def get_job_status_display(
    job_id: str, host_alias: str | None = None
) -> dict[str, Any]:
    """Get formatted job status for display."""
    from config import config  # noqa: PLC0415

    # Use configured host alias if not provided
    if host_alias is None:
        host_alias = config.hpc_host_alias

    try:
        # Use persistent connection instead of creating a new one each time
        hpc = get_orcreate_hpc_connection(host_alias)
        status_output = hpc.get_job_status(job_id)

        # The SSH connection returns a failed check as text rather than raising.
        # squeue's "Invalid job id" means SLURM has forgotten the job, so it is
        # finished. Any other error means the status is unknown: parsed as squeue
        # output it read as COMPLETED (one line) or as a state of "job" (two).
        if status_output.startswith(_JOB_STATUS_ERROR_PREFIX):
            if "invalid job id" in status_output.lower():
                status_output = f"Job {job_id} not found or completed"
            else:
                raise RuntimeError(  # noqa: TRY301 -- reported by the handler below
                    status_output.removeprefix(_JOB_STATUS_ERROR_PREFIX).strip()
                )

        # Parse status output to extract key info
        is_completed = False
        job_state = "UNKNOWN"

        if "not found" in status_output.lower() or "completed" in status_output.lower():
            is_completed = True
            job_state = "COMPLETED"
        else:
            # Parse squeue output
            lines = [
                line.strip()
                for line in status_output.strip().split("\n")
                if line.strip()
            ]
            if len(lines) <= 1:
                is_completed = True
                job_state = "COMPLETED"
            elif len(lines) > 1:
                # Extract state from output (typically 5th column)
                parts = lines[1].split()
                state_column_index = 4
                if len(parts) > state_column_index:
                    job_state = parts[state_column_index]

    except Exception as e:
        return {
            "job_id": job_id,
            "state": "ERROR",
            "is_completed": False,
            "error": str(e),
            "success": False,
        }
    else:
        return {
            "job_id": job_id,
            "state": job_state,
            "is_completed": is_completed,
            "raw_output": status_output,
            "success": True,
        }


def add_job_to_monitor(job_id: str, initial_state: str = "SUBMITTED") -> None:
    """Add a job to the monitoring list."""
    if "monitored_jobs" not in st.session_state:
        st.session_state.monitored_jobs = {}

    st.session_state.monitored_jobs[job_id] = {
        "job_id": job_id,
        "state": initial_state,
        "is_completed": False,
        "last_check": time.time(),
        "added_at": time.time(),
    }


def _display_compact_job_row(job_id: str, status: dict[str, Any]) -> None:
    """Display a single job row in compact format."""
    col1, col2, col3 = st.columns([2, 3, 1], vertical_alignment="center")
    with col1:
        st.code(job_id, language="text")
    with col2:
        st.badge(**job_state_badge(status))
    with col3:
        if st.button("🗑️", key=f"remove_compact_{job_id}", help="Remove"):
            del st.session_state.monitored_jobs[job_id]
            st.rerun()
    if not status["success"]:
        return

    # Update job info
    st.session_state.monitored_jobs[job_id]["state"] = status["state"]
    st.session_state.monitored_jobs[job_id]["is_completed"] = status["is_completed"]
    st.session_state.monitored_jobs[job_id]["last_check"] = time.time()

    # Show details in sub-expander
    with st.expander(f"Details for {job_id}", expanded=False):
        st.code(status["raw_output"], language="text")


def job_monitor_refresh_every(
    jobs: dict[str, dict[str, Any]], interval: int
) -> int | None:
    """Seconds between job-monitor refreshes, or None once every job is done.

    Each refresh asks the cluster about every job over SSH, so a finished
    monitor stops asking.
    """
    if any(not job.get("is_completed", False) for job in jobs.values()):
        return interval
    return None


def _job_monitor_body() -> None:
    """The monitor's contents; a fragment, so its timer reruns only this."""
    jobs = st.session_state.monitored_jobs
    if not jobs:
        return
    active_before = job_monitor_refresh_every(jobs, 1) is not None
    refresh_interval = st.session_state.get("job_monitor_refresh_interval", 60)

    with st.expander(f"🚀 SLURM Job Monitor ({len(jobs)} jobs)", expanded=False):
        local_time = time.strftime("%H:%M:%S", time.localtime())
        st.caption(
            f"*Auto-refreshing every {refresh_interval}s... (Last update: {local_time})*"
            if active_before
            else f"*All jobs finished. (Last update: {local_time})*"
        )
        for job_id in list(jobs):
            _display_compact_job_row(job_id, get_job_status_display(job_id))

    # The fragment keeps the timer it was started with until the whole page
    # reruns. When the last job finishes, rerun the page once so
    # render_job_monitor_compact restarts it without a timer.
    if active_before and job_monitor_refresh_every(jobs, 1) is None:
        st.rerun()


def render_job_monitor_compact() -> None:
    """Render compact job monitoring widget at bottom of chat.

    Refreshed by a fragment timer, so only the monitor reruns. It used to end
    the page with time.sleep(interval) and st.rerun(): while any job was
    active, the whole chat page -- history and whiteboard included -- stayed
    "running" and redrew itself every interval.
    """
    # Initialize monitoring state if not exists
    if "monitored_jobs" not in st.session_state:
        st.session_state.monitored_jobs = {}

    if not st.session_state.monitored_jobs:
        return

    refresh_interval = st.session_state.get("job_monitor_refresh_interval", 60)
    run_every = job_monitor_refresh_every(
        st.session_state.monitored_jobs, refresh_interval
    )
    st.fragment(_job_monitor_body, run_every=run_every)()


_MODEL_SELECTOR_KEY = "llm_model_selector"


def _on_model_change() -> None:
    """Switch to the model just picked, before the rerun draws the sidebar.

    In a callback rather than after the widget, so the expander header -- drawn
    above the dropdown -- already names the new model on that rerun.
    """
    chosen = st.session_state.get(_MODEL_SELECTOR_KEY)
    if chosen and select_model(chosen):
        st.toast(f"Model changed to {model_option_label(chosen)}")


def render_model_selector() -> str:
    """Render the per-session model selector and return the active model."""
    model_options = config.llm_model_options
    selected_model = get_selected_model()
    icon, where = describe_model(selected_model)
    waiting = st.session_state.get("waiting_for_confirmation", False)

    # The header names the model in use, so it stays readable collapsed. A
    # dropdown rather than a segmented control: model ids are long, and four of
    # them wrapped over three uneven rows in the sidebar.
    # A fixed key keeps it one widget while its label changes; otherwise every
    # model switch re-creates it, collapsed, hiding the line it just updated.
    with st.expander(
        f"Model · {model_option_label(selected_model)}", icon=icon, key="model_picker"
    ):
        if len(model_options) > 1:
            if st.session_state.get(_MODEL_SELECTOR_KEY) not in model_options:
                st.session_state[_MODEL_SELECTOR_KEY] = selected_model
            st.selectbox(
                "Model",
                options=model_options,
                format_func=model_option_label,
                key=_MODEL_SELECTOR_KEY,
                on_change=_on_model_change,
                disabled=waiting,
                label_visibility="collapsed",
            )
            if waiting:
                st.caption("Finish or cancel the pending action before changing model.")
        st.caption(f"{icon} {where}")

    return selected_model


# Sidebar chat titles longer than this are cut, to fit beside the pin and
# delete buttons.
_MAX_TITLE_LENGTH = 35
_TRUNCATED_TITLE_LENGTH = 32


# Each chat's sidebar menu, by action: the label it shows.
_CHAT_ACTIONS = {
    "pin": ":material/push_pin: Pin",
    "unpin": ":material/keep_off: Unpin",
    "rename": ":material/edit: Rename",
    "export": ":material/download: Export",
    "delete": ":material/delete: Delete",
}


def _render_chat_row(
    chat_id: str, chat_data: dict[str, Any], *, only_chat: bool
) -> None:
    """One chat in the sidebar list: its title, which opens it, and a menu."""
    title = chat_data["title"]
    is_active = chat_id == st.session_state.active_chat_id
    is_pinned = chat_data.get("pinned", False)

    # Truncate title if too long
    display_title = title
    if len(title) > _MAX_TITLE_LENGTH:
        display_title = f"{title[:_TRUNCATED_TITLE_LENGTH]}..."

    actions = ["unpin" if is_pinned else "pin", "rename", "export"]
    # The open chat, when it is the only one, has nothing to fall back to.
    if not (is_active and only_chat):
        actions.append("delete")

    # Columns, not a horizontal container: a fixed share keeps a long title on
    # its row, cut with an ellipsis, instead of pushing the menu below it.
    title_col, menu_col = st.columns([8, 1], gap="small", vertical_alignment="center")
    with title_col:
        # All chats show as buttons for consistent positioning
        button_clicked = st.button(
            display_title,
            key=f"chat_{chat_id}",
            width="stretch",
            type="secondary",
            disabled=False,  # Always clickable to allow navigation from other pages
        )
    with menu_col:
        action = st.menu_button(
            "",
            actions,
            # Not "chat_...": the browser tests find chat rows by st-key-chat_.
            key=f"menu_{chat_id}",
            format_func=lambda option: _CHAT_ACTIONS[option],
            type="tertiary",
            # No help tooltip: shown under the pointer, it covers the open menu.
        )

    # Switch chat if clicked and not active, or navigate if active but not on chat page
    if button_clicked:
        if not is_active:
            # Switching to a different chat
            switch_to_chat(chat_id)
            st.rerun()
        else:
            # Active chat clicked - just navigate to chat page.
            # Sync first so that clicking it retries a load that failed:
            # switch_to_chat is never reached for the active chat, so
            # without this a chat that failed to load would stay broken
            # for as long as it remained active. Syncing an already
            # loaded chat costs nothing.
            sync_active_chat_to_session()
            st.session_state._switch_to_chat_page = True
            st.rerun()

    if action in ("pin", "unpin"):
        toggle_pin_chat(chat_id)
        st.rerun()
    elif action == "rename":
        _rename_chat_dialog(chat_id)
    elif action == "export":
        _export_chat_dialog(chat_id)
    elif action == "delete":
        _delete_chat_dialog(chat_id)


@st.dialog("Rename chat", icon=":material/edit:")
def _rename_chat_dialog(chat_id: str) -> None:
    """Ask for a new name; a form, so Enter saves too."""
    current = st.session_state.chats.get(chat_id, {}).get("title", "")
    with st.form(f"rename_form_{chat_id}", border=False):
        name = st.text_input("Name", value=current, max_chars=80)
        if st.form_submit_button("Save", type="primary"):
            if name and name.strip():
                rename_chat(chat_id, name)
                st.rerun()
            st.warning("A chat needs a name.")


@st.dialog("Export chat", icon=":material/download:")
def _export_chat_dialog(chat_id: str) -> None:
    """Offer a chat's messages as JSON, Markdown or PDF."""
    chat = st.session_state.chats.get(chat_id, {})
    title = chat.get("title", "Chat")
    messages = chat_messages(chat_id)
    if not messages:
        st.info("This chat has no messages yet.")
        return
    count = len(messages)
    st.caption(f"{title} · {count} message{'' if count == 1 else 's'}")
    stem = file_stem(title)
    with st.container(horizontal=True):
        st.download_button(
            "JSON",
            to_json(messages),
            f"{stem}.json",
            mime="application/json",
            icon=":material/data_object:",
            on_click="ignore",
        )
        st.download_button(
            "Markdown",
            to_markdown(messages),
            f"{stem}.md",
            mime="text/markdown",
            icon=":material/description:",
            on_click="ignore",
        )
        # Built on click: a long chat with images takes a while to lay out.
        st.download_button(
            "PDF",
            lambda: to_pdf(messages, title, chat.get("created_at")),
            f"{stem}.pdf",
            mime="application/pdf",
            icon=":material/picture_as_pdf:",
            on_click="ignore",
        )
        # The part log, for analysing a study: only for a chat that has one.
        if cad_log_exists(chat_id):
            st.download_button(
                "CAD log",
                lambda: cad_log_csv(chat_id),
                f"{stem} CAD log.csv",
                mime="text/csv",
                icon=":material/table:",
                on_click="ignore",
                help="Every change to this chat's parts, one row each, as CSV",
            )


@st.dialog("Delete chat?", icon=":material/delete:")
def _delete_chat_dialog(chat_id: str) -> None:
    """Confirm before deleting: it removes the chat's messages for good."""
    title = st.session_state.chats.get(chat_id, {}).get("title", "This chat")
    st.markdown(f"**{title}** and all its messages will be deleted.")
    st.caption("This can't be undone.")
    with st.container(horizontal=True, horizontal_alignment="right"):
        if st.button("Cancel", key=f"cancel_delete_{chat_id}"):
            st.rerun()
        if st.button("Delete", key=f"confirm_delete_{chat_id}", type="primary"):
            delete_chat(chat_id)
            st.rerun()


@st.fragment
def _render_chat_list() -> None:
    """The sidebar's searchable, date-grouped chat list.

    A fragment so live search reruns only the list: with the whole page
    rerunning on every typing pause, the chat history and whiteboard would
    redraw as you type. Opening, pinning or deleting a chat still reruns the
    page, since those buttons call st.rerun(), whose scope is the app.
    """
    # Filter chats to only show those with at least 1 message OR the active chat
    # (so that newly created empty chats are visible). The predicate works from
    # metadata alone, so listing a conversation never requires loading it.
    chats_with_messages = {
        chat_id: chat_data
        for chat_id, chat_data in st.session_state.chats.items()
        if chat_is_listable(chat_id, chat_data, st.session_state.active_chat_id)
    }

    # Search and date groups, so chats can be told apart even when titles
    # repeat (a title is the first words of a chat's first message).
    query = ""
    if chats_with_messages:
        query = st.text_input(
            "Search chats",
            # Not "chat_...": the browser tests find chat rows by st-key-chat_.
            key="sidebar_search",
            placeholder="Search chats",
            icon=":material/search:",
            label_visibility="collapsed",
            # Filters while typing, after a short pause. That reruns only this
            # fragment, not the page beside it.
            live=True,
        )
    groups = group_chats(
        list(chats_with_messages.items()), query, datetime.datetime.now()
    )
    only_chat = len(chats_with_messages) == 1
    for label, items in groups:
        st.caption(label)
        for chat_id, chat_data in items:
            _render_chat_row(chat_id, chat_data, only_chat=only_chat)
    if query and not groups:
        st.caption(f"No chats match “{query}”.")

    # Show empty state if no chats
    if not chats_with_messages:
        st.info("No conversations yet. Click '+ New Chat' to start!")


def render_sidebar() -> None:
    """Render the sidebar with chat management controls."""
    # New Chat button at the top
    if st.button(
        "+ New Chat",
        key="new_chat_btn",
        width="stretch",
        type="primary",
        shortcut="Ctrl+K",
    ):
        # Save current chat before creating new one
        save_active_chat_to_storage()
        # Create new chat without auto-generated name (will be generated from first message)
        create_new_chat()
        # Navigate to chat page
        st.session_state._switch_to_chat_page = True
        # The new chat is now active and will show empty message list
        st.rerun()

    # Warning message about API usage and data privacy
    st.warning(
        "Don't share personal data. Limit use - API key usage applies.", icon="⚠️"
    )

    # Paid-provider usage is shown only when Tavily is explicitly selected.
    render_tavily_usage_widget()

    # The choice is session-scoped; the agent is rebuilt lazily on next send.
    render_model_selector()

    st.markdown("---")

    _render_chat_list()


def main() -> None:
    """Main Streamlit application."""
    # Use emoji as page icon (more reliable than loading image files)
    # Image icons can cause MediaFileStorageError on reruns
    page_icon = "🤖"

    # Page configuration
    st.set_page_config(
        page_title="EngiAI - Engineering Design Chatbot",
        page_icon=page_icon,
        layout="wide",
        initial_sidebar_state="expanded",  # Show sidebar for chat management
    )

    # Initialize Weave tracing for LLM calls and benchmarking (only once per session)
    if "weave_initialized" not in st.session_state:
        if config.use_weave_chatbot:
            init_weave()
        st.session_state.weave_initialized = True

    # Custom CSS for the sidebar. Every rule here must match something:
    # Streamlit renames its DOM between releases, and rules aimed at the old
    # names stop working without an error (tests/e2e checks this on each run).
    st.markdown(
        """
        <style>
        /* Lock the sidebar width while it is expanded. Streamlit opens it at
           300px too, but lets it be dragged anywhere from 200 to 600px. */
        [data-testid="stSidebar"][data-collapsed="false"] {
            min-width: 300px;
            max-width: 300px;
        }
        /* Chat list rows: flat, left-aligned title buttons. */
        [data-testid="stSidebar"] button[kind="secondary"] {
            text-align: left !important;
            border: none !important;
            background: transparent !important;
            padding: 0.25rem 0rem !important;
            font-size: 0.9rem !important;
            font-weight: normal !important;
            box-shadow: none !important;
            justify-content: flex-start !important;
            margin: 0 !important;
        }
        [data-testid="stSidebar"] button[kind="secondary"] p {
            margin: 0 !important;
            padding: 0 !important;
            text-align: left !important;
            width: 100% !important;
        }
        [data-testid="stSidebar"] button[kind="secondary"] div {
            text-align: left !important;
            justify-content: flex-start !important;
        }
        [data-testid="stSidebar"] button[kind="secondary"]:hover:not(:disabled) {
            background: rgba(128, 128, 128, 0.1) !important;
        }
        /* Tighter spacing between sidebar blocks. */
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] > div {
            gap: 0rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Every page needs the database. If it cannot be opened, say so and stop
    # before any page renders: reloading tries again once it is up.
    try:
        get_db()
    except DatabaseUnavailableError as e:
        st.error(str(e), icon=":material/database_off:")
        st.stop()

    # Initialize session state
    initialize_session_state()

    # Confirmations queued by a handler that reran straight after.
    show_flashed()

    # Warn if the configured LLM provider needs a key and none is set.
    # Keyless providers (e.g. Ollama) don't trigger this warning.
    _active_model = get_selected_model()
    _provider = _active_model.split(":", 1)[0].lower() if ":" in _active_model else ""
    if (
        _provider in {"openai", "google_genai", "google", "anthropic"}
        and not is_api_key_configured(config.openai_api_key)
        and not is_api_key_configured(config.google_api_key)
    ):
        st.warning(
            "**No LLM provider key found.** "
            f"The selected model `{_active_model}` requires an API key. "
            "Please set `OPENAI_API_KEY` or `GOOGLE_API_KEY` in your `.env` file. "
            "The chatbot will not work until at least one is configured.",
            icon="⚠️",
        )

    # Warn only when Tavily was explicitly selected without a usable key.
    _skip_search = os.getenv("SKIP_SEARCH", "false").lower() == "true"
    if (
        config.search_provider == "tavily"
        and not is_api_key_configured(config.tavily_api_key)
        and not _skip_search
    ):
        st.warning(
            "**`SEARCH_PROVIDER=tavily`, but `TAVILY_API_KEY` is not set.** "
            "Web search functionality will be unavailable.",
            icon="⚠️",
        )

    # Define navigation pages
    home_page = st.Page(
        home.render,
        title="Home",
        icon=":material/home:",
        url_path="",
        default=True,
    )
    # Streamlit serves the default page at "/" only, so a typed or bookmarked
    # "/home" opened a "Page not found" dialog. This hidden page answers it by
    # switching to Home, which also sets the address back to "/". Home's own
    # url_path is "" above because a default page still reserves its pathname.
    home_alias = st.Page(
        lambda: st.switch_page(home_page),
        title="Home",
        url_path="home",
        visibility="hidden",
    )
    chat_page = st.Page(
        chat.render,
        title="Chat",
        icon=":material/chat:",
        url_path="chat",
    )
    wandb_page = st.Page(
        wandb_report.render,
        title="W&B Report",
        icon=":material/analytics:",
        url_path="wandb-report",
    )
    settings_page = st.Page(
        settings.render,
        title="Settings",
        icon=":material/settings:",
        url_path="settings",
    )

    pages = [home_page, chat_page, wandb_page, settings_page, home_alias]

    # Check if we need to switch to chat page
    if st.session_state.get("_switch_to_chat_page", False):
        st.session_state._switch_to_chat_page = False
        # Navigate to chat page
        st.switch_page(chat_page)

    # Create navigation
    page = st.navigation(pages)

    # Sidebar
    with st.sidebar:
        render_sidebar()

    # Run the selected page
    page.run()


if __name__ == "__main__":
    main()
