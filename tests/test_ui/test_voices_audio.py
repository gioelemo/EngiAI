"""
Tests for the pure audio helpers in src/ui/voices.py.

Gemini returns headerless PCM and a mime type whose exact spelling varies by
model, and every provider rejects over-long input outright, so these three
helpers carry the logic that keeps voice output playable and requests legal.
"""

import io
import wave

import pytest

from src.ui.voices import (
    GOOGLE_TTS_SAMPLE_RATE,
    GOOGLE_TTS_SAMPLE_WIDTH,
    parse_pcm_mime,
    pcm_to_wav,
    truncate_for_tts,
)

# 100 frames of 16-bit mono silence.
PCM = b"\x00\x01" * 100


def _read_back(wav_bytes: bytes) -> wave.Wave_read:
    return wave.open(io.BytesIO(wav_bytes), "rb")


# --- pcm_to_wav ---


@pytest.mark.unit
def test_pcm_to_wav_emits_a_riff_wave_header():
    out = pcm_to_wav(PCM)
    assert out[:4] == b"RIFF"
    assert out[8:12] == b"WAVE"


@pytest.mark.unit
def test_pcm_to_wav_round_trips_through_the_wave_module():
    with _read_back(pcm_to_wav(PCM)) as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == GOOGLE_TTS_SAMPLE_RATE
        assert wav.getnframes() == len(PCM) // 2


@pytest.mark.unit
def test_pcm_to_wav_preserves_the_payload():
    with _read_back(pcm_to_wav(PCM)) as wav:
        assert wav.readframes(wav.getnframes()) == PCM


@pytest.mark.unit
def test_pcm_to_wav_honours_a_non_default_rate():
    with _read_back(pcm_to_wav(PCM, sample_rate=16000)) as wav:
        assert wav.getframerate() == 16000


@pytest.mark.unit
def test_pcm_to_wav_drops_a_trailing_partial_frame():
    """A half frame makes the declared frame count disagree with the data chunk."""
    with _read_back(pcm_to_wav(PCM + b"\x00")) as wav:
        assert wav.getnframes() == len(PCM) // 2
        assert len(wav.readframes(wav.getnframes())) == len(PCM)


@pytest.mark.unit
def test_pcm_to_wav_handles_empty_input():
    with _read_back(pcm_to_wav(b"")) as wav:
        assert wav.getnframes() == 0


# --- parse_pcm_mime ---


@pytest.mark.unit
@pytest.mark.parametrize(
    "mime",
    [
        # gemini-2.5-pro-preview-tts spells it this way ...
        "audio/L16;codec=pcm;rate=24000",
        # ... and gemini-3.1-flash-tts-preview this way. Both are real.
        "audio/l16; rate=24000; channels=1",
        "AUDIO/L16; CODEC=pcm; RATE=24000",
    ],
)
def test_parse_pcm_mime_handles_every_observed_spelling(mime):
    assert parse_pcm_mime(mime) == (24000, 2)


@pytest.mark.unit
def test_parse_pcm_mime_reads_a_non_default_rate():
    assert parse_pcm_mime("audio/L16;codec=pcm;rate=16000") == (16000, 2)


@pytest.mark.unit
def test_parse_pcm_mime_reads_a_non_default_bit_depth():
    assert parse_pcm_mime("audio/L24;codec=pcm;rate=48000") == (48000, 3)


@pytest.mark.unit
@pytest.mark.parametrize(
    "mime", ["", "audio/mpeg", "audio/L16;rate=abc", "audio/Lxx", "nonsense"]
)
def test_parse_pcm_mime_falls_back_on_garbage(mime):
    assert parse_pcm_mime(mime) == (GOOGLE_TTS_SAMPLE_RATE, GOOGLE_TTS_SAMPLE_WIDTH)


# --- truncate_for_tts ---


@pytest.mark.unit
def test_truncate_leaves_short_text_alone():
    assert truncate_for_tts("Short enough.", 100) == ("Short enough.", False)


@pytest.mark.unit
def test_truncate_cuts_at_a_sentence_boundary():
    text = "First sentence. Second sentence. " + "x" * 200
    spoken, truncated = truncate_for_tts(text, 40)
    assert truncated
    assert spoken == "First sentence. Second sentence."


@pytest.mark.unit
def test_truncate_cuts_at_whitespace_without_a_sentence_end():
    text = "word " * 50
    spoken, truncated = truncate_for_tts(text, 42)
    assert truncated
    assert not spoken.endswith("wor")


@pytest.mark.unit
@pytest.mark.parametrize("limit", [10, 47, 100, 4096])
def test_truncate_never_exceeds_the_limit(limit):
    text = "A reasonably long sentence about beams. " * 200
    spoken, _ = truncate_for_tts(text, limit)
    assert len(spoken) <= limit


@pytest.mark.unit
def test_truncate_keeps_the_sentence_cut_when_the_space_cut_is_worse():
    """A long unspaced tail must not drag the cut below the sentence boundary.

    The word-boundary fallback used to replace the sentence cut outright, so a
    reply ending in a table, URL or base64 blob was truncated far harder than
    the budget required.
    """
    text = "Done. " + "x" * 400
    spoken, truncated = truncate_for_tts(text, 100)

    assert truncated
    assert spoken == "Done."


@pytest.mark.unit
def test_truncate_still_prefers_a_later_word_boundary():
    """When the space cut is genuinely later, it should still win."""
    text = "Tiny. " + "word " * 40
    spoken, _ = truncate_for_tts(text, 60)

    assert len(spoken) > len("Tiny.")
    assert not spoken.endswith("wor")


@pytest.mark.unit
def test_truncate_handles_text_with_no_spaces_at_all():
    spoken, truncated = truncate_for_tts("x" * 100, 10)
    assert truncated
    assert len(spoken) == 10
