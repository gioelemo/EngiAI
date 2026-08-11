"""Tests for canvas bridge (process_canvas_export)."""

import base64

import pytest

from src.ui.canvas_bridge import (
    InvalidCanvasDataError,
    normalize_component_value,
    process_canvas_export,
)

# Minimal valid 1x1 red PNG (67 bytes)
_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
    b"\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00"
    b"\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00"
    b"\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
)
_B64_DATA = "data:image/png;base64," + base64.b64encode(_TINY_PNG).decode()


@pytest.mark.unit
def test_process_canvas_export_valid():
    """Valid base64 PNG returns dict with text and files."""
    result = process_canvas_export(_B64_DATA)
    assert "text" in result
    assert "files" in result
    assert len(result["files"]) == 1
    assert result["text"] == "Here's my whiteboard drawing:"


@pytest.mark.unit
def test_process_canvas_export_custom_message():
    """Custom message overrides default text."""
    result = process_canvas_export(_B64_DATA, custom_message="Look at this")
    assert result["text"] == "Look at this"


@pytest.mark.unit
def test_process_canvas_export_mock_file_methods():
    """MockUploadedFile exposes read, seek, getvalue, name, type, size."""
    result = process_canvas_export(_B64_DATA)
    mock_file = result["files"][0]

    assert mock_file.name.endswith(".png")
    assert mock_file.type == "image/png"
    assert mock_file.size == len(_TINY_PNG)

    data = mock_file.read()
    assert data == _TINY_PNG

    mock_file.seek(0)
    assert mock_file.getvalue() == _TINY_PNG


@pytest.mark.unit
def test_process_canvas_export_empty_data():
    with pytest.raises(InvalidCanvasDataError):
        process_canvas_export("")


@pytest.mark.unit
def test_process_canvas_export_no_comma():
    with pytest.raises(InvalidCanvasDataError):
        process_canvas_export("baddata_no_comma")


# --------------------------------------------------------------------------
# component 0.2.0 return shape
# --------------------------------------------------------------------------

_V2 = {"png": _B64_DATA, "elements": "[]", "exported_at": "2026-08-11T00:00:00Z"}


@pytest.mark.unit
def test_process_canvas_export_accepts_the_dict_shape():
    result = process_canvas_export(_V2)
    assert result["files"][0].getvalue() == _TINY_PNG


@pytest.mark.unit
def test_process_canvas_export_still_accepts_a_bare_string():
    """0.1.x shape. A stale wheel must not crash the chat page mid-render."""
    assert process_canvas_export(_B64_DATA)["files"][0].getvalue() == _TINY_PNG


@pytest.mark.unit
def test_an_empty_canvas_export_is_rejected():
    """0.2.0 reports an empty canvas as png=None rather than returning None.

    Without this, the PNG-less dict would be truthy, reach the chat pipeline,
    and fail somewhere less obvious.
    """
    with pytest.raises(InvalidCanvasDataError):
        process_canvas_export({"png": None, "elements": "[]", "exported_at": "x"})


@pytest.mark.unit
def test_normalize_passes_through_the_new_shape():
    assert normalize_component_value(_V2) == _V2


@pytest.mark.unit
def test_normalize_upgrades_the_legacy_string():
    assert normalize_component_value(_B64_DATA) == {
        "png": _B64_DATA,
        "elements": "[]",
        "exported_at": None,
    }


@pytest.mark.unit
def test_normalize_treats_an_empty_legacy_string_as_no_image():
    normalized = normalize_component_value("")
    assert normalized is not None
    assert normalized["png"] is None


@pytest.mark.unit
def test_normalize_passes_none_through():
    """The component returns None until an export is triggered."""
    assert normalize_component_value(None) is None


@pytest.mark.unit
def test_normalize_fills_in_missing_keys():
    """A partial payload must not KeyError somewhere downstream."""
    assert normalize_component_value({"png": _B64_DATA}) == {
        "png": _B64_DATA,
        "elements": "[]",
        "exported_at": None,
    }


@pytest.mark.unit
def test_normalize_rejects_an_unusable_type():
    with pytest.raises(InvalidCanvasDataError):
        normalize_component_value(42)
