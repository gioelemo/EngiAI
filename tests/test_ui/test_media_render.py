"""Rendering the files an answer mentions: images, 3D models, SLURM scripts and logs.

``test_media_display.py`` covers finding them in the text; this covers showing
them. ``st`` and the STL viewer are mocks; the files are real temporary ones,
so reading, saving and auto-saving them are exercised for real.
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import pytest
from PIL import Image

from src.ui import media_display
from tests.test_ui.conftest import make_st

_LOOK = {
    "stl_color": "#4f8bf9",
    "stl_material": "material",
    "stl_auto_rotate": True,
    "stl_height": 400,
    "stl_opacity": 1.0,
    "stl_shininess": 100,
}


@pytest.fixture
def st(monkeypatch, tmp_path):
    st = make_st(media_save_dir=str(tmp_path / "saved"), media_auto_save=False, **_LOOK)
    st.columns.side_effect = lambda n, **_: [
        MagicMock() for _ in range(n if isinstance(n, int) else len(n))
    ]
    st.button.return_value = False
    monkeypatch.setattr(media_display, "st", st)
    return st


def _shown(st, level):
    return [c.args[0] for c in getattr(st, level).call_args_list]


# --- STEP files -------------------------------------------------------------------------


@pytest.mark.unit
def test_a_step_file_is_offered_for_download_with_its_size(st, tmp_path):
    path = tmp_path / "beam.step"
    path.write_bytes(b"x" * 2048)

    media_display.display_step(path, "msg")

    assert "`beam.step`" in st.markdown.call_args.args[0]
    assert st.caption.call_args.args[0].startswith("2 kB")
    assert st.download_button.call_args.kwargs["mime"] == "model/step"


@pytest.mark.unit
def test_a_missing_step_file_from_an_old_session_is_skipped(st, tmp_path):
    media_display.display_step(tmp_path / "gone.step", "msg")

    st.markdown.assert_not_called()
    st.download_button.assert_not_called()


# --- Download, save, auto-save ----------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "mime"),
    [
        ("plot.png", "image/png"),
        ("photo.JPG", "image/jpeg"),
        ("beam.stl", "application/sla"),
        ("beam.step", "model/step"),
        ("beam.STP", "model/step"),
        ("train.slurm", "text/plain"),
        ("design.npy", "application/octet-stream"),
    ],
)
def test_the_download_carries_the_file_and_its_type(st, tmp_path, name, mime):
    path = tmp_path / name
    path.write_bytes(b"payload")

    media_display.render_download_save_controls(path, "msg")

    kwargs = st.download_button.call_args.kwargs
    assert (kwargs["data"], kwargs["file_name"], kwargs["mime"]) == (
        b"payload",
        name,
        mime,
    )


@pytest.mark.unit
def test_save_copies_the_file_to_the_save_folder(st, tmp_path):
    path = tmp_path / "beam.stl"
    path.write_bytes(b"solid")
    st.button.return_value = True

    media_display.render_download_save_controls(path, "msg")

    saved = tmp_path / "saved" / "beam.stl"
    assert saved.read_bytes() == b"solid"
    assert _shown(st, "success") == [f"✅ Saved to {saved}"]


@pytest.mark.unit
def test_a_failed_save_is_reported(st, tmp_path, monkeypatch):
    path = tmp_path / "beam.stl"
    path.write_bytes(b"solid")
    st.button.return_value = True
    monkeypatch.setattr(media_display, "save_file_to_server", lambda *_a: False)

    media_display.render_download_save_controls(path, "msg")
    assert _shown(st, "error") == ["❌ Could not save beam.stl"]


@pytest.mark.unit
def test_auto_save_copies_only_when_switched_on(st, tmp_path):
    path = tmp_path / "plot.png"
    path.write_bytes(b"png")

    media_display.auto_save_if_enabled(path)
    assert not (tmp_path / "saved").exists()

    st.session_state.media_auto_save = True
    media_display.auto_save_if_enabled(path)
    assert (tmp_path / "saved" / "plot.png").read_bytes() == b"png"


@pytest.mark.unit
def test_a_failed_auto_save_is_logged(st, tmp_path, monkeypatch, caplog):
    """Auto-save has no UI of its own, so the log is the only trace."""
    st.session_state.media_auto_save = True
    monkeypatch.setattr(media_display, "save_file_to_server", lambda *_a: False)

    with caplog.at_level(logging.WARNING):
        media_display.auto_save_if_enabled(tmp_path / "plot.png")
    assert "Auto-save failed for" in caplog.text


# --- Images ---------------------------------------------------------------------------------


@pytest.mark.unit
def test_an_image_is_shown_with_its_controls(st, tmp_path):
    path = tmp_path / "topology.png"
    Image.new("L", (4, 2)).save(path)

    media_display.display_image(path, "msg")

    assert st.image.call_args.kwargs["caption"] == "topology.png"
    st.download_button.assert_called_once()


@pytest.mark.unit
def test_a_missing_image_from_an_old_session_is_skipped(st, tmp_path):
    media_display.display_image(tmp_path / "gone.png", "msg")
    st.image.assert_not_called()
    st.warning.assert_not_called()


@pytest.mark.unit
def test_an_unreadable_image_warns(st, tmp_path):
    path = tmp_path / "broken.png"
    path.write_bytes(b"not a png")

    media_display.display_image(path, "msg")
    assert _shown(st, "warning")[0].startswith("Could not display image broken.png:")


# --- 3D models ------------------------------------------------------------------------------


@pytest.mark.unit
def test_a_model_is_drawn_with_the_saved_look(st, tmp_path, monkeypatch):
    viewer = MagicMock()
    view_controls = MagicMock()
    monkeypatch.setattr(media_display, "stl_from_file", viewer)
    monkeypatch.setattr(media_display, "render_view_controls", view_controls)
    path = tmp_path / "beam.stl"
    path.write_bytes(b"solid beam")

    media_display.display_stl(path, 0, "msg")

    kwargs = viewer.call_args.kwargs
    assert kwargs["file_path"] == str(path)
    assert {k: kwargs[k.removeprefix("stl_")] for k in _LOOK} == _LOOK
    view_controls.assert_called_once()  # the View popover beside the model
    st.download_button.assert_called_once()


@pytest.mark.unit
def test_a_viewer_failure_warns_without_breaking_the_answer(st, tmp_path, monkeypatch):
    monkeypatch.setattr(
        media_display, "stl_from_file", MagicMock(side_effect=ValueError("bad mesh"))
    )
    monkeypatch.setattr(media_display, "render_view_controls", MagicMock())
    path = tmp_path / "beam.stl"
    path.write_bytes(b"x")

    media_display.display_stl(path, 0, "msg")
    assert _shown(st, "warning") == ["Could not display 3D model beam.stl: bad mesh"]


@pytest.mark.unit
@pytest.mark.usefixtures("st")
def test_a_missing_model_is_skipped(tmp_path, monkeypatch):
    viewer = MagicMock()
    monkeypatch.setattr(media_display, "stl_from_file", viewer)
    media_display.display_stl(tmp_path / "gone.stl", 0, "msg")
    viewer.assert_not_called()


# --- Logs and SLURM scripts --------------------------------------------------------------------


@pytest.mark.unit
def test_an_error_log_is_labelled_and_shown_whole_when_short(st, tmp_path):
    path = tmp_path / "engiopt_train_42.err"
    path.write_text("Traceback\nRuntimeError: CUDA OOM\n")

    media_display.display_log_file(path, "msg")

    assert st.expander.call_args.args[0] == "❌ **Error Log: engiopt_train_42.err**"
    assert st.code.call_args.args[0].startswith("Traceback")
    assert st.download_button.call_args.kwargs["data"].endswith("CUDA OOM\n")


@pytest.mark.unit
def test_a_long_log_previews_100_lines_until_asked_for_more(st, tmp_path):
    path = tmp_path / "engiopt_train_42.out"
    path.write_text("\n".join(f"epoch {i}" for i in range(250)))

    media_display.display_log_file(path, "msg")
    assert "first 100 lines of 250" in st.caption.call_args.args[0]
    assert st.code.call_args.args[0].count("\n") == 99  # the preview only

    st.button.return_value = True  # "Show full content"
    media_display.display_log_file(path, "msg")
    assert st.code.call_args.args[0].count("\n") == 249


@pytest.mark.unit
@pytest.mark.parametrize(
    ("make", "level", "phrase"),
    [
        (lambda p: p.write_text("  \n"), "info", "Log file is empty"),
        (lambda _p: None, "info", "Log file not found: engiopt_x.out"),
    ],
    ids=["empty", "missing"],
)
def test_empty_and_missing_logs_say_so(st, tmp_path, make, level, phrase):
    path = tmp_path / "engiopt_x.out"
    make(path)

    media_display.display_log_file(path, "msg")
    assert phrase in _shown(st, level)


@pytest.mark.unit
def test_an_unreadable_log_warns(st, tmp_path):
    path = tmp_path / "engiopt_x.out"
    path.mkdir()  # a directory where a file was expected: reading it fails

    media_display.display_log_file(path, "msg")
    assert _shown(st, "warning")[0].startswith(
        "Could not display log file engiopt_x.out:"
    )


@pytest.mark.unit
def test_a_slurm_script_is_shown_as_bash_with_its_controls(st, tmp_path):
    path = tmp_path / "train.slurm"
    path.write_text("#!/bin/bash\n#SBATCH --gpus=1\n")

    media_display.display_slurm_file(path, "msg")

    assert st.markdown.call_args.args[0] == "### 📋 SLURM Script: `train.slurm`"
    assert st.code.call_args.kwargs == {"language": "bash"}
    st.download_button.assert_called_once()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "show"),
    [
        ("plot.png", lambda p: media_display.display_image(p, "msg")),
        ("train.slurm", lambda p: media_display.display_slurm_file(p, "msg")),
        ("engiopt_t_7.err", lambda p: media_display.display_log_file(p, "msg")),
    ],
)
def test_each_shown_file_is_auto_saved_once(st, tmp_path, monkeypatch, name, show):
    """SLURM scripts were saved twice per rerun: once by the controls, once more."""
    path = tmp_path / name
    if name.endswith(".png"):
        Image.new("RGB", (2, 2)).save(path)
    else:
        path.write_text("line\n")
    st.session_state.media_auto_save = True
    saved: list[str] = []
    monkeypatch.setattr(
        media_display,
        "save_file_to_server",
        lambda file_path, _dir: saved.append(file_path.name) or True,
    )

    show(path)

    assert saved == [name]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("make", "phrase"),
    [
        (lambda p: p.write_text(""), "SLURM script is empty"),
        (lambda _p: None, "SLURM script not found: train.slurm"),
    ],
    ids=["empty", "missing"],
)
def test_empty_and_missing_slurm_scripts_say_so(st, tmp_path, make, phrase):
    path = tmp_path / "train.slurm"
    make(path)

    media_display.display_slurm_file(path, "msg")
    assert phrase in _shown(st, "info")


@pytest.mark.unit
def test_an_unreadable_slurm_script_warns(st, tmp_path):
    path = tmp_path / "train.slurm"
    path.mkdir()

    media_display.display_slurm_file(path, "msg")
    assert _shown(st, "warning")[0].startswith(
        "Could not display SLURM script train.slurm:"
    )


# --- Everything an answer mentions --------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.usefixtures("st")
def test_an_answer_shows_each_kind_of_file_it_mentions(tmp_path, monkeypatch):
    """Tools report files as outputs/<name>, found relative to the project root."""
    monkeypatch.setattr(media_display, "project_root", tmp_path)
    calls: list[tuple[str, str]] = []
    for kind in ("image", "stl", "step", "slurm_file", "log_file"):
        monkeypatch.setattr(
            media_display,
            f"display_{kind}",
            lambda *a, kind=kind, **k: calls.append(
                (kind, k.get("button_key_prefix", a[-1]))
            ),
        )
    names = ("plot.png", "beam.stl", "beam.step", "train.slurm", "engiopt_t_7.err")
    (tmp_path / "outputs").mkdir()
    for name in names:
        (tmp_path / "outputs" / name).write_text("x")

    media_display.display_response_media(" and ".join(f"outputs/{n}" for n in names))

    assert calls == [
        ("image", "resp_img"),
        ("stl", "resp_stl"),
        ("step", "resp_step"),
        ("slurm_file", "resp_slurm"),
        ("log_file", "resp_log"),
    ]
