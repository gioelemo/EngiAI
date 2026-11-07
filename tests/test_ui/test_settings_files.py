"""Settings' file management: clearing the output and artifact folders, and the
Prusa tokens.

These delete files, so they run against real temporary folders and check what
is actually left on disk; only ``st`` is a mock. The clear buttons ask for a
second click before deleting anything, and the folder clear must never reach
outside the folder it was given.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.ui import settings
from tests.test_ui.conftest import make_st


class _StreamlitRerunError(BaseException):
    """Stands in for Streamlit's RerunException, which is not an Exception."""


def _st(**session):
    st = make_st(**session)
    st.rerun.side_effect = _StreamlitRerunError
    st.columns.side_effect = lambda n, **_: [
        MagicMock() for _ in range(n if isinstance(n, int) else len(n))
    ]
    return st


@pytest.fixture(autouse=True)
def flashed(monkeypatch):
    """What the handlers queued to show after their rerun (``src/ui/notices.py``)."""
    messages: list[str] = []
    monkeypatch.setattr(
        settings, "flash", lambda message, **_: messages.append(message)
    )
    return messages


def _clicks(st, *labels: str) -> None:
    """Make st.button return True only for the given labels."""
    st.button.side_effect = lambda label, *_a, **_k: label in labels


def _tree(root: Path) -> None:
    (root / "plots" / "nested").mkdir(parents=True)
    (root / "a.stl").write_text("x")
    (root / "plots" / "b.png").write_text("x")
    (root / "plots" / "nested" / "c.npy").write_text("x")


# --- _delete_output_folder_contents -------------------------------------------------


@pytest.mark.unit
def test_clearing_deletes_every_file_and_the_emptied_folders(tmp_path):
    out = tmp_path / "outputs"
    _tree(out)

    assert settings._delete_output_folder_contents(out) == 3
    assert out.is_dir() and list(out.iterdir()) == []  # the folder itself stays


@pytest.mark.unit
def test_clearing_a_folder_that_does_not_exist_deletes_nothing(tmp_path):
    assert settings._delete_output_folder_contents(tmp_path / "missing") == 0


@pytest.mark.unit
def test_clearing_never_follows_a_link_out_of_the_folder(tmp_path):
    """A symlinked directory inside outputs/ must not have its target emptied."""
    outside = tmp_path / "papers"
    outside.mkdir()
    (outside / "keep.pdf").write_text("x")
    out = tmp_path / "outputs"
    out.mkdir()
    (out / "a.stl").write_text("x")
    (out / "papers_link").symlink_to(outside, target_is_directory=True)

    settings._delete_output_folder_contents(out)

    assert (outside / "keep.pdf").exists()
    assert not (out / "a.stl").exists()


# --- The output folder's two-step clear -------------------------------------------------


@pytest.mark.unit
def test_clearing_an_empty_folder_only_warns():
    st = _st(confirm_clear_output_card=False)
    _clicks(st, "🗑️ Clear Output Folder")
    with patch.object(settings, "st", st):
        settings._render_clear_button(0)

    assert "empty" in st.warning.call_args.args[0]
    assert st.session_state.confirm_clear_output_card is False


@pytest.mark.unit
def test_the_first_click_only_asks_for_confirmation():
    st = _st(confirm_clear_output_card=False)
    _clicks(st, "🗑️ Clear Output Folder")
    with patch.object(settings, "st", st), pytest.raises(_StreamlitRerunError):
        settings._render_clear_button(3)

    assert st.session_state.confirm_clear_output_card is True


@pytest.mark.unit
def test_confirming_deletes_and_closes_the_prompt(tmp_path, flashed):
    out = tmp_path / "outputs"
    _tree(out)
    st = _st(confirm_clear_output_card=True)
    _clicks(st, "✅ Yes")
    with patch.object(settings, "st", st), pytest.raises(_StreamlitRerunError):
        settings._render_confirmation_dialog(out, 3)

    assert list(out.iterdir()) == []
    assert st.session_state.confirm_clear_output_card is False
    assert flashed == ["Deleted 3 file(s)!"]


@pytest.mark.unit
def test_declining_deletes_nothing(tmp_path):
    out = tmp_path / "outputs"
    _tree(out)
    st = _st(confirm_clear_output_card=True)
    _clicks(st, "❌ No")
    with patch.object(settings, "st", st), pytest.raises(_StreamlitRerunError):
        settings._render_confirmation_dialog(out, 3)

    assert (out / "a.stl").exists()
    assert st.session_state.confirm_clear_output_card is False


@pytest.mark.unit
def test_a_failed_clear_is_reported_and_closes_the_prompt(
    tmp_path, monkeypatch, flashed
):
    def _denied(_path):
        raise PermissionError("read-only volume")

    monkeypatch.setattr(settings, "_delete_output_folder_contents", _denied)
    st = _st(confirm_clear_output_card=True)
    with patch.object(settings, "st", st), pytest.raises(_StreamlitRerunError):
        settings._handle_folder_deletion(tmp_path)

    assert flashed == ["Error: read-only volume"]
    assert st.session_state.confirm_clear_output_card is False


# --- The artifact folder, which renders its own two-step clear ------------------------


def _artifacts(monkeypatch, tmp_path, n_files=2):
    monkeypatch.setattr(settings, "project_root", tmp_path)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    for i in range(n_files):
        (artifacts / f"model_{i}.pth").write_text("x")
    return artifacts


@pytest.mark.unit
def test_artifacts_ask_before_they_are_deleted(monkeypatch, tmp_path):
    artifacts = _artifacts(monkeypatch, tmp_path)
    st = _st()
    _clicks(st, "🗑️ Clear Artifact Folder")
    with patch.object(settings, "st", st), pytest.raises(_StreamlitRerunError):
        settings._render_artifact_folder_clear()

    assert st.session_state.confirm_clear_artifact_card is True
    assert len(list(artifacts.iterdir())) == 2


@pytest.mark.unit
def test_confirmed_artifacts_are_deleted(monkeypatch, tmp_path):
    artifacts = _artifacts(monkeypatch, tmp_path)
    st = _st(confirm_clear_artifact_card=True)
    _clicks(st, "✅ Yes")
    with patch.object(settings, "st", st), pytest.raises(_StreamlitRerunError):
        settings._render_artifact_folder_clear()

    assert list(artifacts.iterdir()) == []
    assert st.session_state.confirm_clear_artifact_card is False


@pytest.mark.unit
def test_declined_artifacts_are_kept(monkeypatch, tmp_path):
    artifacts = _artifacts(monkeypatch, tmp_path)
    st = _st(confirm_clear_artifact_card=True)
    _clicks(st, "❌ No")
    with patch.object(settings, "st", st), pytest.raises(_StreamlitRerunError):
        settings._render_artifact_folder_clear()

    assert len(list(artifacts.iterdir())) == 2


@pytest.mark.unit
def test_an_empty_artifact_folder_only_warns(monkeypatch, tmp_path):
    _artifacts(monkeypatch, tmp_path, n_files=0)
    st = _st()
    _clicks(st, "🗑️ Clear Artifact Folder")
    with patch.object(settings, "st", st):
        settings._render_artifact_folder_clear()

    assert "empty" in st.warning.call_args.args[0]


@pytest.mark.unit
def test_a_failed_artifact_clear_is_reported(monkeypatch, tmp_path, flashed):
    _artifacts(monkeypatch, tmp_path)

    def _denied(_path):
        raise PermissionError("busy")

    monkeypatch.setattr(settings, "_delete_output_folder_contents", _denied)
    st = _st(confirm_clear_artifact_card=True)
    _clicks(st, "✅ Yes")
    with patch.object(settings, "st", st), pytest.raises(_StreamlitRerunError):
        settings._render_artifact_folder_clear()

    assert flashed == ["Error: busy"]


# --- Prusa tokens -------------------------------------------------------------------------


@pytest.mark.unit
def test_prusa_tokens_show_their_age_and_can_be_cleared(monkeypatch, tmp_path, flashed):
    monkeypatch.setattr(settings, "project_root", tmp_path)
    tokens = tmp_path / "data" / "prusa_tokens.json"
    tokens.parent.mkdir()
    tokens.write_text("{}")
    st = _st()
    _clicks(st, "🗑️ Clear Tokens")
    with patch.object(settings, "st", st), pytest.raises(_StreamlitRerunError):
        settings._render_prusa_session_compact()

    assert st.caption.call_args.args[0].startswith("🔌 Prusa tokens: refreshed ")
    assert not tokens.exists()
    assert flashed == ["Tokens cleared — run `make prusa-login` to re-authenticate."]


@pytest.mark.unit
def test_without_tokens_it_says_how_to_log_in(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "project_root", tmp_path)
    st = _st()
    with patch.object(settings, "st", st):
        settings._render_prusa_session_compact()

    assert "run `make prusa-login`" in st.caption.call_args.args[0]


@pytest.mark.unit
def test_a_token_file_that_cannot_be_removed_is_reported(tmp_path):
    st = _st()
    with patch.object(settings, "st", st):
        settings._handle_prusa_session_clear(tmp_path / "gone.json")

    assert st.error.call_args.args[0].startswith("❌ Error:")
