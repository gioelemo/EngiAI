"""Settings' paper import, Tavily usage and PDF export panels.

``st`` is a mock whose widgets return what each test sets, and the importer, the
usage API and the database are replaced. The paper directory is a real
temporary folder, since counting what is in it is part of what is tested.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.ui import settings
from tests.test_ui.conftest import make_st


def _st(*, clicks=(), checkbox=False, number=10, **session):
    st = make_st(**session)
    st.columns.side_effect = lambda n, **_: [
        MagicMock() for _ in range(n if isinstance(n, int) else len(n))
    ]
    st.button.side_effect = lambda label, *_a, **_k: label in clicks
    st.checkbox.return_value = checkbox
    st.number_input.return_value = number
    return st


def _shown(st, level):
    return [c.args[0] for c in getattr(st, level).call_args_list]


# --- Paper import -----------------------------------------------------------------------


def _papers(tmp_path):
    root = tmp_path / "papers"
    (root / "topology").mkdir(parents=True)
    (root / ".trash").mkdir()
    (root / "a.pdf").write_bytes(b"%PDF")
    (root / "topology" / "B.PDF").write_bytes(b"%PDF")
    (root / ".trash" / "old.pdf").write_bytes(b"%PDF")  # hidden folders are skipped
    return root


def _import(monkeypatch, tmp_path, *, stats=None, error=None, **st_kwargs):
    monkeypatch.setenv("PAPERS_SOURCE_DIR", str(_papers(tmp_path)))
    monkeypatch.setenv("PAPERS_SOURCE_DIR_HOST", "/Volumes/Lab/Papers")
    importer = MagicMock()
    if error:
        importer.run.side_effect = error
    else:
        importer.run.return_value = stats
    importer_cls = MagicMock(return_value=importer)
    monkeypatch.setattr(settings, "LocalPaperImporter", importer_cls)
    st = _st(**st_kwargs)
    monkeypatch.setattr(settings, "st", st)
    settings._render_paper_import_settings()
    return st, importer, importer_cls


@pytest.mark.unit
def test_without_a_papers_directory_import_explains_how_to_set_one(monkeypatch):
    monkeypatch.delenv("PAPERS_SOURCE_DIR", raising=False)
    monkeypatch.delenv("PAPERS_SOURCE_DIR_HOST", raising=False)
    st = _st()
    monkeypatch.setattr(settings, "st", st)

    settings._render_paper_import_settings()

    assert "Not configured" in _shown(st, "info")[0]
    assert "PAPERS_SOURCE_DIR" in _shown(st, "warning")[0]


@pytest.mark.unit
def test_a_papers_directory_that_is_not_mounted_is_reported(monkeypatch, tmp_path):
    monkeypatch.setenv("PAPERS_SOURCE_DIR", str(tmp_path / "not-mounted"))
    st = _st()
    monkeypatch.setattr(settings, "st", st)

    settings._render_paper_import_settings()

    assert "does not exist" in _shown(st, "error")[0]


@pytest.mark.unit
def test_it_counts_pdfs_of_either_case_but_not_in_hidden_folders(monkeypatch, tmp_path):
    st, importer, _ = _import(monkeypatch, tmp_path)

    assert _shown(st, "success") == ["✅ Found 2 PDF files in the directory"]
    assert (
        "/Volumes/Lab/Papers" in _shown(st, "info")[0]
    )  # the host path, not the mount
    importer.run.assert_not_called()  # nothing runs until Import is clicked


@pytest.mark.unit
def test_a_dry_run_previews_without_importing(monkeypatch, tmp_path):
    stats = {"total_files": 2, "new_files": 2}
    st, importer, importer_cls = _import(
        monkeypatch,
        tmp_path,
        stats=stats,
        clicks=("📥 Import Papers",),
        checkbox=True,
        number=1,
    )

    importer.run.assert_called_once_with(dry_run=True, max_files=1)
    assert importer_cls.call_args.kwargs["source_dir"] == str(tmp_path / "papers")
    assert "- Would process: 1" in _shown(st, "info")[-1]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("stats", "level", "phrase"),
    [
        (
            {
                "total_files": 2,
                "new_files": 2,
                "processed": 2,
                "successful": 2,
                "failed": 0,
                "skipped": 0,
            },
            "success",
            "- ✓ Successful: 2",
        ),
        (
            {"total_files": 2, "new_files": 0, "successful": 0},
            "info",
            "already imported",
        ),
        (
            {
                "total_files": 2,
                "new_files": 2,
                "processed": 2,
                "successful": 0,
                "failed": 2,
            },
            "warning",
            "- Failed: 2/2",
        ),
    ],
    ids=["imported", "nothing-new", "all-failed"],
)
def test_the_import_result_is_reported(monkeypatch, tmp_path, stats, level, phrase):
    st, _, _ = _import(monkeypatch, tmp_path, stats=stats, clicks=("📥 Import Papers",))
    assert phrase in _shown(st, level)[-1]


@pytest.mark.unit
def test_a_failed_import_is_reported(monkeypatch, tmp_path):
    st, _, _ = _import(
        monkeypatch,
        tmp_path,
        error=ConnectionError("MMORE unreachable"),
        clicks=("📥 Import Papers",),
    )
    assert _shown(st, "error") == ["❌ Import failed: MMORE unreachable"]


# --- Tavily usage ------------------------------------------------------------------------


def _usage(plan=50.0, paygo=0.0, paygo_limit=0, critical=False, approaching=False):
    return SimpleNamespace(
        current_plan="Researcher",
        plan_usage=500,
        plan_limit=1000,
        plan_percentage=plan,
        paygo_usage=10,
        paygo_limit=paygo_limit,
        paygo_percentage=paygo,
        is_critical=critical,
        is_approaching_limit=approaching,
    )


def _tavily(monkeypatch, usage, clicks=("🔄 Refresh Usage Stats",)):
    st = _st(clicks=clicks)
    monkeypatch.setattr(settings, "st", st)
    monkeypatch.setattr(settings, "get_tavily_usage", lambda _key: usage)
    settings._render_tavily_usage()
    return st


@pytest.mark.unit
def test_usage_is_only_fetched_on_refresh(monkeypatch):
    fetch = MagicMock()
    st = _st()
    monkeypatch.setattr(settings, "st", st)
    monkeypatch.setattr(settings, "get_tavily_usage", fetch)

    settings._render_tavily_usage()

    fetch.assert_not_called()
    assert "resets on the 1st" in _shown(st, "info")[-1]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("plan", "level", "badge"),
    [
        (50.0, "success", "🟢 Good"),
        (85.0, "warning", "🟡 High"),
        (97.0, "error", "🔴 Critical"),
    ],
)
def test_the_plan_badge_follows_the_thresholds(monkeypatch, plan, level, badge):
    st = _tavily(monkeypatch, _usage(plan=plan))
    assert badge in _shown(st, level)
    assert _shown(st, "info")[0] == "**Current Plan:** Researcher"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("paygo", "badge"), [(10.0, "🟢 Good"), (90.0, "🟡 High"), (99.0, "🔴 Critical")]
)
def test_pay_as_you_go_gets_its_own_bar_and_badge(monkeypatch, paygo, badge):
    st = _tavily(monkeypatch, _usage(paygo=paygo, paygo_limit=100))

    assert st.progress.call_count == 2  # the plan and pay-as-you-go
    assert any(
        badge in m for lvl in ("success", "warning", "error") for m in _shown(st, lvl)
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("critical", "approaching", "level", "phrase"),
    [
        (True, False, "error", "Critical Usage Level"),
        (False, True, "warning", "High Usage Level"),
    ],
)
def test_nearing_the_limit_is_called_out(
    monkeypatch, critical, approaching, level, phrase
):
    st = _tavily(monkeypatch, _usage(critical=critical, approaching=approaching))
    assert any(phrase in m for m in _shown(st, level))


@pytest.mark.unit
def test_a_failed_usage_fetch_points_at_the_key(monkeypatch):
    st = _tavily(monkeypatch, None)
    assert "check your API key" in _shown(st, "error")[0]


# --- PDF export metadata --------------------------------------------------------------------


@pytest.mark.unit
def test_pdf_export_takes_the_open_chats_name_and_date(monkeypatch):
    db = MagicMock()
    db.get_conversation.return_value = {
        "name": "Beam study",
        "created_at": "2026-11-01",
    }
    monkeypatch.setattr(settings, "DatabaseManager", lambda: db)
    monkeypatch.setattr(settings, "st", _st(active_chat_id="chat-1"))

    assert settings._get_pdf_export_data() == ("Beam study", "2026-11-01")
    db.get_conversation.assert_called_once_with("chat-1")


@pytest.mark.unit
@pytest.mark.parametrize("session", [{}, {"active_chat_id": "deleted"}])
def test_pdf_export_falls_back_to_untitled(monkeypatch, session):
    db = MagicMock()
    db.get_conversation.return_value = None
    monkeypatch.setattr(settings, "DatabaseManager", lambda: db)
    monkeypatch.setattr(settings, "st", _st(**session))

    assert settings._get_pdf_export_data() == ("Untitled Conversation", None)
