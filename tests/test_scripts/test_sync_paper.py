"""Guard tests for scripts/sync_paper.py.

This script rewrites ``lstlisting`` blocks in place inside the paper submodule,
so a misconfigured run must fail rather than report success. It previously had
two warn-and-continue guards in series: a missing config fell back to ``{}``,
``sync_prompts`` then fell back to a paper path that no longer exists, and
``main`` printed "No changes needed." and exited 0 -- output indistinguishable
from a genuinely in-sync paper.

These tests pin the three failure paths so they cannot regress to warnings.
They exercise only the guards, never a real sync, so nothing here touches the
submodule.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "sync_paper.py"


def _load_sync_paper():
    """Import sync_paper.py by path (scripts/ is not a package on sys.path)."""
    spec = importlib.util.spec_from_file_location("_sync_paper_under_test", _SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def sync_paper():
    return _load_sync_paper()


@pytest.mark.unit
def test_missing_config_exits_nonzero(sync_paper, tmp_path: Path) -> None:
    """A config path that does not exist is fatal, not a warning."""
    with pytest.raises(SystemExit) as excinfo:
        sync_paper.load_config(tmp_path / "does_not_exist.yaml")
    assert excinfo.value.code == 2


@pytest.mark.unit
def test_present_config_loads(sync_paper, tmp_path: Path) -> None:
    """The happy path still returns the parsed mapping."""
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump({"paper_submodule_path": "x", "sync": ["a"]}))
    assert sync_paper.load_config(cfg_path) == {
        "paper_submodule_path": "x",
        "sync": ["a"],
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    "cfg",
    [
        pytest.param({}, id="both-keys-absent"),
        pytest.param({"paper_submodule_path": "x"}, id="target_file-absent"),
        pytest.param({"target_file": "x.tex"}, id="paper_submodule_path-absent"),
        pytest.param(
            {"paper_submodule_path": "", "target_file": "x.tex"}, id="empty-submodule"
        ),
    ],
)
@pytest.mark.parametrize("dry_run", [True, False], ids=["dry-run", "write"])
def test_missing_required_keys_exit_nonzero(sync_paper, cfg: dict, dry_run) -> None:
    """The paper target is never inferred -- both keys are required.

    Checked under dry_run=False too: the guard must fire before anything can be
    written, not only on the preview path.
    """
    with pytest.raises(SystemExit) as excinfo:
        sync_paper.sync_prompts(cfg, dry_run=dry_run)
    assert excinfo.value.code == 2


@pytest.mark.unit
@pytest.mark.parametrize("dry_run", [True, False], ids=["dry-run", "write"])
def test_missing_latex_target_exits_nonzero(sync_paper, dry_run) -> None:
    """A well-formed config pointing at an absent .tex file is fatal.

    This is the second of the two original warn-and-continue guards, and the
    more dangerous one: it fires even when the config itself is valid.
    """
    cfg = {"paper_submodule_path": "no_such_submodule", "target_file": "nope.tex"}
    with pytest.raises(SystemExit) as excinfo:
        sync_paper.sync_prompts(cfg, dry_run=dry_run)
    assert excinfo.value.code == 2


@pytest.mark.unit
def test_default_config_points_at_a_file_that_exists(sync_paper) -> None:
    """A bare run must resolve to a real config, not the removed tree."""
    assert sync_paper.DEFAULT_CONFIG.exists(), sync_paper.DEFAULT_CONFIG
    assert "paper-revision" not in str(sync_paper.DEFAULT_CONFIG)


@pytest.mark.unit
def test_shipped_jmd_config_declares_the_required_keys(sync_paper) -> None:
    """The config the Makefile passes satisfies the guards above."""
    cfg = sync_paper.load_config(sync_paper.DEFAULT_CONFIG)
    assert cfg.get("paper_submodule_path")
    assert cfg.get("target_file")
