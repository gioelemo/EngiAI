"""evaluate_model's canonical path: staging cleanup, cheap metrics, reported settings."""

from __future__ import annotations

import types
from pathlib import Path

import pytest

from src.tools import engiopt as eng
from src.tools.mmd_eval import MMD_ONLY_ENV_VAR

pytest.importorskip("engiopt.evaluation.spec")

_CSV = (
    "iog,cog,fog,mmd,dpp,viol,seed,problem_id,model_id,n_samples,sigma\n"
    ",,,0.5,0.1,0.0,2,beams2d,diffusion_2d_cond,50,10.0\n"
)


def _invoke(out: Path) -> dict:
    return eng.evaluate_model.invoke(
        {
            "problem_id": "beams2d",
            "algorithm": "diffusion_2d_cond",
            "seed": 2,
            "output_csv": str(out),
        }
    )


@pytest.fixture
def staged(tmp_path, monkeypatch):
    """A real on-disk package the fake stager hands out, and where its spec lands."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(MMD_ONLY_ENV_VAR, raising=False)
    pkg = tmp_path / "engiai_eval_pkg"

    def fake_stage(**_k):
        pkg.mkdir()
        (pkg / "model.pth").write_bytes(b"weights")
        return pkg

    monkeypatch.setattr(eng, "_stage_local_model_package", fake_stage)
    return types.SimpleNamespace(
        pkg=pkg, spec=pkg.with_name(f"{pkg.name}_spec.json"), out=tmp_path / "m.csv"
    )


def _fake_run(out: Path, *, returncode: int = 0, seen: dict | None = None):
    def run(cmd, *_a, **_k):
        if seen is not None:
            seen["cmd"] = list(cmd)
        if returncode == 0:
            out.write_text(_CSV)
        return types.SimpleNamespace(returncode=returncode, stdout="", stderr="boom")

    return run


@pytest.mark.unit
def test_staged_checkpoint_is_removed_after_success(staged, monkeypatch):
    monkeypatch.setattr("subprocess.run", _fake_run(staged.out))

    assert _invoke(staged.out)["success"]

    assert not staged.pkg.exists()
    assert not staged.spec.exists()


@pytest.mark.unit
def test_staged_checkpoint_is_removed_after_a_failed_eval(staged, monkeypatch):
    monkeypatch.setattr("subprocess.run", _fake_run(staged.out, returncode=1))

    assert not _invoke(staged.out)["success"]

    assert not staged.pkg.exists()
    assert not staged.spec.exists()


@pytest.mark.unit
def test_staged_checkpoint_is_removed_when_the_spec_cannot_be_written(
    staged, monkeypatch
):
    def boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(eng, "_per_seed_spec_file", boom)

    res = _invoke(staged.out)

    assert not res["success"]
    assert "disk full" in res["error"]
    assert not staged.pkg.exists()


@pytest.mark.unit
def test_cheap_mode_asks_for_viol_too(staged, monkeypatch):
    """viol is declared cheap upstream, and the functional track reports it."""
    monkeypatch.setenv(MMD_ONLY_ENV_VAR, "1")
    seen: dict = {}
    monkeypatch.setattr("subprocess.run", _fake_run(staged.out, seen=seen))

    assert _invoke(staged.out)["success"]

    cmd = seen["cmd"]
    metrics = cmd[cmd.index("--metrics") + 1 :]
    assert metrics == ["mmd", "dpp", "viol"]
    assert "--include-expensive" not in cmd


@pytest.mark.unit
def test_result_reports_the_settings_the_spec_imposed(staged, monkeypatch):
    """The agent and scorer read the result, not the log -- it must say what ran."""
    monkeypatch.setattr("subprocess.run", _fake_run(staged.out))
    monkeypatch.setattr(eng, "_spec_sampling", lambda _p: (40, 5.0))

    res = _invoke(staged.out)

    assert res["success"], res
    assert "Samples: 40, Sigma: 5.0" in res["message"]


# --- The spec: missing is fine, unreadable is not ------------------------------------


@pytest.mark.unit
def test_spec_sampling_reads_the_shipped_spec_and_tolerates_a_missing_one():
    assert eng._spec_sampling("beams2d") == (50, 10.0)
    assert eng._spec_sampling("no_such_problem") == (None, None)


@pytest.mark.unit
def test_an_unreadable_spec_fails_the_evaluation(staged, monkeypatch):
    """The caller's n_samples and sigma are not a substitute for a broken spec."""
    from engiopt.evaluation.spec import EvalSpec

    def broken(_reference):
        raise ValueError("Expecting value: line 1 column 1 (char 0)")

    monkeypatch.setattr(EvalSpec, "load", staticmethod(broken))
    ran = []
    monkeypatch.setattr("subprocess.run", lambda *a, **_k: ran.append(a))

    res = _invoke(staged.out)

    assert not res["success"]
    assert res["error"].startswith("Could not read the evaluation spec of beams2d:")
    assert not ran
