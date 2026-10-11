"""The canonical evaluator must draw its test set with the model's seed.

``engiopt.evaluate`` draws conditions + reference designs from the spec's
``condition_seed`` (1) for every model, while the committed baselines draw them
per seed. ``model_quality`` divides one MMD by the other, so without a per-seed
spec every seed but 1 is graded against a different reference set.
"""

from __future__ import annotations

import json
import types
from dataclasses import asdict
from pathlib import Path

import pytest

from src.tools import engiopt as eng
from src.tools.mmd_eval import MMD_ONLY_ENV_VAR

spec_mod = pytest.importorskip("engiopt.evaluation.spec")


@pytest.mark.unit
def test_seed_one_keeps_the_canonical_spec(tmp_path):
    """Seed 1 is the canonical draw, so its frozen digest still guards it."""
    canonical = spec_mod.EvalSpec.load("beams2d/v1")

    path = eng._per_seed_spec_file("beams2d", 1, tmp_path / "spec.json")

    assert json.loads(path.read_text()) == json.loads(json.dumps(asdict(canonical)))


@pytest.mark.unit
def test_other_seeds_draw_their_own_test_set(tmp_path):
    canonical = asdict(spec_mod.EvalSpec.load("beams2d/v1"))

    path = eng._per_seed_spec_file("beams2d", 3, tmp_path / "spec.json")

    loaded = spec_mod.EvalSpec.load(str(path))
    assert loaded.condition_seed == 3
    # The frozen digest fingerprints seed 1's draw, so it cannot apply here.
    assert loaded.condition_digest is None
    # The CSV's spec_version must say this is not the canonical v1 draw.
    assert loaded.version == "v1-seed3"
    changed = {"condition_seed", "condition_digest", "version"}
    got = json.loads(path.read_text())
    want = json.loads(json.dumps(canonical))
    assert {k: v for k, v in got.items() if k not in changed} == {
        k: v for k, v in want.items() if k not in changed
    }


@pytest.mark.unit
def test_evaluate_model_passes_the_per_seed_spec(tmp_path, monkeypatch):
    """The canonical subprocess gets --spec for the model's seed, outside the package."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(MMD_ONLY_ENV_VAR, raising=False)
    out = tmp_path / "metrics.csv"
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    seen: dict = {}

    def fake_run(cmd, *_a, **_k):
        # Read the spec while the evaluator "runs": it is removed afterwards.
        seen["spec_path"] = Path(cmd[cmd.index("--spec") + 1])
        seen["spec"] = json.loads(seen["spec_path"].read_text())
        out.write_text(
            "iog,cog,fog,mmd,dpp,viol,seed,problem_id,model_id,n_samples,sigma\n"
            ",,,0.5,0.1,,4,beams2d,cgan_cnn_2d,50,10.0\n"
        )
        return types.SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr(eng, "_stage_local_model_package", lambda **_k: pkg)

    res = eng.evaluate_model.invoke(
        {
            "problem_id": "beams2d",
            "algorithm": "cgan_cnn_2d",
            "seed": 4,
            "output_csv": str(out),
        }
    )

    assert res["success"], res
    assert seen["spec"]["condition_seed"] == 4
    assert pkg not in seen["spec_path"].parents
