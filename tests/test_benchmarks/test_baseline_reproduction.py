"""The committed beams2d baselines must stay reproducible by the live evaluator.

`model_quality = clip(baseline_mmd / agent_mmd, 0, 1)`, so every agent score is
divided by a number committed to this repo. If the evaluator drifts away from the
value that produced those CSVs, every trial is graded against a ruler that no
longer matches the code -- and nothing else in the suite would notice, because
the baselines are read as data.

This is the guard. It re-evaluates the reference checkpoints through the CURRENT
evaluator and asserts a bit-exact match against the committed CSVs.

Device matters, and that is the point
=====================================
The baselines were computed on **MPS**. Reproduction is exact there and only
there: on CPU the same checkpoints give an MMD about 0.07% away. That is small
relative to the 0.035..0.588 spread across seeds, but it is not zero, and the
cause is structural rather than incidental.

A network is built on CPU and moved to the device, so construction draws from the
CPU RNG while ``z = th.randn(..., device=mps)`` draws from the MPS stream. The two
streams are independent, so on MPS anything that happens on the CPU side before
sampling -- including whether ``sample()`` re-seeds -- cannot perturb ``z``. On
CPU both share one stream and the ordering does change the draw.

That is why EngiOpt PR #75's re-seed inside ``Generator.sample()``, which does
change ``z`` on CPU, is inert on the device these baselines were made with. Worth
knowing before anyone concludes from a CPU run that the baselines have gone
stale.

Skipped unless MPS and a W&B session are both available, so it runs where it can
be meaningful and stays out of the way elsewhere.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

_BASELINE_DIR = (
    Path(__file__).parent.parent.parent
    / "benchmarks"
    / "problems"
    / "training_code_beams2d"
    / "data"
    / "baseline"
)
_WANDB_REF = "gioelemo-ethz/engiopt-clean-100/beams2d_cgan_cnn_2d_generator:seed_{seed}"
_N_SAMPLES = 50
_SIGMA = 10.0


def _committed_mmd(seed: int) -> float:
    path = _BASELINE_DIR / f"cgan_cnn_2d_seed{seed}_metrics.csv"
    if not path.exists():
        pytest.skip(f"no committed baseline at {path}")
    rows = list(csv.DictReader(path.open()))
    return float(rows[-1]["mmd"])


@pytest.mark.slow
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_committed_baseline_is_reproducible(seed: int, tmp_path: Path) -> None:
    """Re-evaluate a reference checkpoint and match the committed MMD exactly."""
    th = pytest.importorskip("torch")
    wandb = pytest.importorskip("wandb")
    pytest.importorskip("engiopt")

    if not th.backends.mps.is_available():
        pytest.skip(
            "baselines were computed on MPS; on another device the match is "
            "approximate (~0.07%) rather than exact, so the assertion below "
            "would not mean what it says"
        )

    import numpy as np
    from engibench.utils.all_problems import BUILTIN_PROBLEMS
    from engiopt.dataset_sample_conditions import sample_conditions
    from engiopt.evaluation.context import EvaluationContext
    from engiopt.evaluation.metrics import builtin
    from engiopt.utils.all_generators import BUILTIN_GENERATORS

    want = _committed_mmd(seed)
    device = th.device("mps")

    problem = BUILTIN_PROBLEMS["beams2d"]()
    problem.reset(seed=seed)
    conditions, sampled, reference, _ = sample_conditions(
        problem=problem, n_samples=_N_SAMPLES, device=device, seed=seed
    )

    try:
        artifact = wandb.Api().artifact(_WANDB_REF.format(seed=seed), type="model")
        run = artifact.logged_by()
        package = tmp_path / f"baseline_seed{seed}"
        artifact.download(root=str(package))
        (package / "run_config.json").write_text(json.dumps(dict(run.config)))
    except Exception as exc:
        pytest.skip(f"reference checkpoint unavailable: {type(exc).__name__}: {exc}")

    adapter = BUILTIN_GENERATORS["cgan_cnn_2d"]
    resolved = adapter.resolve_checkpoint(
        problem_id="beams2d",
        seed=seed,
        model_source="local",
        local_model_dir=str(package),
    )
    th.manual_seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    generator = adapter.build(
        resolved, problem, device, problem_id="beams2d", seed=seed
    )

    ctx = EvaluationContext(
        problem=problem,
        problem_id="beams2d",
        gen_designs=generator.sample(conditions, n=_N_SAMPLES, seed=seed),
        ref_designs=reference,
        conditions=sampled,
        sigma=_SIGMA,
        volume_condition="volfrac",
    )
    got = float(builtin.mmd(ctx))

    assert got == pytest.approx(want, abs=1e-12), (
        f"seed {seed}: committed baseline mmd={want!r} but the current evaluator "
        f"gives {got!r} (delta {got - want:+.3e}). Every model_quality score is "
        f"divided by the committed value, so a drift here silently re-grades every "
        f"trial. Find the cause before regenerating the CSVs."
    )


@pytest.mark.slow
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_canonical_evaluator_reproduces_committed_baseline(
    seed: int, tmp_path: Path
) -> None:
    """The canonical track -- ``python -m engiopt.evaluate`` -- matches exactly too.

    The test above samples through the library, one draw per seed, so it cannot
    see how the canonical subprocess draws its test set. That subprocess draws it
    from the spec's ``condition_seed``, which is 1 for every model, so without the
    per-seed spec ``evaluate_model`` passes, seeds 2-5 land ~16% off (seed 2:
    0.0406 vs 0.0349) while seed 1 still matches. This runs the same staging and
    spec helpers evaluate_model uses, limited to ``mmd`` so it stays fast.
    """
    th = pytest.importorskip("torch")
    pytest.importorskip("wandb")
    pytest.importorskip("engiopt")
    if not th.backends.mps.is_available():
        pytest.skip("baselines were computed on MPS; see the module docstring")

    import subprocess
    import sys

    from src.tools.engiopt import (
        _discard_staged,
        _per_seed_spec_file,
        _stage_local_model_package,
    )

    want = _committed_mmd(seed)
    try:
        package = _stage_local_model_package(
            problem_id="beams2d",
            algorithm="cgan_cnn_2d",
            seed=seed,
            wandb_entity="gioelemo-ethz",
            wandb_project="engiopt-clean-100",
        )
    except Exception as exc:
        pytest.skip(f"reference checkpoint unavailable: {type(exc).__name__}: {exc}")

    out = tmp_path / "metrics.csv"
    try:
        spec = _per_seed_spec_file("beams2d", seed, tmp_path / "spec.json")
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "engiopt.evaluate",
                "--problem-id",
                "beams2d",
                "--spec",
                str(spec),
                "--generators",
                "cgan_cnn_2d",
                "--seeds",
                str(seed),
                "--model-source",
                "local",
                "--local-model-dir",
                str(package),
                "--output-csv",
                str(out),
                "--no-show-disagreement",
                "--metrics",
                "mmd",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        _discard_staged(package, None)  # the checkpoint download
    assert result.returncode == 0, result.stderr[-2000:]
    got = float(list(csv.DictReader(out.open()))[-1]["mmd"])

    assert got == pytest.approx(want, abs=1e-12), (
        f"seed {seed}: committed baseline mmd={want!r} but the canonical evaluator "
        f"gives {got!r} (delta {got - want:+.3e}). If only seeds other than 1 "
        f"drift, the per-seed spec is not reaching engiopt.evaluate."
    )
