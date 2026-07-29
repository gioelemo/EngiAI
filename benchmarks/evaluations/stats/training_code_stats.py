"""Statistics adapter for the ``training_code_beams2d`` benchmark grid.

Declares the training-code specifics (composite column, the six weighted
sub-scores, the ``t2..t6v2`` difficulty ladder, the functional-tier pairings and
the alternative weightings) as a :class:`~stats_core.StatsConfig` and delegates
all statistics to :mod:`stats_core`. Produces the rebuttal-promised **P4.1**
(significance / effect-size / uncertainty) and **P4.2** (weight-sensitivity)
analyses from the stored per-seed sub-scores -- **no new runs, no re-scoring**.

Run:
    python benchmarks/evaluations/stats/training_code_stats.py
    python benchmarks/evaluations/stats/training_code_stats.py \
        --grid benchmarks/evaluations/results/grid_100ep --algorithm cgan_cnn_2d
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from benchmarks.evaluations.stats import stats_core as sc

# The composite S_tc weights (verified: recomputing 0.55q + 0.15c + 0.10j +
# 0.10d + 0.05s + 0.05l reproduces the stored training_code_score exactly).
SUBSCORE_WEIGHTS: dict[str, float] = {
    "model_quality_score": 0.55,
    "code_quality_score": 0.15,
    "job_completion_score": 0.10,
    "dryrun_score": 0.10,
    "syntax_score": 0.05,
    "slurm_accepted_score": 0.05,
}

# Alternative weight vectors for the P4.2 sensitivity analysis (each sums to 1.0
# over the six sub-scores): "trust the model-quality signal more/less" and
# "operational dimensions matter more".
ALT_WEIGHTS: dict[str, dict[str, float]] = {
    "equal": dict.fromkeys(SUBSCORE_WEIGHTS, 1.0 / 6.0),
    "quality_heavy": {
        "model_quality_score": 0.70,
        "code_quality_score": 0.10,
        "job_completion_score": 0.06,
        "dryrun_score": 0.06,
        "syntax_score": 0.04,
        "slurm_accepted_score": 0.04,
    },
    "quality_light": {
        "model_quality_score": 0.40,
        "code_quality_score": 0.20,
        "job_completion_score": 0.15,
        "dryrun_score": 0.10,
        "syntax_score": 0.075,
        "slurm_accepted_score": 0.075,
    },
    "ops_heavy": {
        "model_quality_score": 0.40,
        "code_quality_score": 0.15,
        "job_completion_score": 0.20,
        "dryrun_score": 0.15,
        "syntax_score": 0.05,
        "slurm_accepted_score": 0.05,
    },
    "quality_only": {
        "model_quality_score": 1.0,
        "code_quality_score": 0.0,
        "job_completion_score": 0.0,
        "dryrun_score": 0.0,
        "syntax_score": 0.0,
        "slurm_accepted_score": 0.0,
    },
    "no_quality": {
        "model_quality_score": 0.0,
        "code_quality_score": 0.40,
        "job_completion_score": 0.25,
        "dryrun_score": 0.20,
        "syntax_score": 0.075,
        "slurm_accepted_score": 0.075,
    },
}

_LADDER = ["t2", "t3", "t4", "t5"]  # canonical fill ladder, easiest -> hardest
_LADDER_EXT = [*_LADDER, "t6v2"]  # ... plus the open-synthesis tier


def build_config(algorithm: str | None, problem: str | None = None) -> sc.StatsConfig:
    """The training-code benchmark described for :mod:`stats_core`.

    ``problem`` overrides the ``TC_PROBLEM`` env default, so a caller can build
    configs for several problems in one run (e.g. both training-code problems in
    the same stats table).
    """
    return sc.StatsConfig(
        problem=problem or os.environ.get("TC_PROBLEM", "training_code_beams2d"),
        composite_col="training_code_score",
        subscore_weights=SUBSCORE_WEIGHTS,
        condition_cols=["tier", "verbosity"],
        alt_weights=ALT_WEIGHTS,
        ladder_col="tier",
        ladders={"fill": _LADDER, "fill+t6v2": _LADDER_EXT},
        discrimination_ladder=_LADDER_EXT,
        func_pairs=[("t4", "t4-func"), ("t5", "t5-func")],
        trend_scores=["model_quality_score", "code_quality_score"],
        discrimination_scores=["model_quality_score", "code_quality_score"],
        quality_col="model_quality_score",
        graded_col="model_quality_graded",
        algorithm=algorithm,
    )


def main() -> None:
    default_grid = Path(__file__).resolve().parents[1] / "results" / "grid_100ep"
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--grid", type=Path, default=default_grid, help="grid root (contains models/)"
    )
    parser.add_argument(
        "--algorithm",
        default="cgan_cnn_2d",
        help="algorithm subtree ('all' for every algorithm)",
    )
    parser.add_argument("--verbosity", default="terse", help="verbosity to analyse")
    parser.add_argument(
        "--out", type=Path, default=None, help="output dir (default <grid>/stats)"
    )
    parser.add_argument("--n-boot", type=int, default=9999, help="bootstrap resamples")
    parser.add_argument(
        "--alpha", type=float, default=0.05, help="1-alpha CI / significance level"
    )
    parser.add_argument(
        "--rng-seed", type=int, default=0, help="bootstrap RNG seed (reproducibility)"
    )
    args = parser.parse_args()

    cfg = build_config(None if args.algorithm == "all" else args.algorithm)
    df = sc.load_grid(
        args.grid,
        cfg,
        extra_cols=("baseline_mmd", "eval_MMD", "job_completed", "resolved_at_1"),
    )
    df = df[df["verbosity"] == args.verbosity].copy()
    if df.empty:
        raise SystemExit(f"no rows for verbosity={args.verbosity!r}")

    tables = sc.run_all(df, cfg, args.n_boot, args.alpha, args.rng_seed)

    out_dir = args.out or (args.grid / "stats")
    sc.write_tables(out_dir, tables)
    summary = sc.write_summary(
        out_dir,
        tables,
        cfg,
        title=f"Training-code statistics ({args.algorithm}, {args.verbosity})",
        alpha=args.alpha,
    )

    print(summary)
    print(
        f"[written] {out_dir}/  (per_cell_ci, trend_tests, pairwise_tests, discrimination, weight_sensitivity .csv + SUMMARY.md)"
    )


if __name__ == "__main__":
    main()
