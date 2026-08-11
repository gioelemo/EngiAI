"""Statistics adapter for the STL-export ``workflow-*`` benchmark grids.

Covers the ``workflow-random / -derived-params / -distractor / -conditional /
-multi-export`` prompt styles on the ``beams2d`` (all five) and ``photonics2d``
(a subset) problems. Declares the benchmark as a :class:`~stats_core.StatsConfig`
and delegates all statistics to :mod:`stats_core`. Analysis-only; recomputed from
the stored per-trial rows -- no new runs.

Differences from training-code:
  * **Replication is by ``(seed, example_id)``** -- the grid varies both, so the
    paired-replicate key combines them (15 trials per cell: 3 seeds x 5 examples).
  * **The composite is not a linear sub-score sum** (``combined_overall_score``
    folds in the design-quality objective), so P4.2 weight-sensitivity does not
    apply and ``subscore_weights`` is left ``None``.
  * The five styles are ordered by difficulty (explicit -> derived -> distractor
    -> conditional -> multi-export) for the trend test.

Run:
    python benchmarks/evaluations/stats/workflow_stats.py \
        --grid benchmarks/evaluations/results/models_backup_200ep_20260713 --problem beams2d
    python benchmarks/evaluations/stats/workflow_stats.py \
        --grid benchmarks/evaluations/results/models_backup_200ep_20260713 --problem photonics2d
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from benchmarks.evaluations.stats import stats_core as sc
from benchmarks.shared.problem_registry import list_problems

# Workflow styles, ordered easiest -> hardest (see CLAUDE.md prompt-style docs).
# Only the styles actually present in a grid are used, so photonics2d (which runs
# a subset) is handled by the same ladder.
_LADDER = [
    "workflow-random",
    "workflow-derived-params",
    "workflow-distractor",
    "workflow-conditional",
    "workflow-multi-export",
]


def build_config(problem: str) -> sc.StatsConfig:
    """The STL-export workflow benchmark described for :mod:`stats_core`."""
    return sc.StatsConfig(
        problem=problem,
        composite_col="combined_overall_score",
        condition_cols=["prompt_style"],
        subscore_cols=[
            "task_completion_score",
            "stl_param_validation_score",
            "tool_efficiency_score",
            "design_quality_score",
        ],
        subscore_weights=None,  # non-linear composite -> no P4.2 / drift guard
        replicate_cols=["seed", "example_id"],
        ladder_col="prompt_style",
        ladders={"difficulty": _LADDER},
        discrimination_ladder=_LADDER,
        trend_scores=["stl_param_validation_score", "task_completion_score"],
        discrimination_scores=["stl_param_validation_score", "task_completion_score"],
    )


def main() -> None:
    default_grid = (
        Path(__file__).resolve().parents[1] / "results" / "models_backup_200ep_20260713"
    )
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--grid",
        type=Path,
        default=default_grid,
        help="grid root (dir holding the per-model result trees)",
    )
    parser.add_argument(
        "--problem",
        default="beams2d",
        choices=list_problems(),
        help="problem to analyse",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output dir (default <grid>/stats_workflow_<problem>)",
    )
    parser.add_argument("--n-boot", type=int, default=9999, help="bootstrap resamples")
    parser.add_argument(
        "--alpha", type=float, default=0.05, help="1-alpha CI / significance level"
    )
    parser.add_argument(
        "--rng-seed", type=int, default=0, help="bootstrap RNG seed (reproducibility)"
    )
    args = parser.parse_args()

    cfg = build_config(args.problem)
    df = sc.load_grid(args.grid, cfg)
    # The problem tree also holds the non-workflow "full" / "natural" styles,
    # which use a different scorer; keep only the STL-export workflow styles.
    df = df[df["prompt_style"].str.startswith("workflow-")].copy()
    if df.empty:
        raise SystemExit(
            f"no workflow-* rows for problem={args.problem!r} under {args.grid}"
        )

    tables = sc.run_all(df, cfg, args.n_boot, args.alpha, args.rng_seed)

    out_dir = args.out or (args.grid / f"stats_workflow_{args.problem}")
    sc.write_tables(out_dir, tables)
    summary = sc.write_summary(
        out_dir,
        tables,
        cfg,
        title=f"STL-workflow statistics ({args.problem})",
        alpha=args.alpha,
    )

    print(summary)
    print(f"[written] {out_dir}/")


if __name__ == "__main__":
    main()
