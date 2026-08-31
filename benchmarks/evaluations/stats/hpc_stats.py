"""Statistics adapter for the ``hpc_train_beams2d`` benchmark grid.

Declares the hpc-workflow benchmark as a :class:`~stats_core.StatsConfig` and
delegates all statistics to :mod:`stats_core`. Analysis-only; recomputed from the
stored per-sample rows -- no new runs.

Two things differ from training-code:
  * **Replication is by sample, not seed.** The hpc grid fixes ``seed=1`` and
    varies ``example_id`` (0..9), so the paired-replicate key is ``example_id``.
  * **The composite is not a linear sub-score sum.** ``hpc_workflow_score`` uses
    *dynamic* weights (the config / eval-metric weight only counts when that step
    ran, otherwise it is redistributed to step-completion). So the P4.2
    weight-sensitivity does not apply and ``subscore_weights`` is left ``None`` --
    only the bootstrap CIs, paired tests, difficulty trend and discrimination run.

Run:
    python benchmarks/evaluations/stats/hpc_stats.py \
        --grid benchmarks/evaluations/results/models_backup_200ep_20260713
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from benchmarks.evaluations.stats import stats_core as sc

# Prompt styles, ordered easiest -> hardest (explicit cGAN -> natural-language
# cGAN -> natural-language diffusion). The trend test checks a decreasing score.
#
# `hpc-train-diff` (explicit, diffusion) is deliberately absent, unlike the label
# maps in gen_stats_tables.py which must cover every runnable style. This is an
# ORDERED ladder for a monotonic trend test, and explicit-diffusion has no
# defensible rank between the three above: it varies both axes at once. Add it
# only with an argued position, or the trend it tests stops meaning anything.
_LADDER = ["hpc-train-cgan", "hpc-train-natural-cgan", "hpc-train-natural-diff"]

CONFIG = sc.StatsConfig(
    problem="hpc_train_beams2d",
    composite_col="hpc_workflow_score",
    condition_cols=["prompt_style"],
    subscore_cols=[
        "config_score",
        "eval_metrics_score",
        "tool_efficiency_score",
        "task_completion_score",
    ],
    subscore_weights=None,  # dynamic-weight composite -> no P4.2 / drift guard
    replicate_cols=["example_id"],
    ladder_col="prompt_style",
    ladders={"difficulty": _LADDER},
    discrimination_ladder=_LADDER,
    trend_scores=["config_score", "eval_metrics_score"],
    discrimination_scores=["config_score", "eval_metrics_score"],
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
        "--out", type=Path, default=None, help="output dir (default <grid>/stats_hpc)"
    )
    parser.add_argument("--n-boot", type=int, default=9999, help="bootstrap resamples")
    parser.add_argument(
        "--alpha", type=float, default=0.05, help="1-alpha CI / significance level"
    )
    parser.add_argument(
        "--rng-seed", type=int, default=0, help="bootstrap RNG seed (reproducibility)"
    )
    args = parser.parse_args()

    df = sc.load_grid(args.grid, CONFIG)
    tables = sc.run_all(df, CONFIG, args.n_boot, args.alpha, args.rng_seed)

    out_dir = args.out or (args.grid / "stats_hpc")
    sc.write_tables(out_dir, tables)
    summary = sc.write_summary(
        out_dir,
        tables,
        CONFIG,
        title="HPC-workflow statistics (hpc_train_beams2d)",
        alpha=args.alpha,
    )

    print(summary)
    print(f"[written] {out_dir}/")


if __name__ == "__main__":
    main()
