"""Statistics adapter for the ``rag_beams2d`` (RAG) benchmark grid.

Declares the RAG benchmark as a :class:`~stats_core.StatsConfig` and delegates
all statistics to :mod:`stats_core`. Analysis-only; recomputed from the stored
per-trial rows -- no new runs.

The condition axis is the retrieval mode, which lives in the results *path*
(``.../rag-eval/<no_rag|empty_rag|rag>/``) rather than the row -- ``load_grid``
exposes it as the ``rag`` column. Each cell has twelve trials (4 prompts x 3
seeds). The composite is not a fixed linear sum of sub-scores, so ``subscore_weights``
is left ``None`` (no P4.2 weight-sensitivity); the bootstrap CIs, paired tests,
and the retrieval trend run.

Run:
    python benchmarks/evaluations/stats/rag_stats.py \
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

# Retrieval conditions, ordered so the score is expected to *decrease* along the
# ladder (populated index -> empty index -> no retrieval); the trend test checks
# that decline, and RAG-off is identically zero (the gated scorer denies credit).
_LADDER = ["rag", "empty_rag", "no_rag"]

CONFIG = sc.StatsConfig(
    problem="rag_beams2d",
    composite_col="combined_overall_score",
    condition_cols=["rag"],
    subscore_weights=None,  # non-linear composite -> no P4.2 / drift guard
    replicate_cols=["seed", "example_id"],
    ladder_col="rag",
    ladders={"retrieval": _LADDER},
    discrimination_ladder=_LADDER,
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
        "--out", type=Path, default=None, help="output dir (default <grid>/stats_rag)"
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

    out_dir = args.out or (args.grid / "stats_rag")
    sc.write_tables(out_dir, tables)
    summary = sc.write_summary(
        out_dir, tables, CONFIG, title="RAG statistics (rag_beams2d)"
    )

    print(summary)
    print(f"[written] {out_dir}/")


if __name__ == "__main__":
    main()
