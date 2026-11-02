# Benchmark grid statistics

Produces the rebuttal-promised **P4.1** (significance / effect-size /
uncertainty) and **P4.2** (weight-sensitivity) analyses for an evaluation grid,
recomputed from the stored per-seed sub-scores in each cell's `design_data.json`
— **no new runs, no re-scoring**. These are analysis-only tools; none of them is
on the grid-run path.

## Layout

- **`stats_core.py`** — benchmark-agnostic: generic grid loading (auto-detects
  the extra `<algorithm>` path level and the `<grid>/models/` vs bare-`<grid>`
  layouts) + the statistical primitives (`bootstrap_ci`, `wilcoxon_paired`,
  `bh_adjust`, `friedman_page`, `kendall_stability`) + config-driven orchestration
  (`run_all`, `write_summary`) parametrized by a `StatsConfig`.
- **`training_code_stats.py`** — the training-code adapter (composite column, six
  weighted sub-scores, the `t2..t6v2` difficulty ladder, functional-tier pairings,
  alternative weightings). The **only** benchmark with a linear weighted composite,
  so the **only** one that runs P4.2.
- **`hpc_stats.py`** — the `hpc_train_beams2d` adapter. Replicates by
  `example_id` (seed fixed at 1); the composite uses *dynamic* weights, so P4.2 is
  off.
- **`workflow_stats.py`** — the STL-export `workflow-*` adapter for `beams2d`
  (5 styles) and `photonics2d` (`--problem`, subset). Replicates by
  `(seed, example_id)`; non-linear composite, so P4.2 is off.
- **`rag_stats.py`** — the `rag_beams2d` adapter. Same shape as the others: a
  `StatsConfig` plus a `main()`, all computation delegated to the core.
- **`gen_stats_tables.py`** — not an adapter. Generates all four LaTeX
  bootstrap-CI tables for the paper's Statistical Analysis appendix (workflow,
  training-code, HPC, RAG) directly from the grids, so the appendix is
  script-generated rather than hand-copied.

An adapter is a `StatsConfig` + a `main()`; the statistics live in the core, once.

## Run

```bash
# training-code (default: cgan_cnn_2d, terse, grid_100ep, bootstrap 9999x, 95% CI)
python benchmarks/evaluations/stats/training_code_stats.py \
    --grid benchmarks/evaluations/results/grid_100ep --algorithm cgan_cnn_2d \
    --verbosity terse --n-boot 9999 --alpha 0.05 --rng-seed 0

# hpc  (point --grid at the results dir holding the per-model trees)
python benchmarks/evaluations/stats/hpc_stats.py \
    --grid benchmarks/evaluations/results/models_backup_200ep_20260713

# workflow (beams2d = all 5 styles; photonics2d = subset)
python benchmarks/evaluations/stats/workflow_stats.py \
    --grid benchmarks/evaluations/results/models_backup_200ep_20260713 --problem beams2d

# rag
python benchmarks/evaluations/stats/rag_stats.py \
    --grid benchmarks/evaluations/results/models_backup_200ep_20260713

# all four LaTeX appendix tables at once
python benchmarks/evaluations/stats/gen_stats_tables.py
```

Each writes its CSVs + `SUMMARY.md` to `--out` (defaults: `<grid>/stats`,
`<grid>/stats_hpc`, `<grid>/stats_workflow_<problem>`, `<grid>/stats_rag`). P4.2
(`weight_sensitivity.csv`) is emitted only for training-code.

## What it computes and why

The scores are bounded `[0,1]` and **saturate at 1.0** (the code track pins near
1.0; `model_quality` is the dimension that moves), and `seed` is a **shared
blocking factor**. So the analysis is **non-parametric + paired-by-seed +
bootstrap**, not t-tests/ANOVA. A crashed job is a real `0` (`job_completed=0`),
not missing data.

| File | Method | Backs |
|------|--------|-------|
| `per_cell_ci.csv` | percentile **bootstrap** 95% CI on median/mean `S_tc` (degenerate/saturated cells collapse to a point mass) | the per-cell table + caption upgrade (`n=10`, mean ± CI) |
| `trend_tests.csv` | **Friedman** omnibus + **Page's L** decreasing-trend, per model, on the `t2→t3→t4→t5(→t6v2)` ladder | "difficulty-graded" without the "ladder" wording (tests monotone trend directly) |
| `pairwise_tests.csv` | **Wilcoxon signed-rank** (paired by seed) + **rank-biserial** effect size + **Benjamini–Hochberg** FDR `q` | model-vs-model, adjacent-tier, and canonical-vs-func contrasts |
| `discrimination.csv` | per sub-score pooled spread + **Friedman across tiers** | "code track saturates (~0 spread, n.s.), `model_quality` carries the signal" |
| `weight_sensitivity.csv` | recompute `S_tc` under alternative weightings, re-rank cells, **Kendall τ** / Spearman / top-3 overlap vs default | **P4.2**: rankings are stable unless `model_quality` is dropped |

## Notes

- **Variable n is handled.** Paired tests use the per-comparison seed
  intersection; Friedman/Page use the complete seed-block intersection across the
  ladder tiers. `n` is reported everywhere. Runs unchanged on 5-, 10-, or
  mixed-seed data — re-run it the moment the 10-seed `design_data.json` lands.
- **Reproducible.** Bootstrap RNG is seeded (`--rng-seed`).
- **Weights** (`SUBSCORE_WEIGHTS` in the adapter) are verified to reproduce the
  stored `training_code_score` exactly; `stats_core.load_grid` fires a drift
  warning if that ever stops holding.
- **Adjust** the difficulty ladder (`_LADDER` / `_LADDER_EXT`), the func pairings,
  or the alternative weightings (`ALT_WEIGHTS`) in `training_code_stats.py`; the
  statistical machinery in `stats_core.py` stays untouched.

## Adding another benchmark

Write a new adapter (`hpc_stats.py`, `workflow_stats.py`, …) that builds a
`StatsConfig` for that grid and calls `sc.load_grid` → `sc.run_all` →
`sc.write_tables` / `sc.write_summary`. Only declare what the benchmark actually
has: set `ladders` / `func_pairs` only if there is a difficulty ordering (else
the trend/adjacency families are skipped), and `alt_weights` only to run the
weight-sensitivity. `condition_cols` is the axis that (with `model`) defines a
cell — e.g. `["prompt_style"]` for the hpc/workflow grids. No statistics code is
re-implemented.
