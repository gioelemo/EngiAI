"""Benchmark-agnostic statistics core for the evaluation grids.

This module holds the reusable machinery -- generic grid loading + the
statistical primitives + config-driven orchestration -- shared by every
per-benchmark stats adapter (``training_code_stats.py`` is the first). It is
**analysis-only**: it reads the per-seed ``design_data.json`` a grid already
produced and never re-runs or re-scores anything.

Why these methods (and not t-tests / ANOVA): benchmark scores are bounded
``[0, 1]`` and saturate at 1.0, so the data is non-normal -> **non-parametric**
tests + **bootstrap** CIs. ``seed`` is a shared blocking factor, so comparisons
are **paired by seed** (Friedman / Wilcoxon signed-rank / Page's L), which
roughly doubles power at small n. A crashed job is a real ``0`` (``job_completed
= 0``), not missing data.

An adapter supplies a :class:`StatsConfig` describing its benchmark (composite
column, sub-score weights, the condition axis that defines a "cell", an optional
difficulty ladder, alternative weightings) and calls :func:`run_all` +
:func:`write_summary`. Everything statistical lives here, once.
"""

from __future__ import annotations

import itertools
import json
import warnings
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DESIGN_DATA = "design_data.json"

# Pretty display labels; unknown ids pass through unchanged.
MODEL_LABELS: dict[str, str] = {
    "openai:gpt-5-mini": "gpt-5-mini",
    "google_genai:gemini-3-flash-preview": "gemini-3-flash",
    "ollama:qwen3.5:4b-q8_0": "qwen3.5-4b",
    "ollama:qwen3:4b-instruct-2507-q8_0": "qwen3-4b",
}

_ZERO_TOL = 1e-9  # below this two per-seed scores count as tied
_DRIFT_TOL = 1e-6  # composite recompute vs stored drift tolerance
_MIN_BOOT_N = 2  # need >= 2 distinct points to bootstrap
_MIN_TREATMENTS = 3  # Friedman / Page need >= 3 treatments (tiers)
_MIN_BLOCKS = 2  # ... and >= 2 seed-blocks
_SIG_Q = 0.05  # BH-adjusted significance threshold
_N_MODELS_FOR_PAIR = 2  # model-vs-model pairing needs exactly two models

# path layout under <grid>/models/: training-code adds an <algorithm> level.
_PATH_LEN_WITH_ALGO = 6  # model / problem / algorithm / style / rag / design_data.json
_PATH_LEN_NO_ALGO = 5  # model / problem / style / rag / design_data.json


# --- config -------------------------------------------------------------------


@dataclass
class StatsConfig:
    """Everything benchmark-specific the generic analysis needs.

    ``condition_cols`` are the row columns that, together with ``model``, define
    a *cell* (e.g. ``["tier", "verbosity"]`` for training-code, ``["prompt_style"]``
    for the workflow/hpc grids). ``replicate_cols`` are the columns that identify
    one paired replicate within a cell -- ``["seed"]`` for training-code, but the
    older grids replicate differently (hpc fixes the seed and varies the sample,
    so ``["example_id"]``; workflow varies both, so ``["seed", "example_id"]``).
    ``ladders`` are named difficulty orderings over ``ladder_col`` used by the
    trend test; leave empty to skip trend/adjacency. ``subscore_weights`` is
    optional: give it only when the composite is a fixed linear combination of
    the sub-scores (enables the drift guard + P4.2 weight-sensitivity); the hpc /
    workflow composites are not, so they leave it ``None``.
    """

    problem: str
    composite_col: str
    condition_cols: list[str]
    subscore_cols: list[str] = field(default_factory=list)
    subscore_weights: dict[str, float] | None = None
    replicate_cols: list[str] = field(default_factory=lambda: ["seed"])
    alt_weights: dict[str, dict[str, float]] = field(default_factory=dict)
    ladder_col: str | None = None
    ladders: dict[str, list[str]] = field(default_factory=dict)
    discrimination_ladder: list[str] | None = None
    func_pairs: list[tuple[str, str]] | None = None
    trend_scores: list[str] = field(
        default_factory=list
    )  # extra tracks beyond composite
    discrimination_scores: list[str] = field(
        default_factory=list
    )  # for the summary contrast
    quality_col: str | None = None  # focus sub-score summarised per cell
    graded_col: str | None = None  # bool "was this graded" companion of quality_col
    algorithm: str | None = None  # filter to one algorithm subtree (None = all)

    def __post_init__(self) -> None:
        # Default the sub-score column list to the weighted keys (training-code
        # style) so a linear-composite adapter need only give the weights.
        if not self.subscore_cols and self.subscore_weights:
            self.subscore_cols = list(self.subscore_weights)


# --- loading ------------------------------------------------------------------


def pretty_model(model_id: str) -> str:
    return MODEL_LABELS.get(model_id, model_id)


def _parse_cell_path(
    models_root: Path, path: Path
) -> tuple[str, str | None, str, str] | None:
    """(problem, algorithm|None, style, rag) parsed from a design_data.json path.

    The grid layout is ``models/<model>/<problem>/[<algorithm>/]<style>/<rag>/``;
    training-code inserts the extra ``<algorithm>`` level, the others do not.
    """
    rel = path.relative_to(models_root).parts
    if len(rel) == _PATH_LEN_WITH_ALGO:
        _model, problem, algorithm, style, rag, _ = rel
        return problem, algorithm, style, rag
    if len(rel) == _PATH_LEN_NO_ALGO:
        _model, problem, style, rag, _ = rel
        return problem, None, style, rag
    return None


def load_grid(
    grid_dir: Path, cfg: StatsConfig, extra_cols: Sequence[str] = ()
) -> pd.DataFrame:
    """Walk ``<grid>/models/**/design_data.json`` into one tidy long frame.

    One row per (model, *condition_cols, seed) for ``cfg.problem`` (and
    ``cfg.algorithm`` if set). Adds ``model`` (pretty), ``cell`` and a
    ``s_tc_recomputed`` drift guard; validates that the stored composite matches
    ``subscore_weights`` (a mismatch warns rather than fails).
    """
    columns = list(
        dict.fromkeys(
            [
                "model_id",
                "seed",
                *cfg.replicate_cols,
                *cfg.condition_cols,
                "algorithm",
                "prompt_style",
                cfg.composite_col,
                *cfg.subscore_cols,
                *([cfg.quality_col] if cfg.quality_col else []),
                *([cfg.graded_col] if cfg.graded_col else []),
                *extra_cols,
            ]
        )
    )
    # Training-code stores the grid under ``<grid>/models/``; the older grids
    # put the model dirs directly under the results dir, so auto-detect.
    models_root = grid_dir / "models" if (grid_dir / "models").is_dir() else grid_dir
    records: list[dict[str, object]] = []
    for path in sorted(models_root.rglob(DESIGN_DATA)):
        parsed = _parse_cell_path(models_root, path)
        if parsed is None:
            continue
        problem, algorithm, _style, rag = parsed
        if problem != cfg.problem:
            continue
        if cfg.algorithm is not None and algorithm != cfg.algorithm:
            continue
        for row in json.loads(path.read_text()):
            rec = {c: row.get(c) for c in columns}
            rec["rag"] = rag  # RAG condition from the path (no_rag/empty_rag/rag)
            records.append(rec)
    if not records:
        raise SystemExit(
            f"no {DESIGN_DATA} rows for problem={cfg.problem!r} (algorithm={cfg.algorithm!r}) under {models_root}"
        )

    df = pd.DataFrame.from_records(records)
    df["model"] = df["model_id"].map(pretty_model)
    df["cell"] = (
        df["model"] + " | " + df[cfg.condition_cols].astype(str).agg("-".join, axis=1)
    )
    # The paired-replicate key: a single column stays scalar (training-code seed);
    # multiple columns combine into a tuple (workflow (seed, example_id)).
    if len(cfg.replicate_cols) == 1:
        df["_replicate"] = df[cfg.replicate_cols[0]]
    else:
        df["_replicate"] = df[cfg.replicate_cols].apply(tuple, axis=1)
    # Warn loudly if the composite is missing anywhere. A crashed job is a real 0
    # (job_completed=0), so a NaN is NOT a failed trial. Two things produce one,
    # and they want different responses:
    #   * an UNSCORABLE trial -- no committed baseline for its (algorithm, seed),
    #     or an eval with no usable MMD. Legitimate, and diagnosable via
    #     model_quality_unscorable_reason. Commit the baseline and rescore.
    #   * a broken or absent field -- a bug.
    # Either way it would otherwise slip through the bootstrap degeneracy guard as
    # a silent NaN CI, so name the reasons when the column is present.
    n_missing = int(df[cfg.composite_col].isna().sum())
    if n_missing:
        reason_col = "model_quality_unscorable_reason"
        detail = ""
        if reason_col in df.columns:
            reasons = sorted(
                {
                    str(r)
                    for r in df.loc[df[cfg.composite_col].isna(), reason_col].dropna()
                }
            )
            detail = f" [{reason_col}: {', '.join(reasons)}]" if reasons else ""
        warnings.warn(
            f"{n_missing}/{len(df)} rows have a missing {cfg.composite_col}"
            f"{detail}. A failed trial scores a real 0, so this is either an "
            "UNSCORABLE trial (commit the baseline and rescore) or a broken "
            "field; those cells get NaN stats.",
            stacklevel=2,
        )
    # Drift guard only makes sense for a linear composite (subscore_weights given).
    if cfg.subscore_weights:
        df["s_tc_recomputed"] = reweight(df, cfg.subscore_weights)
        drift = (df["s_tc_recomputed"] - df[cfg.composite_col]).abs()
        if drift.max() > _DRIFT_TOL:
            warnings.warn(
                f"composite recompute drifts from stored {cfg.composite_col} by up to {drift.max():.2e} "
                "-- weights may have changed; reweighting still uses subscore_weights.",
                stacklevel=2,
            )
    return df


def reweight(df: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Weighted sum of the sub-score columns (the composite, under any weights)."""
    return sum(df[c] * w for c, w in weights.items())


def cell_series(df: pd.DataFrame, filters: dict[str, str], value_col: str) -> pd.Series:
    """Per-replicate values for the rows matching ``filters``, indexed by replicate.

    Grouping by ``_replicate`` collapses any duplicate rows for one replicate to
    their mean (a no-op when the replicate key is already unique per cell, which
    it is for every current grid), so paired alignment across cells is well-defined.
    """
    mask = pd.Series(data=True, index=df.index)
    for key, val in filters.items():
        mask &= df[key] == val
    return df[mask].groupby("_replicate")[value_col].mean().sort_index()


# --- statistical primitives ---------------------------------------------------


def bootstrap_ci(
    values: np.ndarray,
    statistic: Callable[..., float],
    n_boot: int,
    alpha: float,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Percentile bootstrap CI that respects the [0,1] bound and degenerate cells.

    A saturated cell (all values identical, e.g. every seed == 1.0) is a point
    mass: the CI is just that value. scipy would warn on it, so short-circuit.
    """
    if values.size < _MIN_BOOT_N or float(np.ptp(values)) <= _ZERO_TOL:
        v = float(values[0]) if values.size else float("nan")
        return v, v
    res = stats.bootstrap(
        (values,),
        statistic,
        n_resamples=n_boot,
        confidence_level=1.0 - alpha,
        method="percentile",
        random_state=rng,
    )
    return float(res.confidence_interval.low), float(res.confidence_interval.high)


@dataclass
class PairedResult:
    n: int
    statistic: float
    p: float
    rank_biserial: float  # +1 => first series higher, -1 => second higher
    note: str


def wilcoxon_paired(a: pd.Series, b: pd.Series) -> PairedResult:
    """Paired Wilcoxon signed-rank on the seed-aligned intersection of a, b.

    ``rank_biserial`` = (R+ - R-) / (R+ + R-) over non-zero differences
    (d = a - b): a bounded effect size whose sign says which series is higher.
    """
    common = sorted(set(a.index) & set(b.index))
    if not common:
        # No overlapping replicates: there is no paired data. Report NaN (not a
        # p=1.0 "tie") so the row is non-testable -- left NaN and excluded from
        # the BH family -- rather than masquerading as a valid null result.
        return PairedResult(
            0, float("nan"), float("nan"), float("nan"), "no common replicates"
        )
    av = a.loc[common].to_numpy(dtype=float)
    bv = b.loc[common].to_numpy(dtype=float)
    d = av - bv
    nz = np.abs(d) > _ZERO_TOL
    if not nz.any():
        return PairedResult(len(common), float("nan"), 1.0, 0.0, "all seeds tied")
    ranks = stats.rankdata(np.abs(d[nz]))
    r_plus = float(ranks[d[nz] > 0].sum())
    r_minus = float(ranks[d[nz] < 0].sum())
    rb = (r_plus - r_minus) / (r_plus + r_minus)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = stats.wilcoxon(av, bv, zero_method="wilcox", alternative="two-sided")
    return PairedResult(len(common), float(res.statistic), float(res.pvalue), rb, "")


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR-adjusted q-values for a family of p-values.

    Uses scipy's ``false_discovery_control`` (identical to statsmodels' ``fdr_bh``)
    so the module depends only on scipy/numpy/pandas -- no extra dependency.
    """
    return np.asarray(stats.false_discovery_control(pvals, method="bh"))


def friedman_page(
    matrix: np.ndarray, predicted_ranks: list[int]
) -> dict[str, float | str]:
    """Friedman omnibus + Page's L trend on a (blocks x treatments) matrix.

    ``predicted_ranks`` encodes the hypothesised ordering (for a *decreasing*
    trend with columns ordered easy->hard, pass ``[k, k-1, ..., 1]``). A fully
    saturated matrix (all equal) is undefined -> NaNs.
    """
    out: dict[str, float | str] = {"note": ""}  # keep the column present on every path
    if float(np.ptp(matrix)) <= _ZERO_TOL:
        return {
            "friedman_stat": float("nan"),
            "friedman_p": float("nan"),
            "page_L": float("nan"),
            "page_p": float("nan"),
            "note": "degenerate (all equal)",
        }
    with warnings.catch_warnings():
        # tie-heavy blocks make scipy's tie correction divide by zero -> NaN;
        # that NaN is handled downstream, so silence the benign RuntimeWarning.
        warnings.simplefilter("ignore")
        fr = stats.friedmanchisquare(*matrix.T)
    out["friedman_stat"] = float(fr.statistic)
    out["friedman_p"] = float(fr.pvalue)
    try:
        pg = stats.page_trend_test(
            matrix, ranked=False, predicted_ranks=predicted_ranks
        )
        out["page_L"] = float(pg.statistic)
        out["page_p"] = float(pg.pvalue)
    except ValueError as exc:  # too few blocks for the normal approx, etc.
        out["page_L"] = float("nan")
        out["page_p"] = float("nan")
        out["note"] = f"page: {exc}"
    return out


def _friedman_p(matrix: np.ndarray) -> float:
    """Friedman p-value with the benign tie-correction RuntimeWarning silenced."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(stats.friedmanchisquare(*matrix.T).pvalue)


def kendall_stability(
    default_scores: pd.Series, alt_scores: pd.Series, top_k: int = 3
) -> dict[str, float]:
    """Rank agreement between two cell-scorings: Kendall tau, Spearman, top-k overlap."""
    default_rank = default_scores.rank(ascending=False)
    alt_rank = alt_scores.rank(ascending=False)
    tau, _ = stats.kendalltau(default_rank, alt_rank.loc[default_rank.index])
    rho, _ = stats.spearmanr(default_rank, alt_rank.loc[default_rank.index])
    top_default = set(default_scores.sort_values(ascending=False).index[:top_k])
    top_alt = set(alt_scores.sort_values(ascending=False).index[:top_k])
    return {
        "kendall_tau": float(tau),
        "spearman_rho": float(rho),
        "topk_overlap": len(top_default & top_alt),
    }


def _ladder_matrix(
    df: pd.DataFrame, model: str, cfg: StatsConfig, tiers: list[str], value_col: str
) -> tuple[np.ndarray, list[int], list[str]]:
    """Complete seed-blocks x tiers matrix for the tiers actually present.

    Uses the seed intersection across the requested tiers so Friedman/Page see
    complete blocks. ``df`` is assumed pre-filtered to a single value of any
    condition col other than ``ladder_col`` (e.g. one verbosity).
    """
    if cfg.ladder_col is None:
        return np.empty((0, 0)), [], []
    series = {
        t: cell_series(df, {"model": model, cfg.ladder_col: t}, value_col)
        for t in tiers
    }
    series = {t: s for t, s in series.items() if not s.empty}
    tiers_used = [t for t in tiers if t in series]
    if len(tiers_used) < _MIN_TREATMENTS:
        return np.empty((0, 0)), [], tiers_used
    common = set.intersection(*(set(series[t].index) for t in tiers_used))
    seeds = sorted(common)
    mat = np.column_stack(
        [series[t].loc[seeds].to_numpy(dtype=float) for t in tiers_used]
    )
    return mat, seeds, tiers_used


# --- config-driven orchestration ----------------------------------------------


def _cell_rng(cell_key: str, rng_seed: int) -> np.random.Generator:
    """A bootstrap RNG derived from the cell identity, independent of other cells.

    So a cell's CI is reproducible and does not shift when another cell gains or
    loses seeds (crc32 is stable across runs, unlike the salted built-in hash).
    """
    return np.random.default_rng(
        zlib.crc32(cell_key.encode()) ^ (rng_seed & 0xFFFFFFFF)
    )


def _finite(series: pd.Series) -> np.ndarray:
    """Series -> float array with NaN / inf dropped (missing composites, etc.)."""
    arr = series.to_numpy(dtype=float)
    return arr[np.isfinite(arr)]


def per_cell_table(
    df: pd.DataFrame,
    cfg: StatsConfig,
    n_boot: int,
    alpha: float,
    rng_seed: int,
) -> pd.DataFrame:
    """n, mean, median and bootstrap CIs per cell (the table-caption upgrade)."""
    out: list[dict[str, object]] = []
    q_name = cfg.quality_col.replace("_score", "") if cfg.quality_col else None
    for keys, sub in df.groupby(["model", *cfg.condition_cols], sort=True):
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        # Per-cell uncertainty is intentionally bootstrapped over every raw
        # observation in the cell (the full trial spread), whereas the paired
        # tests align on replicate means via cell_series(). For the current grids
        # the replicate key is unique per cell so the two populations coincide; if
        # a cell ever holds >1 row per replicate they would differ by design.
        # Drop non-finite composites (load_grid warns about these): a cell that is
        # entirely missing gets NaN stats without hitting bootstrap/percentile,
        # which would otherwise raise a DegenerateDataWarning on all-NaN input.
        vals = _finite(sub[cfg.composite_col])
        rec: dict[str, object] = dict(
            zip(["model", *cfg.condition_cols], key_tuple, strict=True)
        )
        if vals.size == 0:
            nan = float("nan")
            rec.update(
                n=0,
                s_tc_mean=nan,
                s_tc_mean_ci_lo=nan,
                s_tc_mean_ci_hi=nan,
                s_tc_median=nan,
                s_tc_median_ci_lo=nan,
                s_tc_median_ci_hi=nan,
                s_tc_iqr=nan,
            )
        else:
            rng = _cell_rng(str(sub["cell"].iloc[0]), rng_seed)
            med_lo, med_hi = bootstrap_ci(vals, np.median, n_boot, alpha, rng)
            mean_lo, mean_hi = bootstrap_ci(vals, np.mean, n_boot, alpha, rng)
            rec.update(
                n=int(vals.size),
                s_tc_mean=float(np.mean(vals)),
                s_tc_mean_ci_lo=mean_lo,
                s_tc_mean_ci_hi=mean_hi,
                s_tc_median=float(np.median(vals)),
                s_tc_median_ci_lo=med_lo,
                s_tc_median_ci_hi=med_hi,
                s_tc_iqr=float(np.subtract(*np.percentile(vals, [75, 25]))),
            )
        if cfg.quality_col and q_name:
            q_vals = _finite(sub[cfg.quality_col])
            rec[f"{q_name}_mean"] = (
                float(np.mean(q_vals)) if q_vals.size else float("nan")
            )
            rec[f"{q_name}_std"] = (
                float(np.std(q_vals, ddof=1)) if q_vals.size > 1 else 0.0
            )
        if cfg.graded_col:
            rec["n_graded"] = int(sub[cfg.graded_col].fillna(False).sum())
        out.append(rec)
    return (
        pd.DataFrame(out)
        .sort_values(["model", *cfg.condition_cols])
        .reset_index(drop=True)
    )


def trend_tests(df: pd.DataFrame, cfg: StatsConfig) -> pd.DataFrame:
    """Friedman + Page's L decreasing-trend, per model x ladder x score track."""
    if not cfg.ladders:
        return pd.DataFrame()
    score_cols = {"s_tc": cfg.composite_col}
    score_cols.update({s.replace("_score", ""): s for s in cfg.trend_scores})
    out: list[dict[str, object]] = []
    for model in sorted(df["model"].unique()):
        for ladder_name, tiers in cfg.ladders.items():
            for score_name, col in score_cols.items():
                mat, _seeds, tiers_used = _ladder_matrix(df, model, cfg, tiers, col)
                if mat.shape[0] < _MIN_BLOCKS or mat.shape[1] < _MIN_TREATMENTS:
                    continue
                k = mat.shape[1]
                row: dict[str, object] = {
                    "model": model,
                    "ladder": ladder_name,
                    "score": score_name,
                    "tiers": ",".join(tiers_used),
                    "n_blocks": mat.shape[0],
                }
                row.update(friedman_page(mat, list(range(k, 0, -1))))
                out.append(row)
    return pd.DataFrame(out)


def _pair_row(
    family: str, group: str, contrast: str, r: PairedResult
) -> dict[str, object]:
    return {
        "family": family,
        "group": group,
        "contrast": contrast,
        "n_pairs": r.n,
        "wilcoxon_W": r.statistic,
        "p": r.p,
        "rank_biserial": r.rank_biserial,
        "note": r.note,
    }


def _paired(
    df: pd.DataFrame,
    labels: tuple[str, str, str],
    filt_a: dict[str, str],
    filt_b: dict[str, str],
    value_col: str,
) -> dict[str, object] | None:
    """One paired Wilcoxon between two seed-aligned cells, or None if either is empty.

    ``labels`` is ``(family, group, contrast)``.
    """
    a = cell_series(df, filt_a, value_col)
    b = cell_series(df, filt_b, value_col)
    if a.empty or b.empty:
        return None
    return _pair_row(*labels, wilcoxon_paired(a, b))


def _family_model(
    df: pd.DataFrame, cfg: StatsConfig, models: list[str]
) -> list[dict[str, object]]:
    """(a) every model pair at each ladder value (only the ladder axis varies).

    All pairs so a >2-model grid (the hpc/workflow grids have four) is covered;
    with two models this is the single pair, unchanged.
    """
    if cfg.ladder_col is None or len(models) < _N_MODELS_FOR_PAIR:
        return []
    lc = cfg.ladder_col
    rows = [
        _paired(
            df,
            ("model", f"{m1} vs {m2}", t),
            {"model": m1, lc: t},
            {"model": m2, lc: t},
            cfg.composite_col,
        )
        for m1, m2 in itertools.combinations(models, 2)
        for t in sorted(df[lc].unique())
    ]
    return [r for r in rows if r is not None]


def _family_adjacent(
    df: pd.DataFrame, cfg: StatsConfig, models: list[str]
) -> list[dict[str, object]]:
    """(b) adjacent difficulty tiers within a model."""
    if not cfg.discrimination_ladder or cfg.ladder_col is None:
        return []
    lc = cfg.ladder_col
    rows = [
        _paired(
            df,
            ("tier", model, f"{lo} vs {hi}"),
            {"model": model, lc: lo},
            {"model": model, lc: hi},
            cfg.composite_col,
        )
        for model in models
        for lo, hi in itertools.pairwise(cfg.discrimination_ladder)
    ]
    return [r for r in rows if r is not None]


def _family_func(
    df: pd.DataFrame, cfg: StatsConfig, models: list[str]
) -> list[dict[str, object]]:
    """(c) canonical vs functional tier within a model."""
    if not cfg.func_pairs or cfg.ladder_col is None:
        return []
    lc = cfg.ladder_col
    rows = [
        _paired(
            df,
            ("func", model, f"{canon} vs {func}"),
            {"model": model, lc: canon},
            {"model": model, lc: func},
            cfg.composite_col,
        )
        for model in models
        for canon, func in cfg.func_pairs
    ]
    return [r for r in rows if r is not None]


def pairwise_tests(df: pd.DataFrame, cfg: StatsConfig) -> pd.DataFrame:
    """Paired comparisons, BH-corrected together: model-vs-model, adjacent-tier, func."""
    models = sorted(df["model"].unique())
    rows = (
        _family_model(df, cfg, models)
        + _family_adjacent(df, cfg, models)
        + _family_func(df, cfg, models)
    )
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    testable = table["p"].notna()
    table["q_bh"] = np.nan
    if testable.any():
        table.loc[testable, "q_bh"] = bh_adjust(table.loc[testable, "p"].to_numpy())
    table["significant_q05"] = table["q_bh"] < _SIG_Q
    return table


def discrimination(df: pd.DataFrame, cfg: StatsConfig) -> pd.DataFrame:
    """Per model+sub-score: spread across the ladder + Friedman across tiers.

    Backs "which dimension carries the signal" -- e.g. a code track pinned at 1.0
    (~0 spread, n.s.) vs a model-quality track that actually varies.
    """
    ladder = cfg.discrimination_ladder
    if not ladder:
        return pd.DataFrame()
    score_cols = {"s_tc": cfg.composite_col}
    score_cols.update({c.replace("_score", ""): c for c in cfg.subscore_cols})
    out: list[dict[str, object]] = []
    for model in sorted(df["model"].unique()):
        for name, col in score_cols.items():
            mat, _seeds, tiers_used = _ladder_matrix(df, model, cfg, ladder, col)
            if mat.size == 0:
                continue
            degenerate = float(np.ptp(mat)) <= _ZERO_TOL
            fr_p = float("nan")
            if (
                not degenerate
                and mat.shape[1] >= _MIN_TREATMENTS
                and mat.shape[0] >= _MIN_BLOCKS
            ):
                fr_p = _friedman_p(mat)
            out.append(
                {
                    "model": model,
                    "score": name,
                    "tiers": ",".join(tiers_used),
                    "grand_mean": float(mat.mean()),
                    "pooled_std": float(mat.std(ddof=1)),
                    "friedman_p_across_tiers": fr_p,
                    "saturated": degenerate,
                }
            )
    return pd.DataFrame(out)


def weight_sensitivity(df: pd.DataFrame, cfg: StatsConfig) -> pd.DataFrame:
    """Rank cells by mean composite under each weighting; Kendall tau vs default.

    High tau (+ identical top cells) => the qualitative conclusions do not hinge
    on the exact weights.
    """
    if not cfg.alt_weights or not cfg.subscore_weights:
        return pd.DataFrame()
    subscore_cols = list(cfg.subscore_weights)
    cell_sub = df.groupby("cell")[subscore_cols].mean()

    def score_under(weights: dict[str, float]) -> pd.Series:
        return sum(cell_sub[c] * w for c, w in weights.items())

    default = score_under(cfg.subscore_weights)
    out: list[dict[str, object]] = []
    for name, weights in cfg.alt_weights.items():
        s = kendall_stability(default, score_under(weights))
        out.append(
            {
                "weighting": name,
                "kendall_tau_vs_default": s["kendall_tau"],
                "spearman_rho_vs_default": s["spearman_rho"],
                "top3_overlap": int(s["topk_overlap"]),
                "n_cells": int(cell_sub.shape[0]),
            }
        )
    return (
        pd.DataFrame(out).sort_values("kendall_tau_vs_default").reset_index(drop=True)
    )


def run_all(
    df: pd.DataFrame,
    cfg: StatsConfig,
    n_boot: int,
    alpha: float,
    rng_seed: int,
) -> dict[str, pd.DataFrame]:
    """Every analysis the config enables, keyed by output-file stem."""
    return {
        "per_cell_ci": per_cell_table(df, cfg, n_boot, alpha, rng_seed),
        "trend_tests": trend_tests(df, cfg),
        "pairwise_tests": pairwise_tests(df, cfg),
        "discrimination": discrimination(df, cfg),
        "weight_sensitivity": weight_sensitivity(df, cfg),
    }


# --- reporting ----------------------------------------------------------------


def write_summary(
    out_dir: Path,
    tables: dict[str, pd.DataFrame],
    cfg: StatsConfig,
    title: str,
    alpha: float = 0.05,
) -> str:
    """Human-readable headline + paste-ready sentences for the paper.

    The replicate label and CI level are derived from the config / ``alpha`` so
    the pasted sentences stay correct across adapters (the hpc / workflow n is
    per sample, not per seed) and non-default confidence levels.
    """
    per_cell = tables["per_cell_ci"]
    trend = tables["trend_tests"]
    pair = tables["pairwise_tests"]
    disc = tables["discrimination"]
    wsens = tables["weight_sensitivity"]
    ladder_label = "-".join(cfg.condition_cols)
    rep_label = "+".join(
        cfg.replicate_cols
    )  # "seed" | "example_id" | "seed+example_id"
    ci_pct = f"{100 * (1 - alpha):.0f}%"

    lines: list[str] = [f"# {title}\n"]
    n_range = (
        f"{per_cell['n'].min()}-{per_cell['n'].max()}" if not per_cell.empty else "?"
    )
    lines.append(f"Cells: {len(per_cell)} | n per cell ({rep_label}): {n_range}\n")

    lines.append(
        f"## P4.1 -- uncertainty (bootstrap {ci_pct} CI on median composite)\n"
    )
    for _, r in per_cell.iterrows():
        cond = "-".join(str(r[c]) for c in cfg.condition_cols)
        lines.append(
            f"- {r['model']} {cond}: median {r['s_tc_median']:.3f} [{r['s_tc_median_ci_lo']:.3f}, {r['s_tc_median_ci_hi']:.3f}] (n={int(r['n'])})"
        )

    if not trend.empty:
        lines.append("\n## P4.1 -- difficulty trend (Page's L, decreasing = graded)\n")
        for _, r in trend[trend["score"] == "s_tc"].iterrows():
            lines.append(
                f"- {r['model']} [{r['ladder']}: {r['tiers']}]: Page L={r['page_L']:.1f}, p={r['page_p']:.3g}; Friedman p={r['friedman_p']:.3g}"
            )

    if not pair.empty:
        lines.append("\n## P4.1 -- pairwise (Wilcoxon signed-rank, BH-corrected)\n")
        for _, r in pair.iterrows():
            sig = "*" if bool(r.get("significant_q05")) else " "
            lines.append(
                f"- [{r['family']}] {r['group']} / {r['contrast']}: rank-biserial={r['rank_biserial']:+.2f}, p={r['p']:.3g}, q={r['q_bh']:.3g} {sig} (n={int(r['n_pairs'])})"
            )

    if not disc.empty and cfg.discrimination_scores:
        lines.append(
            "\n## P4.1 -- discrimination (which sub-score carries the signal)\n"
        )
        for model in sorted(disc["model"].unique()):
            sub = disc[disc["model"] == model]
            for score in cfg.discrimination_scores:
                name = score.replace("_score", "")
                row = sub[sub["score"] == name]
                if not row.empty:
                    rr = row.iloc[0]
                    lines.append(
                        f"- {model} {name}: pooled std={rr['pooled_std']:.3f}, Friedman-across-tiers p={rr['friedman_p_across_tiers']:.3g}, saturated={bool(rr['saturated'])}"
                    )

    if not wsens.empty:
        lines.append(
            "\n## P4.2 -- weight sensitivity (Kendall tau of cell ranking vs default)\n"
        )
        for _, r in wsens.iterrows():
            lines.append(
                f"- {r['weighting']}: tau={r['kendall_tau_vs_default']:.3f}, rho={r['spearman_rho_vs_default']:.3f}, top3-overlap={int(r['top3_overlap'])}/3"
            )
        worst = wsens.iloc[0]
        lines.append(
            f"\nMin Kendall tau across all alternative weightings: {worst['kendall_tau_vs_default']:.3f} ({worst['weighting']})."
        )

    _ = ladder_label  # reserved for future multi-axis summaries
    text = "\n".join(lines) + "\n"
    (out_dir / "SUMMARY.md").write_text(text)
    return text


def write_tables(out_dir: Path, tables: dict[str, pd.DataFrame]) -> None:
    """Write each non-empty analysis to ``<stem>.csv`` under ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if not table.empty:
            table.to_csv(out_dir / f"{name}.csv", index=False)
