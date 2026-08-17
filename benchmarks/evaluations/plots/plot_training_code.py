"""Figures for the ``training_code_beams2d`` benchmark grid.

The generic plot suite (``utils.load_data`` + ``run_all``) cannot discover
training-code cells: its directory walker expects
``models/<model>/<problem>/<style>/<rag>`` but training-code adds an extra
``<algorithm>`` level (``.../training_code_beams2d/cgan_cnn_2d/<style>/no_rag/``)
and the styles (``t2-terse`` ...) are not in ``KNOWN_PROMPT_STYLES``. So this
module loads the grid itself and reuses ``utils`` only for styling
(``setup_style`` / ``save_figure`` / palette / model labels).

Two data sources per cell:
  * ``design_data.json``        -- per-trial (one row/seed): training_code_score,
    the six ``*_passed`` dimensions, resolved_at_k / submit_count, tool_* counts.
  * ``hpc_global_metrics.json`` -- per-cell agent+baseline MMD/DPP/viol
    (``global_averages`` + ``per_seed_metrics``).

Run standalone:
    python benchmarks/evaluations/plots/plot_training_code.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import NoReturn

import matplotlib

matplotlib.use("Agg")  # headless rendering

import sys

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from benchmarks.evaluations.plots.utils import (
    COLOR_PALETTE,
    COLUMN_WIDTH,
    FULL_WIDTH,
    OUTPUT_DIR,
    PLOT_STYLE,
    _get_model_label,
    reject_unscorable,
    save_figure,
    setup_style,
)

# Which problem's grid to plot. Override to render a second problem, e.g.
# ``TC_PROBLEM=training_code_photonics2d python plot_training_code.py`` (figures +
# results are read/written under a per-problem subtree via ``PROBLEM`` below).
PROBLEM = os.environ.get("TC_PROBLEM", "training_code_beams2d")
# Which per-algorithm results subtree to plot. Override to render a second
# algorithm's grid, e.g. ``TC_ALGORITHM=diffusion_2d_cond python plot_training_code.py``
# (figures land under a per-algorithm output dir via ``_out_dir``).
ALGORITHM = os.environ.get("TC_ALGORITHM", "cgan_cnn_2d")
# Grid to read. Override for the 10-seed grid, e.g.
# ``TC_RESULTS_MODELS=.../results/grid_100ep/models python plot_training_code.py``.
RESULTS_MODELS = Path(
    os.environ.get(
        "TC_RESULTS_MODELS", str(Path(__file__).parent.parent / "results" / "models")
    )
)

TIERS = ["t2", "t3", "t4", "t4-func", "t5", "t5-func", "t6v2"]
VERBOSITIES = ["terse", "verbose"]
# Short axis labels for the tiers.
_TIER_LABELS = {
    "t2": "T2",
    "t3": "T3",
    "t4": "T4",
    "t4-func": "T4-f",
    "t5": "T5",
    "t5-func": "T5-f",
    "t6v2": "T6v2",
}

# (column, short label) for the six weighted scorer dimensions.
DIMENSIONS = [
    ("model_quality_passed", "Model\nquality"),
    ("code_quality_passed", "Code"),
    ("job_completed", "Job"),
    ("dryrun_passed", "Dry-run"),
    ("syntax_valid", "Syntax"),
    ("slurm_accepted", "SLURM"),
]

# Stable model display order + colours (agent grey reserved for baseline).
BASELINE_COLOR = "#888888"

# Thresholds (named to keep them out of inline comparisons).
_FULL_PASS = 0.99  # model_quality pass-rate counted as "all loadable"
_ZERO_PASS = 0.01  # ... as "none loadable" (eval-contract-violated)
_WEAK_MMD_MARGIN = 0.1  # agent MMD this far above baseline -> "weak-MMD"
_MIN_BOX_POINTS = 2  # min per-seed points to draw a box
_TXT_LO, _TXT_HI = 0.25, 0.85  # heatmap cell value range that uses black text
_RNG = np.random.default_rng(0)  # deterministic jitter for strip overlays


def _out_dir() -> Path:
    d = OUTPUT_DIR / PROBLEM / ALGORITHM
    d.mkdir(parents=True, exist_ok=True)
    return d


def _model_order(models: list[str]) -> list[str]:
    """GPT first, Gemini second, then alphabetical -- stable across figures."""
    return sorted(models, key=lambda m: (0 if "gpt" in m.lower() else 1, m.lower()))


def _model_colors(models: list[str]) -> dict[str, str]:
    return {m: COLOR_PALETTE[i % len(COLOR_PALETTE)] for i, m in enumerate(models)}


def _parse_cell_style(style: str) -> tuple[str, str] | None:
    """(tier, verbosity) for a canonical grid cell, else None.

    Skips archived/odd dirs (e.g. ``t4-verbose_pre_rerun_n4``) -- whose design rows
    still carry ``verbosity="verbose"`` and would otherwise leak into (tier,verbosity)
    plots while being absent from style-keyed ones.
    """
    if "-" not in style:
        return None
    tier, verbosity = style.rsplit(
        "-", 1
    )  # verbosity is the last segment (t4-func-terse)
    if tier not in TIERS or verbosity not in VERBOSITIES:
        return None
    return tier, verbosity


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_trials() -> pd.DataFrame:
    """One row per (model, style, seed) across every grid cell."""
    rows: list[dict] = []
    if not RESULTS_MODELS.exists():
        return pd.DataFrame()
    for model_dir in sorted(RESULTS_MODELS.iterdir()):
        algo_dir = model_dir / PROBLEM / ALGORITHM
        if not algo_dir.is_dir():
            continue
        model = _get_model_label(model_dir.name)
        for style_dir in sorted(algo_dir.iterdir()):
            style = style_dir.name
            parsed = _parse_cell_style(style)
            if parsed is None:
                continue
            tier, verbosity = parsed
            dd = style_dir / "no_rag" / "design_data.json"
            if not dd.exists():
                continue
            try:
                data = json.loads(dd.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            # This module produces the figures actually in the paper, so it is the
            # sink that matters most. Everything downstream aggregates through
            # pandas, which drops NaN silently -- .dropna().mean() at :218/:325,
            # bare .mean() at :381/:664 -- and fig_summary_table is worse than a
            # silent shrink: it divides model_quality_passed by len(g) while
            # averaging training_code_score over the survivors, printing two
            # different Ns in one row. Refuse the cell instead.
            reject_unscorable(data, dd)
            for rec in data:
                row = dict(rec)
                row["model"] = model
                row["style"] = style
                row["tier"] = tier  # canonical (from dir), not row conditions
                row["verbosity"] = verbosity
                rows.append(row)
    return pd.DataFrame(rows)


def load_cells() -> dict[tuple[str, str], dict]:
    """Map (model, style) -> parsed hpc_global_metrics.json (agent + baseline)."""
    cells: dict[tuple[str, str], dict] = {}
    if not RESULTS_MODELS.exists():
        return cells
    for model_dir in sorted(RESULTS_MODELS.iterdir()):
        algo_dir = model_dir / PROBLEM / ALGORITHM
        if not algo_dir.is_dir():
            continue
        model = _get_model_label(model_dir.name)
        for style_dir in sorted(algo_dir.iterdir()):
            style = style_dir.name
            if _parse_cell_style(style) is None:
                continue
            hg = style_dir / "no_rag" / "hpc_global_metrics.json"
            if not hg.exists():
                continue
            try:
                cells[(model, style)] = json.loads(hg.read_text())
            except (json.JSONDecodeError, OSError):
                continue
    return cells


# --------------------------------------------------------------------------- #
# Figure 1 -- headline grid: training_code_score by tier x verbosity x model
# --------------------------------------------------------------------------- #
def fig_score_grid(df: pd.DataFrame, outdir: Path) -> None:
    setup_style()
    models = _model_order(df["model"].unique().tolist())
    colors = _model_colors(models)
    # All cells on one axis (grouped by tier) so the two models sit side by side at
    # every cell -- a direct model comparison, while tiers + terse/verbose read L->R.
    styles = [f"{t}-{v}" for t in TIERS for v in VERBOSITIES]
    n_v = len(VERBOSITIES)
    x = np.arange(len(styles))
    width = 0.8 / max(len(models), 1)
    offset = width * (len(models) - 1) / 2
    fig, ax = plt.subplots(figsize=PLOT_STYLE["figsize_full_width_tall"])
    for i, m in enumerate(models):
        means, stds = [], []
        for s in styles:
            vals = df[(df["model"] == m) & (df["style"] == s)][
                "training_code_score"
            ].dropna()
            means.append(vals.mean() if len(vals) else np.nan)
            stds.append(vals.std() if len(vals) > 1 else 0.0)
        ax.bar(
            x + i * width,
            means,
            width,
            yerr=stds,
            capsize=2,
            label=m,
            color=colors[m],
            alpha=0.9,
            error_kw={"linewidth": 0.6},
        )
    ax.axhline(1.0, ls=":", color="gray", lw=0.6)
    # faint divider between tier groups
    for k in range(1, len(TIERS)):
        ax.axvline(k * n_v - 0.5 + offset, color="#dddddd", lw=0.8, zorder=0)
    ax.set_xticks(x + offset)
    ax.set_xticklabels(
        [f"{t.upper()}\n{v}" for t in TIERS for v in VERBOSITIES], fontsize=6
    )
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("training\\_code\\_score")
    ax.legend(loc="lower left", frameon=True, ncol=len(models))
    fig.tight_layout()
    save_figure(fig, "tc_score_grid.png", outdir)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 1b -- per-seed model-quality violins (the figure used in the paper)
# --------------------------------------------------------------------------- #
def fig_model_quality(df: pd.DataFrame, outdir: Path) -> None:
    """Violin of per-seed graded model quality by tier (paper: ``tc_model_quality``).

    One violin per (tier, model) with an inner median/IQR box and the individual
    seeds overlaid as points. This is the figure the paper uses; the bar view
    (:func:`fig_score_grid`) is kept as an alternative to choose between later.
    """
    setup_style()
    models = _model_order(df["model"].unique().tolist())
    sub = df[(df["verbosity"] == "terse") & (df["tier"].isin(TIERS))].copy()
    if sub.empty:
        return
    sub["tier_label"] = sub["tier"].map(_TIER_LABELS)
    order = [_TIER_LABELS[t] for t in TIERS if t in set(sub["tier"])]
    palette = _model_colors(models)
    fig, ax = plt.subplots(figsize=PLOT_STYLE["figsize_full_width"])
    sns.violinplot(
        data=sub,
        x="tier_label",
        y="model_quality_score",
        hue="model",
        order=order,
        hue_order=models,
        palette=palette,
        inner="box",
        density_norm="width",
        cut=0,
        linewidth=0.7,
        ax=ax,
    )
    sns.stripplot(
        data=sub,
        x="tier_label",
        y="model_quality_score",
        hue="model",
        order=order,
        hue_order=models,
        dodge=True,
        size=2.2,
        jitter=0.12,
        palette=dict.fromkeys(models, "black"),
        alpha=0.45,
        ax=ax,
        legend=False,
    )
    ax.axhline(1.0, ls=":", color="gray", lw=0.6)
    ax.set_ylim(-0.04, 1.06)
    ax.set_xlabel("tier")
    ax.set_ylabel("graded model quality")
    ax.legend(title="", loc="lower left", fontsize=6, ncol=len(models))
    fig.tight_layout()
    save_figure(fig, "tc_model_quality.png", outdir)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 1c -- canonical vs functional model quality (paper: tc_two_track)
# --------------------------------------------------------------------------- #
def fig_two_track(df: pd.DataFrame, outdir: Path) -> None:
    """Canonical vs functional model quality for T4/T5 (paper: ``tc_two_track``).

    A slopegraph: for each model and each of T4/T5, a segment from the canonical
    score to the functional-track score. The functional track rescues load-contract
    failures (GPT-5-mini T4) and exposes sampler collapse (GPT-5-mini T5).
    """
    setup_style()
    models = _model_order(df["model"].unique().tolist())
    colors = _model_colors(models)
    sub = df[df["verbosity"] == "terse"]
    pairs = [("t4", "t4-func", "T4", "-"), ("t5", "t5-func", "T5", "--")]

    def _mq(model: str, tier: str) -> float:
        vals = sub[(sub["model"] == model) & (sub["tier"] == tier)][
            "model_quality_score"
        ].dropna()
        return float(vals.mean()) if len(vals) else float("nan")

    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 1.75))
    for m in models:
        for canon, func, lab, ls in pairs:
            c, f = _mq(m, canon), _mq(m, func)
            if np.isnan(c) or np.isnan(f):
                continue
            ax.plot(
                [0, 1],
                [c, f],
                marker="o",
                ms=4,
                lw=1.4,
                ls=ls,
                color=colors[m],
                label=f"{m} {lab}",
            )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Canonical", "Functional"])
    ax.set_xlim(-0.15, 1.15)
    ax.set_ylim(-0.04, 1.06)
    ax.set_ylabel("graded model quality")
    # Legend as a compact 2-column row above the axes, so it never overlaps the
    # slopes (the old center-left placement sat on top of the lines).
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        fontsize=6,
        frameon=False,
        columnspacing=1.2,
        handlelength=1.6,
        handletextpad=0.4,
        borderaxespad=0.1,
    )
    fig.tight_layout()
    save_figure(fig, "tc_two_track.png", outdir)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 2 -- six-dimension pass-rate heatmap (composite hides model_quality)
# --------------------------------------------------------------------------- #
def fig_dimension_heatmap(df: pd.DataFrame, outdir: Path) -> None:
    setup_style()
    models = _model_order(df["model"].unique().tolist())
    labels, matrix = [], []
    for m in models:
        for t in TIERS:
            for v in VERBOSITIES:
                g = df[(df["model"] == m) & (df["tier"] == t) & (df["verbosity"] == v)]
                if g.empty:
                    continue
                labels.append(f"{m}  {t.upper()}-{v}")
                matrix.append([float(g[col].mean()) for col, _ in DIMENSIONS])
    if not matrix:
        return
    mat = np.array(matrix)
    fig_h = max(2.2, 0.26 * len(labels) + 0.9)
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH * 1.9, fig_h))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(DIMENSIONS)))
    ax.set_xticklabels([d[1] for d in DIMENSIONS], fontsize=6)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=6)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(
                j,
                i,
                f"{mat[i, j]:.1f}",
                ha="center",
                va="center",
                fontsize=5,
                color="black" if _TXT_LO < mat[i, j] < _TXT_HI else "white",
            )
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("pass rate (n=5)", fontsize=6)
    cb.ax.tick_params(labelsize=5)
    ax.set_title(
        "Per-dimension pass rate", fontsize=PLOT_STYLE["font_sizes"]["axes_title"]
    )
    fig.tight_layout()
    save_figure(fig, "tc_dimension_heatmap.png", outdir)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 2b -- simplified eval: two tracks (pipeline vs model quality) x cells
# --------------------------------------------------------------------------- #
def fig_eval_two_track(df: pd.DataFrame, outdir: Path) -> None:
    """Collapse the 6-dimension heatmap to two tracks.

    Top row = "did the training job complete" (the agent's code ran end-to-end);
    bottom row = "is the trained model usable" (model_quality). Both are exact x/5
    fractions, so every 1.0 cell renders the identical green -- unlike a mean of the
    five code/pipeline dims, which yields values like 0.96 that round to "1.0" but
    shade slightly differently.
    """
    setup_style()
    models = _model_order(df["model"].unique().tolist())
    rows: list[list[float]] = []
    labels: list[str] = []
    for m in models:
        short = "GPT" if "gpt" in m.lower() else "Gem"
        for t in TIERS:
            for v in VERBOSITIES:
                g = df[(df["model"] == m) & (df["tier"] == t) & (df["verbosity"] == v)]
                if g.empty:
                    continue
                rows.append(
                    [
                        float(g["job_completed"].mean()),
                        float(g["model_quality_passed"].mean()),
                    ]
                )
                labels.append(f"{short}\n{t.upper()}-{v[0]}")
    if not rows:
        return
    mat = np.array(rows).T  # 2 x N
    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 2.0))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(
        ["Code runs\n(job done)", "Model quality\n(usable)"], fontsize=6.5
    )
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(
                j,
                i,
                f"{mat[i, j]:.1f}",
                ha="center",
                va="center",
                fontsize=5,
                color="black" if _TXT_LO < mat[i, j] < _TXT_HI else "white",
            )
    ax.axvline(len(labels) / 2 - 0.5, color="white", lw=2.5)  # split the two models
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("pass rate (n=5)", fontsize=6)
    cb.ax.tick_params(labelsize=5)
    ax.set_title(
        "Code runs almost everywhere; model quality is the bottleneck (red at T4)",
        fontsize=PLOT_STYLE["font_sizes"]["axes_title"],
    )
    fig.tight_layout()
    save_figure(fig, "tc_eval_two_track.png", outdir)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 3 -- self-correction: submit_count + resolved@k
# --------------------------------------------------------------------------- #
def fig_self_correction(df: pd.DataFrame, outdir: Path) -> None:
    setup_style()
    models = _model_order(df["model"].unique().tolist())
    colors = _model_colors(models)
    fig, axes = plt.subplots(1, 2, figsize=PLOT_STYLE["figsize_full_width"])

    # Panel A: mean submit_count per (model x tier) -- persistence.
    ax = axes[0]
    width = 0.8 / max(len(models), 1)
    x = np.arange(len(TIERS))
    for i, m in enumerate(models):
        means = [
            df[(df["model"] == m) & (df["tier"] == t)]["submit_count"].mean()
            for t in TIERS
        ]
        ax.bar(x + i * width, means, width, label=m, color=colors[m], alpha=0.9)
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels([t.upper() for t in TIERS])
    ax.set_xlabel("Tier")
    ax.set_ylabel("mean submit count")
    ax.set_title("Persistence", fontsize=PLOT_STYLE["font_sizes"]["axes_title"])
    ax.legend(loc="upper left", frameon=True)

    # Panel B: resolved@k curve at T4 (the discriminating tier).
    ax = axes[1]
    ks = [1, 2, 3]
    for m in models:
        g = df[(df["model"] == m) & (df["tier"] == "t4")]
        if g.empty:
            continue
        ys = [g[f"resolved_at_{k}"].mean() for k in ks]
        ax.plot(ks, ys, marker="o", label=m, color=colors[m], lw=1.2, markersize=4)
    ax.set_xticks(ks)
    ax.set_xlabel("budget $k$ (full submits)")
    ax.set_ylabel("resolved@$k$ (T4)")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(
        "Resolution vs budget", fontsize=PLOT_STYLE["font_sizes"]["axes_title"]
    )
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    save_figure(fig, "tc_self_correction.png", outdir)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 4 -- MMD vs baseline (global averages, agent vs engiopt reference)
# --------------------------------------------------------------------------- #
def fig_mmd_baseline(cells: dict[tuple[str, str], dict], outdir: Path) -> None:
    setup_style()
    labels: list[str] = []
    agent: list[float] = []
    agent_std: list[float] = []
    base: list[float] = []
    base_std: list[float] = []
    for (model, style), d in sorted(cells.items()):
        a = (d.get("agent") or {}).get("global_averages") or {}
        b = (d.get("baseline") or {}).get("global_averages") or {}
        if a.get("avg_MMD") is None:
            continue
        labels.append(f"{model}\n{style}")
        agent.append(float(a["avg_MMD"]))
        agent_std.append(float(a.get("std_MMD") or 0.0))
        base.append(
            float(b["avg_MMD"]) if b.get("avg_MMD") is not None else float("nan")
        )
        base_std.append(float(b.get("std_MMD") or 0.0))
    if not labels:
        return
    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(
        figsize=(
            max(FULL_WIDTH, 0.7 * len(labels)),
            PLOT_STYLE["figsize_full_width"][1],
        )
    )
    ax.bar(
        x - w / 2,
        agent,
        w,
        yerr=agent_std,
        capsize=2,
        label="agent",
        color=COLOR_PALETTE[0],
        alpha=0.9,
        error_kw={"linewidth": 0.6},
    )
    ax.bar(
        x + w / 2,
        base,
        w,
        yerr=base_std,
        capsize=2,
        label="baseline (engiopt)",
        color=BASELINE_COLOR,
        alpha=0.9,
        error_kw={"linewidth": 0.6},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=5)
    ax.set_ylabel("MMD (lower = better)")
    ax.set_title(
        "Model quality vs baseline", fontsize=PLOT_STYLE["font_sizes"]["axes_title"]
    )
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    save_figure(fig, "tc_mmd_vs_baseline.png", outdir)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 5 -- per-seed MMD variance box (terse high-variance vs verbose tight)
# --------------------------------------------------------------------------- #
def fig_mmd_variance(cells: dict[tuple[str, str], dict], outdir: Path) -> None:
    setup_style()
    series, labels = [], []
    baseline_vals: list[float] = []
    for (model, style), d in sorted(cells.items()):
        per_seed = (d.get("agent") or {}).get("per_seed_metrics") or []
        mmds = [s["MMD"] for s in per_seed if s.get("MMD") is not None]
        if len(mmds) < _MIN_BOX_POINTS:
            continue
        series.append(mmds)
        labels.append(f"{model}\n{style}")
        b_seed = (d.get("baseline") or {}).get("per_seed_metrics") or []
        baseline_vals.extend(s["MMD"] for s in b_seed if s.get("MMD") is not None)
    if not series:
        return
    fig, ax = plt.subplots(
        figsize=(
            max(FULL_WIDTH, 0.7 * len(labels)),
            PLOT_STYLE["figsize_full_width"][1],
        )
    )
    bp = ax.boxplot(series, patch_artist=True, widths=0.6)
    for patch in bp["boxes"]:
        patch.set_facecolor(COLOR_PALETTE[0])
        patch.set_alpha(0.55)
    for s_i, vals in enumerate(series, start=1):
        ax.scatter(
            np.full(len(vals), s_i) + _RNG.uniform(-0.08, 0.08, len(vals)),
            vals,
            s=6,
            color="black",
            zorder=3,
        )
    if baseline_vals:
        ax.axhline(
            float(np.mean(baseline_vals)),
            ls="--",
            color=BASELINE_COLOR,
            lw=0.8,
            label="baseline mean MMD",
        )
        ax.legend(loc="upper right", frameon=True)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=5)
    ax.set_ylabel("MMD per seed")
    ax.set_title(
        "Model-quality variance", fontsize=PLOT_STYLE["font_sizes"]["axes_title"]
    )
    fig.tight_layout()
    save_figure(fig, "tc_mmd_variance.png", outdir)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 7 -- tool-use churn (write/validate excess), per model x tier
# --------------------------------------------------------------------------- #
def fig_tool_use(df: pd.DataFrame, outdir: Path) -> None:
    setup_style()
    models = _model_order(df["model"].unique().tolist())
    colors = _model_colors(models)
    fig, ax = plt.subplots(figsize=PLOT_STYLE["figsize_full_width"])
    width = 0.8 / max(len(models), 1)
    x = np.arange(len(TIERS))
    col = "total_tools" if "total_tools" in df.columns else None
    if col is None:
        plt.close(fig)
        return
    for i, m in enumerate(models):
        means = [df[(df["model"] == m) & (df["tier"] == t)][col].mean() for t in TIERS]
        ax.bar(x + i * width, means, width, label=m, color=colors[m], alpha=0.9)
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels([t.upper() for t in TIERS])
    ax.set_xlabel("Tier")
    ax.set_ylabel("mean total tool calls")
    ax.set_title("Tool-use effort", fontsize=PLOT_STYLE["font_sizes"]["axes_title"])
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    save_figure(fig, "tc_tool_use.png", outdir)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Table 6 -- per-cell summary + failure-mode (CSV + LaTeX)
# --------------------------------------------------------------------------- #
def _failure_class(
    model_q_rate: float, mmd: float | None, baseline_mmd: float | None
) -> str:
    if model_q_rate >= _FULL_PASS:
        if (
            mmd is not None
            and baseline_mmd is not None
            and mmd > baseline_mmd + _WEAK_MMD_MARGIN
        ):
            return "weak-MMD"  # loadable but worse than baseline (verbosity-agnostic)
        return "clean"
    if model_q_rate <= _ZERO_PASS:
        return "eval-contract-violated"
    return "partial"


def make_summary_table(
    df: pd.DataFrame, cells: dict[tuple[str, str], dict], outdir: Path
) -> pd.DataFrame:
    models = _model_order(df["model"].unique().tolist())
    rows = []
    for m in models:
        for t in TIERS:
            for v in VERBOSITIES:
                style = f"{t}-{v}"
                g = df[(df["model"] == m) & (df["style"] == style)]
                if g.empty:
                    continue
                cell = cells.get((m, style), {})
                a = (cell.get("agent") or {}).get("global_averages") or {}
                b = (cell.get("baseline") or {}).get("global_averages") or {}
                mmd = a.get("avg_MMD")
                bmmd = b.get("avg_MMD")
                mq_rate = float(g["model_quality_passed"].mean())
                rows.append(
                    {
                        "model": m,
                        "cell": style,
                        "tc_score": round(float(g["training_code_score"].mean()), 2),
                        "model_q": f"{round(mq_rate * len(g))}/{len(g)}",
                        "avg_MMD": None if mmd is None else round(mmd, 3),
                        "base_MMD": None if bmmd is None else round(bmmd, 3),
                        "avg_sub": round(float(g["submit_count"].mean()), 1),
                        "resolved@3": round(float(g["resolved_at_3"].mean()), 2),
                        "failure": _failure_class(mq_rate, mmd, bmmd),
                    }
                )
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    csv_path = outdir / "tc_summary_table.csv"
    table.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")
    tex_path = outdir / "tc_summary_table.tex"
    tex_path.write_text(
        table.to_latex(index=False, na_rep="--", escape=True, column_format="llrrrrrrl")
    )
    print(f"Saved: {tex_path}")
    return table


# --------------------------------------------------------------------------- #
# Figure 0 -- conceptual: what each difficulty tier blanks in the canonical script
# --------------------------------------------------------------------------- #
def _tex(s: str) -> str:
    """Escape LaTeX-special chars so labels render under usetex (newlines kept)."""
    for a, b in (("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_")):
        s = s.replace(a, b)
    return s


def fig_tier_explainer(
    outdir: Path,
    with_t1: bool = False,
    with_t5: bool = False,
    with_t6: bool = False,
) -> None:
    """Diagram of which region of the canonical engiopt script each tier blanks.

    Data-free conceptual figure for explaining the benchmark (e.g. in a talk).
    ``with_t1`` prepends T1 -- the IDETC HPC-train benchmark, where the script is
    given and the agent only writes the launch command. ``with_t5`` appends the
    stretch "whole module" tier. ``with_t6`` appends the "open synthesis" tier
    (a novel algorithm, no engiopt skeleton). Each flag combo saves its own file.
    """
    setup_style()  # LaTeX/Computer Modern -- match the paper's other figures
    script_blocks = [
        "Imports & args",
        "Generator (NetG)",
        "Discriminator (NetD)",
        "Dataloader",
        "Sampling helper",
        "Training loop\n(loss, optimizers)",
        "Logging / device",
        "Checkpoint save",
    ]
    launch = "Launch command\n(problem, epochs, seed)"
    blocks = [*script_blocks, launch] if with_t1 else list(script_blocks)
    tier_colors = {
        "T1": "#6c757d",  # muted slate -> "the prior IDETC rung"
        "T2": COLOR_PALETTE[0],
        "T3": COLOR_PALETTE[1],
        "T4": COLOR_PALETTE[2],
        "T5": COLOR_PALETTE[3],
        "T6": COLOR_PALETTE[4],
    }
    tiers: list[tuple[str, str, set[str]]] = []
    if with_t1:
        tiers.append(("T1", "Configure & launch", {launch}))
    tiers += [
        # Dataloader (B2) is preserved in every tier (agents can't author a slow
        # loader that starves the GPU), so T2 authors only the sampler + logging.
        ("T2", "Plumbing", {"Sampling helper", "Logging / device"}),
        ("T3", "Training loop", {"Training loop\n(loss, optimizers)"}),
        ("T4", "Architecture", {"Generator (NetG)", "Discriminator (NetD)"}),
    ]
    if with_t5:
        # T5 = the whole module: every functional script block EXCEPT the preserved
        # skeleton (imports scaffold, the B2 dataloader, checkpoint save, and launch
        # stay given -- the dataloader is preserved in every tier).
        tiers.append(
            (
                "T5",
                "Whole module",
                {
                    "Generator (NetG)",
                    "Discriminator (NetD)",
                    "Sampling helper",
                    "Training loop\n(loss, optimizers)",
                    "Logging / device",
                },
            )
        )
    if with_t6:
        # T6 is special-cased in the drawing loop (an "open synthesis" column,
        # not a blank-set over the engiopt skeleton).
        tiers.append(("T6", "Open synthesis", set()))
    n = len(blocks)
    # Wider columns + tighter gaps so the longest labels ("Discriminator
    # (NetD)", "(problem, epochs, seed)") clear the box edges with margin.
    row_h, col_w, gap = 1.0, 1.32, 0.12
    fig_h = 4.4 + (0.6 if with_t1 else 0.0)
    fig, ax = plt.subplots(figsize=(FULL_WIDTH * len(tiers) / 4, fig_h))
    for c, (tcode, tlabel, blanked) in enumerate(tiers):
        x0 = c * (col_w + gap)
        color = tier_colors[tcode]
        ax.text(
            x0 + col_w / 2,
            n * row_h + 0.55,
            tcode,
            ha="center",
            fontsize=15,
            fontweight="bold",
            color=color,
        )
        ax.text(
            x0 + col_w / 2,
            n * row_h + 0.18,
            _tex(tlabel),
            ha="center",
            fontsize=10.5,
            color=color,
        )
        if tcode == "T6":
            # Preview column: no engiopt skeleton -- one open dashed block stating the
            # only fixed contract (sample()), scored on outcome.
            ax.add_patch(
                mpatches.FancyBboxPatch(
                    (x0, 0.08),
                    col_w,
                    n * row_h - 0.2,
                    boxstyle="round,pad=0,rounding_size=0.03",
                    linewidth=1.3,
                    linestyle="--",
                    edgecolor=color,
                    facecolor=matplotlib.colors.to_rgba(color, 0.10),
                )
            )
            ax.text(
                x0 + col_w / 2,
                n * row_h / 2,
                "write ANY algorithm\n(GAN / diffusion /\nnovel)\n\n"
                "no engiopt skeleton;\nonly the sample(c)\n"
                "contract is fixed,\nscored on outcome",
                ha="center",
                va="center",
                fontsize=6.8,
                color=color,
            )
            continue
        for r, blk in enumerate(blocks):
            y = (n - 1 - r) * row_h
            on = blk in blanked
            ax.add_patch(
                mpatches.FancyBboxPatch(
                    (x0, y + 0.08),
                    col_w,
                    row_h - 0.2,
                    boxstyle="round,pad=0,rounding_size=0.05",
                    linewidth=1.4 if on else 1.0,
                    edgecolor=color if on else "#cccccc",
                    facecolor=matplotlib.colors.to_rgba(color, 0.45)
                    if on
                    else "#fbfbfb",
                )
            )
            ax.text(
                x0 + col_w / 2,
                y + row_h / 2,
                _tex(blk),
                ha="center",
                va="center",
                fontsize=7,
                color="#1a1a1a" if on else "#555555",
                fontweight="bold" if on else "normal",
            )
    total_w = len(tiers) * (col_w + gap) - gap
    # The difficulty gradient and the "agent fills coloured blocks / grey is
    # given" note both live in the LaTeX figure caption, not in the figure.
    ax.set_xlim(-0.2, total_w + 0.2)
    ax.set_ylim(-0.15, n * row_h + 1.0)
    ax.axis("off")
    suffix = (
        ("_t1" if with_t1 else "")
        + ("_t5" if with_t5 else "")
        + ("_t6" if with_t6 else "")
    )
    save_figure(fig, f"tc_tier_explainer{suffix}.png", outdir)
    plt.close(fig)


# --------------------------------------------------------------------------- #
_PLACEHOLDER_MODEL_DIRS = {"test", "example", "dummy"}
_GRID_ENV_VAR = "TC_RESULTS_MODELS"


def _example_grid() -> Path:
    return Path(__file__).parent.parent / "results" / "grid_100ep" / "models"


def _refuse(reason: str) -> NoReturn:
    raise SystemExit(
        f"Refusing to plot: {reason}\n"
        f"This script writes the paper's figure filenames "
        f"(tc_model_quality, tc_two_track) into a gitignored directory, so the "
        f"grid must be chosen deliberately:\n\n"
        f"    {_GRID_ENV_VAR}={_example_grid()} \\\n"
        f"        python {Path(__file__).name}\n"
    )


def _require_deliberate_grid() -> None:
    """Refuse to render the paper's figure filenames from an unintended grid.

    Structural, not name-based: the grid must be chosen explicitly via
    ``TC_RESULTS_MODELS`` and must exist and contain model directories. The
    default, ``results/models``, is a scratch tree -- in a normal checkout a
    single data file and a model directory literally named ``test`` -- and
    rendering it still produced the paper's filenames, into a gitignored
    directory where nothing would flag that the contents were meaningless.

    The placeholder-name check below is a convenience on top: it catches an
    explicitly-set path that still points at a scratch tree, and names why.
    """
    if not os.environ.get(_GRID_ENV_VAR, "").strip():
        _refuse(
            f"{_GRID_ENV_VAR} is unset or empty, so the grid defaulted to "
            f"{RESULTS_MODELS}, which is a scratch tree."
        )
    if not RESULTS_MODELS.exists():
        _refuse(f"{RESULTS_MODELS} does not exist.")
    model_dirs = sorted(d for d in RESULTS_MODELS.iterdir() if d.is_dir())
    if not model_dirs:
        _refuse(f"{RESULTS_MODELS} contains no model directories.")
    placeholders = sorted(
        d.name for d in model_dirs if d.name in _PLACEHOLDER_MODEL_DIRS
    )
    if placeholders:
        _refuse(
            f"{RESULTS_MODELS} holds placeholder model dir(s): "
            f"{', '.join(placeholders)}."
        )


def main() -> None:
    _require_deliberate_grid()
    df = load_trials()
    cells = load_cells()
    if df.empty:
        # Not just "nothing to do": the grid was chosen explicitly, so an empty
        # load means it was the wrong one. Refusing keeps a stale set of paper
        # figures in the output directory from being read as current.
        _refuse(f"no training_code grid data found under {RESULTS_MODELS}.")
    outdir = _out_dir()
    print(
        f"Loaded {len(df)} trials across "
        f"{df.groupby(['model', 'style']).ngroups} cells; "
        f"{len(cells)} cells with hpc_global_metrics."
    )
    fig_tier_explainer(outdir)  # T2/T3/T4
    fig_tier_explainer(outdir, with_t5=True)  # + T5 (stretch tier)
    fig_tier_explainer(outdir, with_t1=True, with_t5=True)  # full ladder T1..T5
    fig_tier_explainer(
        outdir, with_t1=True, with_t5=True, with_t6=True
    )  # + T6 open synthesis
    fig_model_quality(df, outdir)  # paper figure (violin)
    fig_two_track(df, outdir)  # paper figure (canonical vs functional)
    fig_score_grid(df, outdir)  # alternative: bar/column view
    fig_dimension_heatmap(df, outdir)
    fig_eval_two_track(df, outdir)  # alternative: job/quality heatmap
    fig_mmd_baseline(cells, outdir)
    fig_self_correction(df, outdir)
    fig_mmd_variance(cells, outdir)
    fig_tool_use(df, outdir)
    table = make_summary_table(df, cells, outdir)
    if not table.empty:
        print("\n=== summary ===")
        print(table.to_string(index=False))
    print(f"\nFigures written to {outdir}")


if __name__ == "__main__":
    main()
