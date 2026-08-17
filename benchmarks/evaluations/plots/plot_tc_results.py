"""Training-code grid result figures for the JMD paper.

Reads the calibrated grid (grid_100ep) directly and emits two figures:

  * ``tc_model_quality_grid100`` -- graded model_quality by tier x model (the
    headline discrimination). Uses ``model_quality_score`` (the graded 0..1 term),
    NOT the binary ``model_quality_passed``.
  * ``tc_two_track_grid100`` -- canonical vs functional model_quality for T4 and
    T5 (the functional-oracle story: GPT's T4 is rescued, its T5 collapses;
    Gemini flat).

The ``_grid100`` suffix is deliberate. The figures currently in the paper,
``tc_model_quality`` and ``tc_two_track``, are produced by
``plot_training_code.py``; both scripts write into the same gitignored output
directory, so the unsuffixed names are reserved for it and these two must not
reclaim them.

Styled via ``utils.setup_style`` so the fonts/colours match the paper. Run:
    python benchmarks/evaluations/plots/plot_tc_results.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

from benchmarks.evaluations.plots.utils import (
    COLOR_PALETTE,
    FULL_WIDTH,
    save_figure,
    setup_style,
)

GRID = Path(__file__).parent.parent / "results" / "grid_100ep" / "models"
# Per-algorithm results subtree + output dir. Override to plot a second algorithm,
# e.g. ``TC_ALGORITHM=diffusion_2d_cond python plot_tc_results.py``.
ALGORITHM = os.environ.get("TC_ALGORITHM", "cgan_cnn_2d")
# Override for a second problem, e.g. ``TC_PROBLEM=training_code_photonics2d``.
PROBLEM = os.environ.get("TC_PROBLEM", "training_code_beams2d")
OUT = Path(__file__).parent / "figures" / PROBLEM / ALGORITHM
MODELS = {
    "openai_gpt-5-mini": "GPT-5-mini",
    "google_genai_gemini-3-flash-preview": "Gemini-3-Flash",
}
TIERS = ["t2", "t3", "t4", "t4-func", "t5", "t5-func", "t6v2"]
LABEL = {"t4-func": "T4-f", "t5-func": "T5-f", "t6v2": "T6v2"}


def _mq_vals(model: str, tier: str) -> list[float]:
    """Per-seed model_quality_score values for a (model, tier) cell.

    Returns ``[]`` when the cell is absent (a tier the plotted algorithm doesn't
    define, or a not-yet-run cell) so a partial or second-algorithm grid still plots.
    """
    p = (
        GRID
        / model
        / PROBLEM
        / ALGORITHM
        / f"{tier}-terse"
        / "no_rag"
        / "design_data.json"
    )
    if not p.exists():
        return []
    rows = json.loads(p.read_text())
    # Refuse to plot a cell containing unscorable trials rather than dropping them.
    # Dropping would change the cell's N silently, which is the exact class of bug
    # the null score exists to prevent -- a mean over the survivors reads as a mean
    # over the cell. Commit the missing baseline and rescore, or exclude the cell
    # deliberately.
    unscorable = [r for r in rows if r.get("model_quality_score") is None]
    if unscorable:
        reasons = sorted(
            {str(r.get("model_quality_unscorable_reason")) for r in unscorable}
        )
        raise ValueError(
            f"{p}: {len(unscorable)}/{len(rows)} trials are UNSCORABLE on "
            f"model_quality ({', '.join(reasons)}). Refusing to plot a mean over "
            "the remainder, which would silently report a different N. Commit the "
            "missing baseline and rescore, or drop the cell deliberately."
        )
    return [r["model_quality_score"] for r in rows]


def _mq(model: str, tier: str) -> tuple[float, float]:
    """(mean, std) of model_quality_score for a (model, tier) cell.

    Returns ``(nan, nan)`` for an absent cell so callers can skip it -- and to
    avoid numpy's "Mean of empty slice" warning from ``np.mean([])``.
    """
    xs = _mq_vals(model, tier)
    if not xs:
        return float("nan"), float("nan")
    return float(np.mean(xs)), float(np.std(xs))


def fig_model_quality(outdir: Path) -> None:
    setup_style()
    # Only plot tiers with data in at least one model, so a problem run on a
    # subset of tiers (e.g. photonics: t2/t4/t6v2) doesn't reserve empty x-slots.
    present = [t for t in TIERS if any(_mq_vals(mk, t) for mk in MODELS)]
    labels = [LABEL.get(t, t.upper()) for t in present]
    names = list(MODELS.values())
    rows = [
        {"tier": LABEL.get(t, t.upper()), "model": mn, "mq": v}
        for mk, mn in MODELS.items()
        for t in present
        for v in _mq_vals(mk, t)
    ]
    df = pd.DataFrame(rows)
    palette = {mn: COLOR_PALETTE[i] for i, mn in enumerate(names)}
    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 2.6))
    # Per-seed distributions as violins (models side by side per tier), matching
    # the offline-metrics figure style (inner box = median/IQR, cut=0).
    sns.violinplot(
        data=df,
        x="tier",
        y="mq",
        hue="model",
        order=labels,
        hue_order=names,
        palette=palette,
        inner="box",
        linewidth=0.5,
        saturation=0.85,
        cut=0,
        density_norm="width",
        ax=ax,
    )
    # Overlay the five per-seed points so sparse / collapsed cells (e.g. a
    # scored-zero cell) stay visible rather than reading as missing.
    sns.stripplot(
        data=df,
        x="tier",
        y="mq",
        hue="model",
        order=labels,
        hue_order=names,
        dodge=True,
        size=1.8,
        palette=dict.fromkeys(names, "0.15"),
        alpha=0.6,
        legend=False,
        ax=ax,
    )
    ax.axhline(1.0, ls=":", color="gray", lw=0.6)
    ax.set_ylim(-0.05, 1.15)
    ax.set_ylabel("model quality")
    ax.set_xlabel("")
    ax.legend(loc="upper center", ncol=2, fontsize=6, frameon=True, title=None)
    fig.tight_layout()
    save_figure(fig, "tc_model_quality_grid100.png", outdir)
    plt.close(fig)


def fig_two_track(outdir: Path) -> None:
    setup_style()
    fig, ax = plt.subplots(figsize=(FULL_WIDTH * 0.62, 2.5))
    pairs = [("t4", "t4-func", "T4"), ("t5", "t5-func", "T5")]
    for mk in MODELS:
        c = COLOR_PALETTE[0] if "gpt" in mk.lower() else COLOR_PALETTE[1]
        ls = "-" if "gpt" in mk.lower() else "--"
        for cano, func, tl in pairs:
            y0, y1 = _mq(mk, cano)[0], _mq(mk, func)[0]
            if not (np.isfinite(y0) and np.isfinite(y1)):
                continue  # absent cell(s) -> nan; skip rather than plot at nan
            ax.plot([0, 1], [y0, y1], marker="o", color=c, lw=1.8, ls=ls, ms=4)
            if "gpt" in mk.lower():  # GPT's lines diverge -> label each
                ax.annotate(tl, (1.02, y1), fontsize=7, color=c, va="center")
    # Gemini's T4 and T5 lines nearly coincide (both ~0.55 -> ~0.62), so they
    # overlap into what looks like one line; label the pair once.
    gm = next(m for m in MODELS if "gpt" not in m.lower())
    gm_ys = [
        y for y in (_mq(gm, "t4-func")[0], _mq(gm, "t5-func")[0]) if np.isfinite(y)
    ]
    if gm_ys:
        y_gm = float(np.mean(gm_ys))
        ax.annotate(
            "T4, T5", (1.02, y_gm), fontsize=7, color=COLOR_PALETTE[1], va="center"
        )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["canonical", "functional"])
    ax.set_xlim(-0.15, 1.22)
    ax.set_ylim(-0.05, 1.02)
    ax.set_ylabel("model quality")
    ax.legend(
        [
            Line2D([0], [0], color=COLOR_PALETTE[0]),
            Line2D([0], [0], color=COLOR_PALETTE[1], ls="--"),
        ],
        ["GPT-5-mini", "Gemini-3-Flash"],
        loc="lower left",
        fontsize=6,
    )
    fig.tight_layout()
    save_figure(fig, "tc_two_track_grid100.png", outdir)
    plt.close(fig)


def main() -> None:
    # Guard against a typo'd / not-yet-run TC_ALGORITHM: if no cell has data,
    # don't silently write empty figures to a new figures/.../<algorithm>/ dir.
    if not any(_mq_vals(mk, t) for mk in MODELS for t in TIERS):
        print(f"No training_code grid data for algorithm '{ALGORITHM}' under {GRID}")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    fig_model_quality(OUT)
    fig_two_track(OUT)
    print("wrote tc_model_quality_grid100 + tc_two_track_grid100 to", OUT)


if __name__ == "__main__":
    main()
