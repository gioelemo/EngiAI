"""Training-code grid result figures for the JMD paper.

Reads the calibrated grid (grid_100ep) directly and emits two paper figures:

  * ``tc_model_quality`` -- graded model_quality by tier x model (the headline
    discrimination). Uses ``model_quality_score`` (the graded 0..1 term), NOT the
    binary ``model_quality_passed``.
  * ``tc_two_track`` -- canonical vs functional model_quality for T4 and T5 (the
    functional-oracle story: GPT's T4 is rescued, its T5 collapses; Gemini flat).

Styled via ``utils.setup_style`` so the fonts/colours match the paper. Run:
    python benchmarks/evaluations/plots/plot_tc_results.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from benchmarks.evaluations.plots.utils import (
    COLOR_PALETTE,
    FULL_WIDTH,
    save_figure,
    setup_style,
)

GRID = Path(__file__).parent.parent / "results" / "grid_100ep" / "models"
OUT = Path(__file__).parent / "figures" / "training_code_beams2d" / "cgan_cnn_2d"
MODELS = {
    "openai_gpt-5-mini": "GPT-5-mini",
    "google_genai_gemini-3-flash-preview": "Gemini-3-Flash",
}
TIERS = ["t2", "t3", "t4", "t4-func", "t5", "t5-func", "t6v2"]
LABEL = {"t4-func": "T4-f", "t5-func": "T5-f", "t6v2": "T6v2"}


def _mq(model: str, tier: str) -> tuple[float, float]:
    """(mean, std) of model_quality_score for a (model, tier) cell."""
    p = (
        GRID
        / model
        / "training_code_beams2d"
        / "cgan_cnn_2d"
        / f"{tier}-terse"
        / "no_rag"
        / "design_data.json"
    )
    xs = [r["model_quality_score"] for r in json.loads(p.read_text())]
    return float(np.mean(xs)), float(np.std(xs))


def fig_model_quality(outdir: Path) -> None:
    setup_style()
    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 2.4))
    x = np.arange(len(TIERS))
    w = 0.38
    for i, (mk, mn) in enumerate(MODELS.items()):
        ms = [_mq(mk, t) for t in TIERS]
        xpos = x + (i - 0.5) * w
        ax.bar(
            xpos,
            [m[0] for m in ms],
            w,
            yerr=[m[1] for m in ms],
            capsize=2,
            label=mn,
            color=COLOR_PALETTE[i],
            alpha=0.9,
            error_kw={"lw": 0.6},
        )
        # A scored-zero bar has no height; label it so it doesn't read as missing.
        for xp, (mean, _) in zip(xpos, ms):
            if mean < 0.02:  # noqa: PLR2004
                ax.text(
                    xp,
                    0.015,
                    "0.00",
                    ha="center",
                    va="bottom",
                    fontsize=5.5,
                    fontweight="bold",
                    color=COLOR_PALETTE[i],
                )
    ax.axhline(1.0, ls=":", color="gray", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL.get(t, t.upper()) for t in TIERS])
    ax.set_ylim(0, 1.28)
    ax.set_ylabel("model quality")
    ax.legend(loc="upper center", ncol=2, fontsize=6, frameon=True)
    fig.tight_layout()
    save_figure(fig, "tc_model_quality.png", outdir)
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
            ax.plot([0, 1], [y0, y1], marker="o", color=c, lw=1.8, ls=ls, ms=4)
            if "gpt" in mk.lower():  # label only the diverging GPT lines
                ax.annotate(tl, (1.02, y1), fontsize=7, color=c, va="center")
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
    save_figure(fig, "tc_two_track.png", outdir)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_model_quality(OUT)
    fig_two_track(OUT)
    print("wrote tc_model_quality + tc_two_track to", OUT)


if __name__ == "__main__":
    main()
