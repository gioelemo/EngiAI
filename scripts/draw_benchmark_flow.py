#!/usr/bin/env python
"""Render the training_code_beams2d benchmark-flow diagram (tool names + arrows).

Pure matplotlib (no graphviz needed). Produces a PNG showing:
  - the driver scripts (generate_prompts.py -> evaluate_agent.py),
  - the agent tool loop (write -> validate -> slurm -> submit -> monitor -> evaluate),
    with the local 1-epoch dryrun as a sub-step of validate_training_script,
  - the emergent, off-optimum self-correction loops (validation-fail and
    job-fail-via-diagnose_job_failure -> back to write_training_script),
  - the cluster / W&B side (Euler SLURM, wandb artifact),
  - the scorers (training_code / task_completion / tool_use),
  - the two analysis tracks: extract_data.py (code track, via Weave) and
    compute_hpc_metrics.py (model track, agent eval CSV vs baseline CSV).

Usage:
    python scripts/draw_benchmark_flow.py [-o OUTPUT.png]
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mp
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# Drawing helpers (box/arr) take many style kwargs and render() is one long
# linear script; silence the pylint-style complexity rules for this file.
# ruff: noqa: PLR0913, PLR0915
COLORS = {
    "entry": "#bbdefb",
    "agent": "#c8e6c9",
    "score": "#e1bee7",
    "analysis": "#f8bbd0",
    "base": "#cfd8dc",
    "ext": "#ffe0b2",
    "sub": "#dcedc8",
}


def render(output: str) -> None:
    _fig, ax = plt.subplots(figsize=(13.5, 14))
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 15.4)
    ax.axis("off")
    nodes: dict[str, tuple[float, float]] = {}

    def box(key, x, y, text, color, w=3.0, h=0.66, fs=10, dash=False):
        ax.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - h / 2),
                w,
                h,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                fc=COLORS[color],
                ec="#37474f",
                lw=1.3,
                ls=("--" if dash else "-"),
                zorder=2,
            )
        )
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=fs,
            zorder=3,
            fontfamily="monospace",
        )
        nodes[key] = (x, y)

    def arr(
        a, b, label=None, color="#37474f", lw=1.6, rad=0.0, lx=0, ly=0, sh=22, ls="-"
    ):
        (x1, y1), (x2, y2) = nodes[a], nodes[b]
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "lw": lw,
                "ls": ls,
                "shrinkA": sh,
                "shrinkB": sh,
                "connectionstyle": f"arc3,rad={rad}",
            },
            zorder=1,
        )
        if label:
            ax.text(
                (x1 + x2) / 2 + lx,
                (y1 + y2) / 2 + ly,
                label,
                fontsize=8,
                color=color,
                ha="center",
                va="center",
                style="italic",
                bbox={"boxstyle": "round,pad=0.13", "fc": "white", "ec": "none"},
                zorder=5,
            )

    # central agent chain
    box("gp", 4.9, 14.6, "generate_prompts.py", "entry")
    box("ea", 4.9, 13.5, "evaluate_agent.py", "entry")
    box("wts", 4.9, 12.2, "write_training_script", "agent")
    box("vts", 4.9, 11.0, "validate_training_script", "agent")
    box("gts", 4.9, 9.8, "generate_training_slurm", "agent")
    box("vss", 4.9, 8.6, "validate_slurm_script", "agent")
    box("ssj", 4.9, 7.4, "submit_slurm_job", "agent")
    box("mjc", 4.9, 6.2, "monitor_job_until_complete", "agent")
    box("em", 4.9, 5.0, "evaluate_model", "agent")
    # left: recovery tool
    box(
        "diag",
        1.7,
        6.2,
        "diagnose_job_failure\n(recovery, off-optimum)",
        "sub",
        w=2.7,
        h=0.9,
        fs=8,
        dash=True,
    )
    # right: dryrun sub-step + cluster / W&B
    box(
        "dry",
        8.5,
        11.0,
        "local 1-epoch dryrun\n(MPS — flaky)",
        "sub",
        w=2.6,
        h=0.9,
        fs=8,
        dash=True,
    )
    box("euler", 8.6, 7.95, "Euler SLURM\n(200ep, CUDA)", "ext", w=2.3, h=0.9, fs=8)
    box("wandb", 8.6, 4.2, "wandb artifact", "ext", w=2.3, h=0.6, fs=8)
    # scorers
    box("stc", 11.0, 7.6, "score_training_code", "score", w=2.9, fs=9)
    box("stk", 11.0, 6.5, "score_task_completion", "score", w=2.9, fs=9)
    box("stu", 11.0, 5.4, "score_tool_use", "score", w=2.9, fs=9)
    # analysis + baseline
    box("ed", 11.0, 3.2, "extract_data.py", "analysis", w=2.9, fs=9)
    box(
        "bt",
        1.9,
        2.7,
        "engiopt.cgan_cnn_2d\n(baseline train)",
        "base",
        w=2.7,
        h=0.9,
        fs=8,
    )
    box(
        "be",
        1.9,
        1.4,
        "evaluate_cgan_cnn_2d\n(baseline eval)",
        "base",
        w=2.7,
        h=0.9,
        fs=8,
    )
    box("chm", 5.3, 1.4, "compute_hpc_metrics.py", "analysis", w=3.3, fs=9)

    arr("gp", "ea")
    arr("ea", "wts")
    for a, b in [
        ("wts", "vts"),
        ("vts", "gts"),
        ("gts", "vss"),
        ("vss", "ssj"),
        ("ssj", "mjc"),
        ("mjc", "em"),
    ]:
        arr(a, b)
    arr("vts", "dry", "runs (sub-step)", color="#558b2f", lw=1.3, ls="--", ly=0.18)
    arr("ssj", "euler", "submit", ly=0.2)
    arr("euler", "wandb", "uploads")
    arr("wandb", "em", "downloads", ly=0.18)
    for s in ["stc", "stk", "stu"]:
        arr("em", s, color="#7b1fa2", lw=1.2, rad=-0.12)
    arr("stu", "ed", "via Weave", color="#7b1fa2")
    arr("em", "chm", "eval CSV (MMD…)", lx=-0.25, ly=0.2)
    arr("bt", "be")
    arr("be", "chm", "baseline CSV")
    # self-correction loops (emergent, off-optimum)
    arr(
        "vts",
        "wts",
        "regenerate\n(validation fail)",
        color="#d84315",
        lw=1.5,
        ls="--",
        rad=-0.45,
        lx=1.65,
    )
    arr("mjc", "diag", "on job fail", color="#d84315", lw=1.5, ls="--")
    arr(
        "diag",
        "wts",
        "self-correct\n& re-submit",
        color="#d84315",
        lw=1.5,
        ls="--",
        rad=0.5,
        lx=-1.15,
    )

    legend = [
        ("entry", "driver scripts"),
        ("agent", "agent tools"),
        ("sub", "sub-step / off-optimum"),
        ("score", "scorers"),
        ("analysis", "analysis"),
        ("base", "baseline"),
        ("ext", "cluster / W&B"),
    ]
    lx0, ly0 = 0.2, 15.0
    for i, (c, lab) in enumerate(legend):
        ax.add_patch(
            mp.Rectangle((lx0, ly0 - i * 0.4), 0.32, 0.27, fc=COLORS[c], ec="#37474f")
        )
        ax.text(lx0 + 0.45, ly0 + 0.13 - i * 0.4, lab, fontsize=8.5, va="center")
    ax.plot(
        [lx0 + 0.03, lx0 + 0.29],
        [ly0 - 7 * 0.4 + 0.13] * 2,
        color="#d84315",
        ls="--",
        lw=1.6,
    )
    ax.text(
        lx0 + 0.45,
        ly0 + 0.13 - 7 * 0.4,
        "self-correction loop",
        fontsize=8.5,
        va="center",
    )

    ax.set_title(
        "training_code_beams2d — benchmark flow", fontsize=15, fontweight="bold", pad=14
    )
    plt.savefig(output, dpi=140, bbox_inches="tight", facecolor="white")
    print(f"saved: {output}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "-o",
        "--output",
        default="assets/training_code_benchmark_flow.png",
        help="output PNG path",
    )
    render(p.parse_args().output)


if __name__ == "__main__":
    main()
