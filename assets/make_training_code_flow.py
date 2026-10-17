"""Regenerate the training-code benchmark flow diagram in the paper's plot style.

Okabe-Ito palette, serif prose + monospace code identifiers (matching the paper's
\\texttt{} convention), no title, 300 dpi, PNG + PDF. 3-column grid:
COL1 left auxiliary (dryrun / recovery / baseline), COL2 the agent spine,
COL3 the right side (scorers over the cluster + extract_data). Uniform box size,
equal column gaps.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.textpath import TextPath

plt.rcParams.update(
    {"text.usetex": False, "font.family": "serif", "mathtext.fontset": "cm"}
)

BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
PURPLE, SKY, VERMILLION, GREY = "#CC79A7", "#56B4E9", "#D55E00", "#7F7F7F"
EDGE_GREY, TEXT = "#333333", "#111111"


def tint(hex_color, amt):
    r, g, b = to_rgb(hex_color)
    return (r + (1 - r) * amt, g + (1 - g) * amt, b + (1 - b) * amt)


CAT = {
    "driver": (tint(BLUE, 0.80), BLUE, False),
    "agent": (tint(GREEN, 0.80), GREEN, False),
    "substep": (tint(GREEN, 0.90), GREEN, True),
    "scorer": (tint(PURPLE, 0.78), PURPLE, False),
    "analysis": (tint(SKY, 0.78), SKY, False),
    "baseline": (tint(GREY, 0.72), GREY, False),
    "cluster": (tint(ORANGE, 0.78), ORANGE, False),
}

MONO, SERIF, NOTE, LAB = 7.4, 8.0, 7.2, 7.2
S = 0.42  # inches per data unit
GAP = 1.5  # equal gap between column box edges

R = [16.5, 15.0, 13.5, 12.0, 10.5, 9.0, 7.5, 6.0, 4.5]  # spine rows R1..R9


def w_units(txt, family, size):
    tp = TextPath((0, 0), txt, size=size, prop=FontProperties(family=family))
    return (tp.get_extents().width / 72.0) / S


# --- box specs: (name, col, cy, cat, lines) --------------------------------
SPEC = [
    # COL2 -- driver + agent-tool spine
    ("gp", 2, R[0], "driver", [("generate_prompts.py", "mono")]),
    ("ea", 2, R[1], "driver", [("evaluate_agent.py", "mono")]),
    ("wts", 2, R[2], "agent", [("write_training_script", "mono")]),
    ("vts", 2, R[3], "agent", [("validate_training_script", "mono")]),
    ("gts", 2, R[4], "agent", [("generate_training_slurm", "mono")]),
    ("vss", 2, R[5], "agent", [("validate_slurm_script", "mono")]),
    ("ssj", 2, R[6], "agent", [("submit_slurm_job", "mono")]),
    ("mjc", 2, R[7], "agent", [("monitor_job_until_complete", "mono")]),
    ("em", 2, R[8], "agent", [("evaluate_model", "mono")]),
    ("chm", 2, 1.5, "analysis", [("compute_hpc_metrics.py", "mono")]),
    # COL1 -- left auxiliary
    (
        "dry",
        1,
        R[3],
        "substep",
        [("local 1-epoch dryrun", "serif"), ("(pre-submit check)", "note")],
    ),
    (
        "diag",
        1,
        R[7],
        "substep",
        [("diagnose_job_failure", "mono"), ("(recovery)", "note")],
    ),
    (
        "btrain",
        1,
        3.0,
        "baseline",
        [("engiopt.cgan_cnn_2d", "mono"), ("(baseline train)", "note")],
    ),
    (
        "beval",
        1,
        1.5,
        "baseline",
        [("evaluate_cgan_cnn_2d", "mono"), ("(baseline eval)", "note")],
    ),
    # COL3 -- scorers over the cluster + analysis
    ("stc", 3, R[2], "scorer", [("score_training_code", "mono")]),
    ("stcp", 3, R[3], "scorer", [("score_task_completion", "mono")]),
    ("stu", 3, R[4], "scorer", [("score_tool_use", "mono")]),
    ("ed", 3, R[5], "analysis", [("extract_data.py", "mono")]),
    (
        "euler",
        3,
        R[6],
        "cluster",
        [("Euler SLURM", "serif"), ("(100ep, CUDA)", "note")],
    ),
    ("wandb", 3, R[8], "cluster", [("wandb artifact", "serif")]),
]

PAD = 0.40


def _lw(lines):
    return max(
        w_units(
            t,
            "monospace" if k == "mono" else "serif",
            MONO if k == "mono" else (SERIF if k == "serif" else NOTE),
        )
        for t, k in lines
    )


BOX_W = max(_lw(lines) for _, _, _, _, lines in SPEC) + 2 * PAD
BOX_H = 1.05
nodes: dict[str, dict] = {}
for name, col, cy, cat, lines in SPEC:
    nodes[name] = {
        "col": col,
        "cy": cy,
        "cat": cat,
        "lines": lines,
        "w": BOX_W,
        "h": BOX_H,
    }

half = BOX_W / 2
XC = {1: half + 0.3}
XC[2] = XC[1] + BOX_W + GAP
XC[3] = XC[2] + BOX_W + GAP
for n in nodes.values():
    n["cx"] = XC[n["col"]]

# --- figure -----------------------------------------------------------------
XMIN = XC[1] - half - 0.3
XMAX = XC[3] + half + 1.9  # room for the right-side Weave collector + label
YMIN, YMAX = 0.55, 18.5
fig_w, fig_h = (XMAX - XMIN) * S, (YMAX - YMIN) * S
fig = plt.figure(figsize=(fig_w, fig_h))
ax = fig.add_axes((0, 0, 1, 1))
ax.set_xlim(XMIN, XMAX)
ax.set_ylim(YMIN, YMAX)
ax.set_aspect("equal")
ax.axis("off")


def draw_node(n):
    fill, edge, dashed = CAT[n["cat"]]
    cx, cy, w, h = n["cx"], n["cy"], n["w"], n["h"]
    ax.add_patch(
        FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.13",
            linewidth=1.1,
            edgecolor=edge,
            facecolor=fill,
            linestyle=(0, (4, 2)) if dashed else "solid",
            zorder=2,
        )
    )
    line_h = 0.42
    y0 = cy + line_h * len(n["lines"]) / 2 - line_h / 2
    for i, (txt, kind) in enumerate(n["lines"]):
        y = y0 - i * line_h
        if kind == "mono":
            ax.text(
                cx,
                y,
                txt,
                ha="center",
                va="center",
                family="monospace",
                fontsize=MONO,
                color=TEXT,
                zorder=3,
            )
        elif kind == "note":
            ax.text(
                cx,
                y,
                txt,
                ha="center",
                va="center",
                family="serif",
                fontsize=NOTE,
                color="#444444",
                style="italic",
                zorder=3,
            )
        else:
            ax.text(
                cx,
                y,
                txt,
                ha="center",
                va="center",
                family="serif",
                fontsize=SERIF,
                color=TEXT,
                zorder=3,
            )


def anchor(name, side):
    n = nodes[name]
    cx, cy, w, h = n["cx"], n["cy"], n["w"], n["h"]
    return {
        "top": (cx, cy + h / 2),
        "bottom": (cx, cy - h / 2),
        "left": (cx - w / 2, cy),
        "right": (cx + w / 2, cy),
    }[side]


def edge(p0, p1, color=EDGE_GREY, dashed=False, rad=0.0, lw=1.2, z=1):  # noqa: PLR0913
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=lw,
            color=color,
            linestyle=(0, (4, 2)) if dashed else "solid",
            zorder=z,
            shrinkA=0,
            shrinkB=0,
        )
    )


def label(x, y, txt, color="#333333", size=LAB, ha="center"):  # noqa: PLR0913
    ax.text(
        x,
        y,
        txt,
        ha=ha,
        va="center",
        family="serif",
        fontsize=size,
        color=color,
        style="italic",
        zorder=4,
    )


def hlabel(a, sa, b, sb, txt, dy=0.42, **kw):  # noqa: PLR0913
    p0, p1 = anchor(a, sa), anchor(b, sb)
    label((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + dy, txt, **kw)


for n in nodes.values():
    draw_node(n)

# --- COL2 spine -------------------------------------------------------------
spine = ["gp", "ea", "wts", "vts", "gts", "vss", "ssj", "mjc", "em"]
for a, b in itertools.pairwise(spine):
    edge(anchor(a, "bottom"), anchor(b, "top"))
edge(anchor("em", "bottom"), anchor("chm", "top"))
label(XC[2] + 0.5, 3.1, "eval CSV (MMD…)", ha="left")

# --- COL1 left auxiliary ----------------------------------------------------
edge(anchor("vts", "left"), anchor("dry", "right"), color=GREEN, dashed=True)
hlabel("vts", "left", "dry", "right", "runs\n(sub-step)", dy=-0.55, color=GREEN)
edge(anchor("btrain", "bottom"), anchor("beval", "top"))
edge(anchor("beval", "right"), anchor("chm", "left"))
hlabel("beval", "right", "chm", "left", "baseline\nCSV", dy=0.55)

# regenerate + job-retry loop (vermillion dashed)
ax.add_patch(
    FancyArrowPatch(
        anchor("vts", "left"),
        anchor("wts", "left"),
        connectionstyle="arc3,rad=-0.5",
        arrowstyle="-|>",
        mutation_scale=11,
        linewidth=1.2,
        color=VERMILLION,
        linestyle=(0, (4, 2)),
        zorder=1,
    )
)
label(
    XC[2] - half - 0.35,
    R[2] + 0.2,
    "regenerate\n(validation fail)",
    color=VERMILLION,
    ha="right",
)
edge(anchor("mjc", "left"), anchor("diag", "right"), color=VERMILLION, dashed=True)
hlabel("mjc", "left", "diag", "right", "on job fail", dy=0.5, color=VERMILLION)
ax.add_patch(
    FancyArrowPatch(
        anchor("diag", "top"),
        anchor("ssj", "left"),
        connectionstyle="arc3,rad=-0.2",
        arrowstyle="-|>",
        mutation_scale=11,
        linewidth=1.2,
        color=VERMILLION,
        linestyle=(0, (4, 2)),
        zorder=1,
    )
)
label(
    XC[1] + half - 0.2, 7.75, "self-correct\n& re-submit", color=VERMILLION, ha="right"
)

# --- COL2 <-> COL3 cluster --------------------------------------------------
edge(anchor("ssj", "right"), anchor("euler", "left"))
hlabel("ssj", "right", "euler", "left", "submit")
edge(anchor("euler", "bottom"), anchor("wandb", "top"))
label(XC[3] + 0.35, (R[6] + R[8]) / 2, "uploads", ha="left")
edge(anchor("wandb", "left"), anchor("em", "right"))
hlabel("wandb", "left", "em", "right", "downloads", dy=-0.45)

# --- run trace: whole agent run (all tool calls + results) feeds the scorers -
# coloured PURPLE (= scoring-data flow) to distinguish it from the grey
# pipeline/cluster arrows it crosses (submit / downloads)
bx = XC[2] + half + 0.35
agent_tools = ("wts", "vts", "gts", "vss", "ssj", "mjc", "em")
# nudge the ssj / em taps off-centre so they don't run collinear with the grey
# submit / downloads arrows that leave/enter those boxes at their centre
tap_dy = {"ssj": -0.3, "em": 0.3}
tap_ys = {}
for nm in agent_tools:
    ry = nodes[nm]["cy"] + tap_dy.get(nm, 0.0)
    tap_ys[nm] = ry
    ax.plot([anchor(nm, "right")[0], bx], [ry, ry], color=PURPLE, lw=1.2, zorder=0)
ax.plot(
    [bx, bx], [tap_ys["em"], tap_ys["wts"]], color=PURPLE, lw=1.2, zorder=1
)  # collector
comb_x = XC[3] - half - 0.5
ax.plot([bx, comb_x], [R[3], R[3]], color=PURPLE, lw=1.2, zorder=1)  # -> comb
ax.text(
    bx + 0.28,
    R[5],
    "run trace",
    ha="center",
    va="center",
    rotation=90,
    family="serif",
    fontsize=LAB,
    color=PURPLE,
    style="italic",
    zorder=4,
)
ax.plot([comb_x, comb_x], [R[4], R[2]], color=PURPLE, lw=1.2, zorder=1)
for sname in ("stc", "stcp", "stu"):
    edge((comb_x, anchor(sname, "left")[1]), anchor(sname, "left"), color=PURPLE)

# --- scorers -> extract_data : ALL scores read from Weave (right collector) --
wbus = XC[3] + half + 0.5
for sname in ("stc", "stcp", "stu"):
    p = anchor(sname, "right")
    ax.plot([p[0], wbus], [p[1], p[1]], color=PURPLE, lw=1.2, zorder=0)
ed_y = anchor("ed", "right")[1]
ax.plot([wbus, wbus], [ed_y, anchor("stc", "right")[1]], color=PURPLE, lw=1.2, zorder=1)
edge((wbus, ed_y), anchor("ed", "right"), color=PURPLE)
label(
    wbus + 0.15,
    (anchor("stu", "right")[1] + ed_y) / 2 + 0.2,
    "via Weave",
    color=PURPLE,
    ha="left",
)

# --- legend (top, above COL3) -----------------------------------------------
leg = [
    ("driver", "driver scripts"),
    ("agent", "agent tools"),
    ("substep", "sub-step / off-optimum"),
    ("scorer", "scorers"),
    ("analysis", "analysis"),
    ("baseline", "baseline"),
    ("cluster", "cluster / W&B"),
]
lx, ly = XC[1] - half, 18.2
for i, (cat, txt) in enumerate(leg):
    y = ly - i * 0.40
    fill, edc, dashed = CAT[cat]
    ax.add_patch(
        FancyBboxPatch(
            (lx, y - 0.16),
            0.42,
            0.32,
            boxstyle="round,pad=0,rounding_size=0.06",
            linewidth=1.0,
            edgecolor=edc,
            facecolor=fill,
            linestyle=(0, (3, 1.5)) if dashed else "solid",
            zorder=3,
        )
    )
    ax.text(
        lx + 0.58,
        y,
        txt,
        ha="left",
        va="center",
        family="serif",
        fontsize=SERIF,
        color=TEXT,
        zorder=3,
    )
yl = ly - len(leg) * 0.40
ax.plot(
    [lx + 0.02, lx + 0.42],
    [yl, yl],
    color=VERMILLION,
    lw=1.5,
    linestyle=(0, (4, 2)),
    zorder=3,
)
ax.text(
    lx + 0.58,
    yl,
    "self-correction loop",
    ha="left",
    va="center",
    family="serif",
    fontsize=SERIF,
    color=TEXT,
    zorder=3,
)

# Resolve from this file so the script runs from any checkout, not just the one
# it was written in.
OUT = str(Path(__file__).resolve().parent / "training_code_benchmark_flow")
fig.savefig(OUT + ".png", dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(OUT + ".pdf", bbox_inches="tight", facecolor="white")
print("saved", OUT, "| cols:", {k: round(v, 2) for k, v in XC.items()})
