r"""Generate the training-code results table (tab:tc_results) for the paper.

Emits ``tables/training_code.tex`` in the paper's exact format: multicolumn
per-model headers, ``mean`` cells with a ``\tiny`` +/- std, and per-tier /
per-metric bolding of the better model -- read directly from the grid's
per-seed ``design_data.json`` so the 5 -> 10 seed refresh is a one-command
regen instead of a manual paste.

Run (once the grid finishes):
    python benchmarks/evaluations/plots/gen_tc_table.py \
        --grid benchmarks/evaluations/results/grid_100ep \
        --out  EngiAI-JMD-2026-Correct/tables/training_code.tex
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

# Override for a second problem, e.g. ``TC_PROBLEM=training_code_photonics2d``.
PROBLEM = os.environ.get("TC_PROBLEM", "training_code_beams2d")
COMPOSITE = "training_code_score"  # S_tc
QUALITY = "model_quality_score"  # MQ

# Beams2D keeps the canonical ``tab:tc_results`` label the paper references
# everywhere; a second problem gets a suffixed label + a problem-named caption so
# both tables can coexist in the document without a label clash.
_PROBLEM_SUFFIX = PROBLEM.removeprefix("training_code_")
_PROBLEM_DISPLAY = {"beams2d": "Beams2D", "photonics2d": "Photonics2D"}
_IS_BEAMS = _PROBLEM_SUFFIX == "beams2d"
_LABEL = "tab:tc_results" if _IS_BEAMS else f"tab:tc_results_{_PROBLEM_SUFFIX}"
_PROBLEM_PHRASE = (
    "" if _IS_BEAMS else f" on {_PROBLEM_DISPLAY.get(_PROBLEM_SUFFIX, _PROBLEM_SUFFIX)}"
)
# A non-beams2d table appends a gray Beams2D block on the shared tiers for the
# cross-problem comparison (mirroring the workflow Photonics2D table).
_GRAY = "black!80"
_GRAY_NOTE = (
    ""
    if _IS_BEAMS
    else r" {\color{" + _GRAY + r"}Gray text} shows Beams2D results on the same tiers "
    r"for comparison."
)

# Column order (grid model-dir name, display label). Matches the paper.
MODELS = [
    ("openai_gpt-5-mini", "GPT-5-mini"),
    ("google_genai_gemini-3-flash-preview", "Gemini-3-Flash"),
]

# Row order (tier key in the grid path, display label). Matches the paper.
TIERS = [
    ("t2", "T2 (plumbing)"),
    ("t3", "T3 (training loop)"),
    ("t4", "T4 (architecture)"),
    ("t4-func", "T4-func"),
    ("t5", "T5 (whole module)"),
    ("t5-func", "T5-func"),
    ("t6v2", "T6v2 (open synth.)"),
]

_SEED_WORDS = {5: "five", 10: "ten"}
_LABEL_WIDTH = 20  # pad the tier label so the source lines up


def _cell_values(  # noqa: PLR0913
    grid: Path,
    model_dir: str,
    tier: str,
    algorithm: str,
    verbosity: str,
    problem: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The per-seed (S_tc, MQ) arrays for one (model, tier) cell, or empty arrays.

    ``problem`` defaults to the table's ``PROBLEM``; pass ``training_code_beams2d``
    to read the beams2d cells for the gray cross-problem comparison rows.
    """
    path = (
        grid
        / "models"
        / model_dir
        / (problem or PROBLEM)
        / algorithm
        / f"{tier}-{verbosity}"
        / "no_rag"
        / "design_data.json"
    )
    if not path.exists():
        return np.array([]), np.array([])
    rows = json.loads(path.read_text())
    # These filters used to swallow an UNSCORABLE trial silently: a null
    # model_quality (no committed baseline, or an eval with no usable MMD) nulls
    # the composite too, so both would vanish from the cell and the table would
    # print a mean over the survivors while reporting the cell as if whole.
    # Surface it instead -- an unscorable trial is a fixable harness gap (commit
    # the baseline, rescore), not a datum to drop.
    unscorable = [r for r in rows if r.get(QUALITY) is None]
    if unscorable:
        reasons = sorted(
            {str(r.get("model_quality_unscorable_reason")) for r in unscorable}
        )
        raise ValueError(
            f"{path}: {len(unscorable)}/{len(rows)} trials are UNSCORABLE on "
            f"{QUALITY} ({', '.join(reasons)}). Refusing to tabulate a mean over "
            "the remainder, which would silently report a different N. Commit the "
            "missing baseline and rescore, or drop the cell deliberately."
        )
    s_tc = np.array(
        [r[COMPOSITE] for r in rows if r.get(COMPOSITE) is not None], dtype=float
    )
    mq = np.array([r[QUALITY] for r in rows if r.get(QUALITY) is not None], dtype=float)
    return s_tc, mq


def _mean_std(values: np.ndarray) -> tuple[float, float]:
    """Mean and sample (ddof=1) std; std=0 for a single point, NaN for none."""
    if values.size == 0:
        return float("nan"), float("nan")
    std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    return float(np.mean(values)), std


def _fmt(mean: float, std: float, bold: bool) -> str:
    """One table cell: ``\\textbf{0.94}\\tiny{$\\pm$0.10}`` (bold) or plain."""
    if np.isnan(mean):
        return "--"
    body = f"\\textbf{{{mean:.2f}}}" if bold else f"{mean:.2f}"
    return f"{body}\\tiny{{$\\pm${std:.2f}}}"


def _gray(s: str) -> str:
    """Wrap a cell or label in the comparison gray used by the Beams2D block."""
    return r"{\color{" + _GRAY + "}" + s + "}"


def _beams_comparison(
    grid: Path, algorithm: str, verbosity: str, tiers: list[tuple[str, str]]
) -> list[str]:
    """Gray Beams2D rows on the given tiers, for the cross-problem comparison.

    Reads the beams2d cells (same bolding of the better model per metric) and
    grays every label + cell, mirroring the workflow Photonics2D table. Returns a
    ``\\midrule`` + gray header + rows block, or ``[]`` if no beams2d data.
    """
    rows: list[str] = []
    for tier, label in tiers:
        per_model = []  # per model: (stc_mean, stc_std, mq_mean, mq_std)
        for model_dir, _ in MODELS:
            s_tc, mq = _cell_values(
                grid,
                model_dir,
                tier,
                algorithm,
                verbosity,
                problem="training_code_beams2d",
            )
            per_model.append((*_mean_std(s_tc), *_mean_std(mq)))
        if all(np.isnan(p[0]) and np.isnan(p[2]) for p in per_model):
            continue
        best_stc = _best([p[0] for p in per_model])
        best_mq = _best([p[2] for p in per_model])
        cells = []
        for i, (sm, ss, qm, qs) in enumerate(per_model):
            cells.append(_gray(_fmt(sm, ss, i == best_stc)))
            cells.append(_gray(_fmt(qm, qs, i == best_mq)))
        rows.append(_gray(label) + " & " + " & ".join(cells) + r" \\")
    if not rows:
        return []
    header = (
        r"\multicolumn{5}{l}{"
        + _gray(r"\textit{Beams2D (same tiers, for comparison)}")
        + r"} \\"
    )
    return [r"\midrule", header, *rows]


def _best(means: list[float]) -> int:
    """Index of the strictly-best model by *displayed* (2-dp) value; -1 on a tie."""
    disp = [float(f"{m:.2f}") if not np.isnan(m) else float("-inf") for m in means]
    hi = max(disp)
    if hi == float("-inf") or disp.count(hi) > 1:
        return -1
    return disp.index(hi)


def _seed_word(counts: list[int]) -> str:
    """Caption seed descriptor: a word for a uniform count, else a range."""
    lo, hi = min(counts), max(counts)
    if lo == hi:
        return _SEED_WORDS.get(lo, str(lo))
    return f"{lo}--{hi}"


def build_table(grid: Path, algorithm: str, verbosity: str) -> str:
    """Assemble the full LaTeX table from the grid."""
    # Collect mean/std per (tier, model) and the better-model flags per metric.
    body_rows: list[str] = []
    present: list[
        tuple[str, str]
    ] = []  # tiers emitted -> shared tiers for the gray block
    seed_counts: list[int] = []
    for tier, label in TIERS:
        per_model = []  # per model: (stc_mean, stc_std, mq_mean, mq_std)
        for model_dir, _ in MODELS:
            s_tc, mq = _cell_values(grid, model_dir, tier, algorithm, verbosity)
            if s_tc.size:
                seed_counts.append(s_tc.size)
            sm, ss = _mean_std(s_tc)
            qm, qs = _mean_std(mq)
            per_model.append((sm, ss, qm, qs))
        # Skip a tier with no data in any model (e.g. a problem run on a subset
        # of tiers) so the table shows only the tiers actually evaluated.
        if all(np.isnan(p[0]) and np.isnan(p[2]) for p in per_model):
            continue
        present.append((tier, label))
        # Bold the strictly-better model per metric, judged on displayed values.
        best_stc = _best([p[0] for p in per_model])
        best_mq = _best([p[2] for p in per_model])
        cells = []
        for i, (sm, ss, qm, qs) in enumerate(per_model):
            cells.append(_fmt(sm, ss, i == best_stc))
            cells.append(_fmt(qm, qs, i == best_mq))
        body_rows.append(f"{label:<{_LABEL_WIDTH}}& " + " & ".join(cells) + r" \\")

    compare_rows = (
        [] if _IS_BEAMS else _beams_comparison(grid, algorithm, verbosity, present)
    )
    seeds = _seed_word(seed_counts) if seed_counts else "?"
    header_models = " & ".join(f"\\multicolumn{{2}}{{c}}{{{lab}}}" for _, lab in MODELS)
    metric_header = " & ".join(
        [r"\textbf{$S_{\text{tc}}\,\uparrow$} & \textbf{MQ\,$\uparrow$}"] * len(MODELS)
    )
    cmids = " ".join(
        f"\\cmidrule(lr){{{2 * i + 2}-{2 * i + 3}}}" for i in range(len(MODELS))
    )

    return "\n".join(
        [
            "% Auto-generated by benchmarks/evaluations/plots/gen_tc_table.py -- do not edit by hand.",
            f"% Source: {grid}/models (algorithm={algorithm}, {verbosity}). Regenerate after a grid update.",
            r"\begin{table}[t]",
            r"\centering",
            (
                r"\caption[\new{Training-code results"
                + _PROBLEM_PHRASE
                + r"}]{\new{Training-code results"
                + _PROBLEM_PHRASE
                + r" (mean $\pm$ std over "
                + seeds
                + r" seeds, terse prompts). "
                r"$S_{\text{tc}}$ = composite score; MQ = graded model-quality term "
                r"($\min(1,\ \mathrm{MMD}_{\text{ref}}/\mathrm{MMD}_{\text{agent}})$, per seed). "
                r"\textbf{Bold} = better model per tier per metric."
                + _GRAY_NOTE
                + r"}}"
            ),
            r"\label{" + _LABEL + "}",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lcccc@{}}",
            r"\toprule",
            f" & {header_models} \\\\",
            cmids,
            f"\\textbf{{Tier}} & {metric_header} \\\\",
            r"\midrule",
            *body_rows,
            *compare_rows,
            r"\bottomrule",
            r"\end{tabular*}",
            r"\end{table}",
            "",
        ]
    )


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--grid",
        type=Path,
        default=root / "benchmarks/evaluations/results/grid_100ep",
        help="grid root (contains models/)",
    )
    parser.add_argument("--algorithm", default="cgan_cnn_2d", help="algorithm subtree")
    parser.add_argument("--verbosity", default="terse", help="prompt verbosity")
    parser.add_argument(
        "--out",
        type=Path,
        default=root / "EngiAI-JMD-2026-Correct/tables/training_code.tex",
        help="output .tex path",
    )
    args = parser.parse_args()

    tex = build_table(args.grid, args.algorithm, args.verbosity)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(tex)
    print(tex)
    print(f"[written] {args.out}")


if __name__ == "__main__":
    main()
