"""Generate the tool-calling table (LaTeX) with gradient-shaded cells.

Replaces the rendered ``tool_heatmap_*.pdf`` figures with a real table, in the
style of the EngiBench results tables: each cell carries a ``\\cellcolor`` whose
tint is a linear interpolation between the minimum and maximum value in its
normalisation group. The numbers stay selectable text, scale with the document
font, and survive a column-width change -- none of which is true of a rendered
heatmap.

Reads the same per-sample records the heatmap plots use:
``results/models/{model}/{problem}/{prompt_style}/{rag_status}/design_data.json``

Shading encodes MAGNITUDE, not quality. A tool called more often is not
"better", so the caption must not borrow EngiBench's "best" wording.

Usage::

    python benchmarks/evaluations/plots/gen_tool_table.py \\
        --results-dir benchmarks/evaluations/results/models_backup_200ep_20260713 \\
        --problem beams2d --styles full workflow-conditional \\
        --output <paper>/tables/tool_usage.tex
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from benchmarks.shared.problem_registry import list_problems

# Column order (results dir name, display label). Matches the paper's figures.
MODELS = [
    ("openai_gpt-5-mini", "GPT-5-mini"),
    ("google_genai_gemini-3-flash-preview", "Gemini-3-Flash"),
    ("ollama_qwen3_4b-instruct-2507-q8_0", "Qwen3-4B-Q8"),
    ("ollama_qwen3.5_4b-q8_0", "Qwen3.5-4B-Q8"),
]

# Prompt-style dir name -> display label used in the paper (\textsc{...}).
STYLE_LABELS = {
    "full": "Full",
    "natural": "Natural",
    "workflow-conditional": "W-Cond",
    "workflow-random": "W-Rand",
    "workflow-distractor": "W-Distract",
    "workflow-derived-params": "W-Derived",
    "workflow-multi-export": "W-Multi",
    # HPC-orchestration prompt styles (problem hpc_train_beams2d).
    "hpc-train-cgan": "Explicit",
    "hpc-train-diff": "Explicit (diffusion)",
    "hpc-train-natural-cgan": "Natural",
    "hpc-train-natural-diff": "Natural (diffusion)",
}

# Completion mode rows. Fixed pipeline ORDER -- unlike call counts, these steps
# happen in sequence, and sorting them by frequency would scramble the workflow
# the table exists to show.
COMPLETION_STEPS = [
    ("tool_generate_training_command", "Generate cmd"),
    ("tool_submit_slurm_job", "Submit job"),
    ("tool_monitor_job_until_complete", "Monitor job"),
    ("tool_evaluate_model", "Evaluate"),
]

# Scores, not call counts -- they live in the same tool_* namespace.
EXCLUDED_COLUMNS = {"tool_efficiency_score", "tool_completion_score"}

# Cap the tint so black text stays legible on the darkest cell. Pure blue!100
# is far too dark to read a number through.
MAX_TINT = 65


@dataclass(frozen=True)
class TableOptions:
    """Presentation knobs, grouped so build_table keeps a readable signature."""

    label: str = "tab:tool_usage"
    normalize: str = "style"
    single_column: bool = False
    problem_phrase: str = ""
    note: str = ""
    # "calls": average invocations per sample. "completion": fraction of samples
    # that reached the step at all, shown as k/n -- a Bernoulli std adds no
    # information over the mean and reads like a spurious precision claim.
    mode: str = "calls"
    # Which model columns to render. HPC ran only the two cloud backends.
    models: tuple[tuple[str, str], ...] = ()
    # Completion mode only: print "70% +/-48.3" instead of "7/10". The std is a
    # deterministic function of the mean for a binary outcome
    # (sqrt(p(1-p)*n/(n-1))), so it adds no information -- it is available for
    # consistency with the other tables, which all report mean +/- std.
    show_std: bool = False


def load_cell(results_dir: Path, model: str, problem: str, style: str, rag: str):
    """Per-sample tool-call records for one (model, problem, style) cell.

    Returns an empty list when the cell was not run, which is a real state --
    not every model was run on every prompt style -- and must be distinguished
    from a cell whose tools were all called zero times.
    """
    path = results_dir / model / problem / style / rag / "design_data.json"
    if not path.exists():
        return []
    with path.open() as fh:
        records = json.load(fh)
    return records if isinstance(records, list) else [records]


def tool_stats(records: list[dict], tools: list[str]) -> dict[str, tuple[float, float]]:
    """Mean and population std of each tool's call count across samples.

    A tool absent from a record counts as zero calls, matching the heatmap's
    ``fillna(0)``: the tool exists in the agent's schema, and this sample did
    not reach for it.
    """
    out: dict[str, tuple[float, float]] = {}
    for tool in tools:
        values = [float(rec.get(tool, 0) or 0) for rec in records]
        if not values:
            out[tool] = (float("nan"), float("nan"))
            continue
        mean = statistics.fmean(values)
        std = statistics.pstdev(values) if len(values) > 1 else 0.0
        out[tool] = (mean, std)
    return out


def discover_tools(cells: dict[tuple[str, str], list[dict]]) -> list[str]:
    """Union of tool columns across every cell, busiest first.

    Union rather than intersection: a tool only one model ever calls is exactly
    the kind of divergence the table exists to show, and an intersection would
    silently drop it.
    """
    seen: set[str] = set()
    for records in cells.values():
        for rec in records:
            seen.update(
                k for k in rec if k.startswith("tool_") and k not in EXCLUDED_COLUMNS
            )
    totals = {
        tool: sum(
            float(rec.get(tool, 0) or 0) for recs in cells.values() for rec in recs
        )
        for tool in seen
    }
    return sorted(seen, key=lambda t: (-totals[t], t))


def tint(value: float, lo: float, hi: float) -> int:
    """Linear interpolation from value to a 0..MAX_TINT colour percentage."""
    if hi <= lo:
        return 0
    frac = (value - lo) / (hi - lo)
    return round(max(0.0, min(1.0, frac)) * MAX_TINT)


def latex_escape(name: str) -> str:
    return name.replace("_", r"\_")


def build_table(
    cells: dict[tuple[str, str], list[dict]],
    tools: list[str],
    styles: list[str],
    problem: str,
    opts: TableOptions,
) -> str:
    """Render the LaTeX table."""
    models = list(opts.models) or MODELS
    completion = opts.mode == "completion"
    rows = COMPLETION_STEPS if completion else [(t, None) for t in tools]
    stats = {
        key: tool_stats(records, tools) for key, records in cells.items() if records
    }

    # Normalisation groups decide what a shade means. Per style, a column block
    # is comparable within itself; per row, tools with different natural call
    # rates become comparable; global makes every cell in the table comparable.
    def group_values(style: str, tool: str) -> list[float]:
        if opts.normalize == "row":
            keys = [(m, s) for m, _ in models for s in styles]
            return [
                stats[k][tool][0]
                for k in keys
                if k in stats and stats[k][tool][0] == stats[k][tool][0]
            ]
        if opts.normalize == "global":
            return [
                stats[k][t][0]
                for k in stats
                for t in tools
                if stats[k][t][0] == stats[k][t][0]
            ]
        keys = [(m, style) for m, _ in models]
        return [
            stats[k][t][0]
            for k in keys
            if k in stats
            for t in tools
            if stats[k][t][0] == stats[k][t][0]
        ]

    width = "columnwidth" if opts.single_column else "textwidth"
    has_missing = any(not recs for recs in cells.values())

    n_cols = len(models) * len(styles)
    col_spec = "l" + "c" * n_cols

    header_groups = " & ".join(
        rf"\multicolumn{{{len(models)}}}{{c}}{{\textsc{{{STYLE_LABELS.get(s, s)}}}}}"
        for s in styles
    )
    cmids = " ".join(
        rf"\cmidrule(lr){{{2 + i * len(models)}-{1 + (i + 1) * len(models)}}}"
        for i in range(len(styles))
    )
    model_row = " & ".join(label for _ in styles for _, label in models)

    body = []
    for tool, label in rows:
        row = [label or rf"\texttt{{{latex_escape(tool.replace('tool_', ''))}}}"]
        for style in styles:
            # Completion is a rate in [0, 1] with a fixed meaning, so shade it
            # absolutely. Call counts have no natural ceiling and stay relative.
            if completion:
                lo, hi = 0.0, 1.0
            else:
                values = group_values(style, tool)
                lo, hi = (min(values), max(values)) if values else (0.0, 0.0)
            for model, _ in models:
                key = (model, style)
                if key not in stats:
                    row.append(r"\textcolor{black!40}{--}")
                    continue
                if completion:
                    records = cells[key]
                    reached = sum(
                        1 for rec in records if float(rec.get(tool, 0) or 0) > 0
                    )
                    n = len(records)
                    rate = reached / n
                    shade = tint(rate, lo, hi)
                    if opts.show_std:
                        # Sample std (ddof=1), matching the published heatmaps.
                        sd = (
                            math.sqrt(n / (n - 1) * rate * (1 - rate)) if n > 1 else 0.0
                        )
                        cell = rf"{100 * rate:.0f}\%\tiny{{$\pm${100 * sd:.1f}}}"
                    else:
                        cell = rf"{reached}/{n}"
                else:
                    mean, std = stats[key][tool]
                    shade = tint(mean, lo, hi)
                    cell = rf"{mean:.1f}\tiny{{$\pm${std:.1f}}}"
                row.append(rf"\cellcolor{{toolshade!{shade}}}{cell}")
        body.append(" & ".join(row) + r" \\")

    styles_phrase = " and ".join(
        rf"\textsc{{{STYLE_LABELS.get(s, s)}}}" for s in styles
    )
    src = f"{problem}, {'/'.join(styles)}"

    return "\n".join(
        [
            "% Auto-generated by benchmarks/evaluations/plots/gen_tool_table.py "
            "-- do not edit by hand.",
            f"% Source: {src}. Regenerate after a results update.",
            r"% Requires \usepackage{colortbl} and the toolshade colour "
            r"(see the preamble).",
            r"\begin{table}[t]" if opts.single_column else r"\begin{table*}[t]",
            r"\centering",
            (
                rf"\caption[{'Workflow step completion' if completion else 'Tool-calling counts'}"
                + opts.problem_phrase
                + rf"]{{{'Workflow step completion' if completion else 'Tool-calling counts'}"
                + opts.problem_phrase
                + r" for the "
                + styles_phrase
                + (
                    (
                        r" prompt styles: average completion rate per workflow "
                        r"step (mean $\pm$ std over the runs in that cell). "
                        r"Shading is the completion rate."
                        if opts.show_std
                        else r" prompt styles: runs reaching each workflow step, "
                        r"out of the total runs for that cell. Shading is the "
                        r"completion rate."
                    )
                    if completion
                    else r" prompt styles: average calls per tool per sample "
                    r"(mean $\pm$ std). Cell shading is a linear interpolation "
                    r"between the smallest and largest average within each prompt "
                    r"style, and encodes how often a tool was called, not how well."
                )
                # Only explain the dash when one is actually shown -- a legend for a
                # symbol the reader cannot find is worse than no legend.
                + (r" A dash marks a cell that was not run." if has_missing else "")
                + (f" {opts.note}" if opts.note else "")
                + r"}"
            ),
            rf"\label{{{opts.label}}}",
            r"\scriptsize" if opts.single_column else r"\footnotesize",
            r"\setlength{\tabcolsep}{4pt}",
            rf"\begin{{tabular*}}{{\{width}}}{{@{{\extracolsep{{\fill}}}}{col_spec}@{{}}}}",
            r"\toprule",
            " & " + header_groups + r" \\",
            cmids,
            rf"\textbf{{{'Step' if completion else 'Tool'}}} & " + model_row + r" \\",
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular*}",
            r"\end{table}" if opts.single_column else r"\end{table*}",
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("benchmarks/evaluations/results/models_backup_200ep_20260713"),
        help="directory holding {model}/{problem}/{style}/{rag}/design_data.json",
    )
    # choices from the registry, so an unregistered name is rejected here
    # rather than failing somewhere downstream. Enforced repo-wide by
    # tests/test_benchmarks/test_problem_cli_choices.py.
    parser.add_argument("--problem", default="beams2d", choices=list_problems())
    parser.add_argument(
        "--styles",
        nargs="+",
        default=["full", "workflow-conditional"],
        help="prompt-style directories, in column order",
    )
    parser.add_argument("--rag", default="no_rag")
    parser.add_argument(
        "--normalize",
        choices=["style", "row", "global"],
        default="style",
        help="what a shade is relative to (default: within each prompt style)",
    )
    parser.add_argument(
        "--label", default="tab:tool_usage", help="LaTeX label for the table"
    )
    parser.add_argument(
        "--mode",
        choices=["calls", "completion"],
        default="calls",
        help="calls: average invocations. completion: runs reaching each step (k/n)",
    )
    parser.add_argument(
        "--show-std",
        action="store_true",
        help="completion mode: print '70%% +/-48.3' instead of '7/10'",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        help="subset of model directory names, in column order",
    )
    parser.add_argument(
        "--single-column",
        action="store_true",
        help="emit table/columnwidth instead of table*/textwidth",
    )
    parser.add_argument(
        "--problem-phrase",
        default="",
        help='appended to the caption title, e.g. " on Photonics2D"',
    )
    parser.add_argument(
        "--note", default="", help="sentence appended to the caption (a finding)"
    )
    parser.add_argument("--output", type=Path, help="write here instead of stdout")
    args = parser.parse_args()

    selected = [(m, dict(MODELS)[m]) for m in args.models] if args.models else MODELS
    cells = {
        (model, style): load_cell(
            args.results_dir, model, args.problem, style, args.rag
        )
        for model, _ in selected
        for style in args.styles
    }
    missing = [k for k, v in cells.items() if not v]
    for model, style in missing:
        print(f"warning: no data for {model} / {style}", file=sys.stderr)

    tools = (
        [t for t, _ in COMPLETION_STEPS]
        if args.mode == "completion"
        else discover_tools(cells)
    )
    if not tools:
        raise SystemExit("no tool_* columns found -- check --results-dir and --problem")

    table = build_table(
        cells,
        tools,
        args.styles,
        args.problem,
        TableOptions(
            label=args.label,
            normalize=args.normalize,
            single_column=args.single_column,
            problem_phrase=args.problem_phrase,
            note=args.note,
            mode=args.mode,
            show_std=args.show_std,
            models=tuple((m, dict(MODELS)[m]) for m in args.models)
            if args.models
            else (),
        ),
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(table)
        print(f"wrote {args.output} ({len(tools)} tools x {len(cells)} cells)")
    else:
        print(table)


if __name__ == "__main__":
    main()
