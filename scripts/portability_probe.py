#!/usr/bin/env python3
"""Portability probe: cross-run problem-A-authored training scripts on problem B.

The training-code harness injects ``--problem-id`` so a single prompt targets any
EngiBench problem, and the EngiOpt template sizes itself from the problem at run
time. But in the open-synthesis tier (T6v2) the AGENT writes the whole model, and
its code may still bake in problem-A shapes -- e.g. a flatten dim
``nn.Linear(9216, ...)`` computed for beams2d's 50x100 designs, which then fails on
photonics2d's 120x120.

To make the transfer/failure split EMPIRICAL rather than inferred, each script is
run twice: a control pass on its SOURCE problem and the real pass on the TARGET
problem. The outcome is one of:

    broken-script      fails even on the source problem (a failed authoring attempt)
    ignores-problem-id runs on the target but never references ``args.problem_id``
                       (e.g. hardcodes ``Beams2D()`` -- a clean exit is not a real
                       transfer, it trained the wrong problem)
    transfers          runs on both AND honours ``args.problem_id``
    hardcoded-shape    runs on the source, crashes on the target with a shape error
                       (the portability failure)
    other-crash        runs on the source, crashes on the target for another reason
    timeout            timed out

Each run mirrors the harness local dry-run invocation
(``src/tools/training_code_gen.py::_run_local_dryrun``): ``--track --save-model
--batch-size 4 --sample-interval 1`` under ``WANDB_MODE=offline`` in a throwaway
cwd, so the sampler + checkpoint paths (where a baked-in shape surfaces) actually
run. If a script's Args reject one of those flags, the run retries with just the
core ``--problem-id/--n-epochs/--seed`` rather than counting it a crash. Emits a
small markdown/csv table for the paper's portability footnote.

    python scripts/portability_probe.py \
        --scripts-dir outputs/training_scripts/t6v2 \
        --source-problem beams2d --problem-id photonics2d

The authored scripts live under gitignored ``outputs/``; point ``--scripts-dir`` at
wherever a grid saved them.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

# Matches src/tools/training_code_gen.py::_LOCAL_DRYRUN_TIMEOUT_S -- budgets for a
# cold HF dataset download on the first run.
_LOCAL_DRYRUN_TIMEOUT_S = 600.0

# The last exception-looking line of a traceback.
_EXC_LINE = ("Error", "Exception", "error:", "Traceback")

# A hardcoded problem-A shape reaching a layer sized for it -- the portability
# failure this probe exists to surface.
_SHAPE_MARKERS = (
    "shapes cannot be multiplied",
    "size mismatch",
    "must match the size",
    "invalid for input of size",
    "Given groups",
    "Sizes of tensors must match",
    "output size is too small",
)

# A script honours the injected problem only if it USES the value at run time
# (the EngiOpt boilerplate does ``BUILTIN_PROBLEMS[args.problem_id]``); a script
# that declares --problem-id but hardcodes the problem in its body never will.
_PROBLEM_ID_USE = re.compile(r"\bargs\.problem_id\b")


@dataclass
class ProbeResult:
    """One script's portability outcome, from the source-control + target runs."""

    name: str
    category: str
    duration_s: float
    source_ok: bool = False  # ran cleanly on its own (source) problem
    target_ok: bool = False  # ran cleanly on the target problem
    uses_problem_id: bool = False
    error: str = ""  # concise reason for the decisive (target) crash

    @property
    def transfers(self) -> bool:
        return self.category == "transfers"


def _concise_error(stderr: str, stdout: str) -> str:
    """Most informative one-line crash reason, preferring stderr (the traceback).

    Mirrors the harness's ``tail_source = stderr or stdout`` so a stdout progress
    line (``val_error: 0.31`` ...) can't masquerade as the crash reason.
    """
    source = stderr.strip() or stdout.strip()
    # Strip rich/tyro box-border chars so a boxed message ("| ValueError: .. |")
    # yields the message, and a pure border line ("|___|") drops out entirely.
    box = "╭╮╰╯│─├┤┌┐└┘ \t"
    lines = [stripped for ln in source.splitlines() if (stripped := ln.strip(box))]
    for ln in reversed(lines):
        if any(tok in ln for tok in _EXC_LINE) and ":" in ln:
            return ln[:200]
    return (lines[-1][:200] if lines else "unknown error").strip()


def _shape_or_other(error: str) -> str:
    """A target-only crash is either a hardcoded-shape mismatch or something else."""
    return (
        "hardcoded-shape" if any(m in error for m in _SHAPE_MARKERS) else "other-crash"
    )


# The core CLI contract every authored script keeps (from the boilerplate Args).
def _core_argv(problem_id: str, n_epochs: int, seed: int) -> list[str]:
    return [
        "--problem-id",
        problem_id,
        "--n-epochs",
        str(n_epochs),
        "--seed",
        str(seed),
    ]


# Extra flags that mirror the harness dry-run so the sampler (B7 -> draw_batch ->
# B6) + checkpoint (B8) paths -- where a baked-in shape surfaces -- actually run.
# Not '--n-cpu': the harness adds it only conditionally and the T6v2 boilerplate
# Args omit it, so forcing it would make tyro reject every script.
_EXERCISE_ARGV = [
    "--track",
    "--save-model",
    "--batch-size",
    "4",
    "--sample-interval",
    "1",
]


def _exec(cmd: list[str], *, timeout_s: float, cwd: str) -> tuple[int | None, str, str]:
    """Run ``cmd`` in ``cwd`` (offline wandb, MPS->CPU fallback). Returns
    ``(returncode, stderr, stdout)``; ``returncode`` is ``None`` on timeout.

    Uses a new process session so a timeout kills the whole group -- authored
    scripts spawn DataLoader workers that ``subprocess`` alone would orphan.
    """
    env = {**os.environ, "WANDB_MODE": "offline", "WANDB_SILENT": "true"}
    env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd=cwd,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        proc.communicate()
        return None, "", ""
    else:
        return proc.returncode, err, out


def _run_once(  # noqa: PLR0913
    abs_script: str,
    problem_id: str,
    *,
    n_epochs: int,
    seed: int,
    timeout_s: float,
    cwd: str,
) -> tuple[int | None, str, str]:
    """Run a script on a problem with the sampler-exercising flags; if the script's
    Args reject one of them, retry with just the core flags rather than counting a
    CLI mismatch as a crash."""
    base = [sys.executable, abs_script, *_core_argv(problem_id, n_epochs, seed)]
    rc, err, out = _exec([*base, *_EXERCISE_ARGV], timeout_s=timeout_s, cwd=cwd)
    if rc not in (0, None) and "nrecognized" in (err + out).lower():
        rc, err, out = _exec(base, timeout_s=timeout_s, cwd=cwd)
    return rc, err, out


def probe_script(  # noqa: PLR0913
    script: Path,
    *,
    source_problem: str,
    target_problem: str,
    n_epochs: int = 1,
    seed: int = 1,
    timeout_s: float = _LOCAL_DRYRUN_TIMEOUT_S,
) -> ProbeResult:
    """Control-run ``script`` on ``source_problem``, then run it on ``target_problem``.

    See the module docstring for the six outcome categories; the classification is
    empirical (crashes on the target but not the source => portability, not a
    generally-broken script).
    """
    abs_script = str(script.resolve())
    uses_pid = bool(_PROBLEM_ID_USE.search(script.read_text(errors="replace")))
    start = time.monotonic()

    def _elapsed() -> float:
        return time.monotonic() - start

    # --- control pass: does it even run on its own problem? --------------------
    with tempfile.TemporaryDirectory(prefix="portability_probe_src_") as cwd:
        rc, err, out = _run_once(
            abs_script,
            source_problem,
            n_epochs=n_epochs,
            seed=seed,
            timeout_s=timeout_s,
            cwd=cwd,
        )
    if rc is None:
        return ProbeResult(script.name, "timeout", _elapsed(), error="control timeout")
    if rc != 0:
        return ProbeResult(
            script.name,
            "broken-script",
            _elapsed(),
            source_ok=False,
            uses_problem_id=uses_pid,
            error=_concise_error(err, out),
        )

    # --- target pass: does it transfer? ---------------------------------------
    with tempfile.TemporaryDirectory(prefix="portability_probe_tgt_") as cwd:
        rc, err, out = _run_once(
            abs_script,
            target_problem,
            n_epochs=n_epochs,
            seed=seed,
            timeout_s=timeout_s,
            cwd=cwd,
        )
    dur = _elapsed()
    if rc is None:
        return ProbeResult(
            script.name,
            "timeout",
            dur,
            source_ok=True,
            uses_problem_id=uses_pid,
            error="target timeout",
        )
    if rc == 0:
        category = "transfers" if uses_pid else "ignores-problem-id"
        return ProbeResult(
            script.name,
            category,
            dur,
            source_ok=True,
            target_ok=True,
            uses_problem_id=uses_pid,
        )
    error = _concise_error(err, out)
    return ProbeResult(
        script.name,
        _shape_or_other(error),
        dur,
        source_ok=True,
        uses_problem_id=uses_pid,
        error=error,
    )


def _tally(results: list[ProbeResult]) -> dict[str, int]:
    """Count outcomes per category."""
    counts: dict[str, int] = {}
    for r in results:
        counts[r.category] = counts.get(r.category, 0) + 1
    return counts


def _render_markdown(
    results: list[ProbeResult], source_problem: str, target_problem: str
) -> str:
    n = len(results)
    c = _tally(results)
    transfers = c.get("transfers", 0)
    parts = [
        f"{c[k]} {k}"
        for k in (
            "hardcoded-shape",
            "ignores-problem-id",
            "broken-script",
            "other-crash",
            "timeout",
        )
        if c.get(k)
    ]
    rows = [
        f"| `{r.name}` | {'✅ ' if r.transfers else '❌ '}{r.category} | "
        f"{r.duration_s:.1f}s | {r.error or '-'} |"
        for r in results
    ]
    header = (
        f"# Portability probe: {source_problem}-authored -> {target_problem}\n\n"
        f"**{transfers}/{n} models transfer unchanged.** "
        f"Of the {n - transfers} that do not: {', '.join(parts) or 'none'}. "
        f"(`hardcoded-shape` = runs on {source_problem} but crashes on "
        f"{target_problem}; `broken-script` = fails even on {source_problem}.)\n\n"
        "| script | outcome | time | crash reason |\n"
        "|--------|---------|------|--------------|\n"
    )
    return header + "\n".join(rows) + "\n"


def _render_csv(results: list[ProbeResult]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, quoting=csv.QUOTE_ALL)
    w.writerow(
        [
            "name",
            "category",
            "source_ok",
            "target_ok",
            "uses_problem_id",
            "duration_s",
            "error",
        ]
    )
    for r in results:
        w.writerow(
            [
                r.name,
                r.category,
                int(r.source_ok),
                int(r.target_ok),
                int(r.uses_problem_id),
                f"{r.duration_s:.1f}",
                r.error,
            ]
        )
    return buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--scripts-dir",
        default="outputs/training_scripts/t6v2",
        help="Directory of authored .py training scripts to probe.",
    )
    parser.add_argument("--source-problem", default="beams2d", help="Control problem.")
    parser.add_argument("--problem-id", default="photonics2d", help="Target problem.")
    parser.add_argument("--n-epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=_LOCAL_DRYRUN_TIMEOUT_S)
    parser.add_argument("--format", choices=["markdown", "csv"], default="markdown")
    parser.add_argument(
        "--out", default=None, help="Write the table here (else stdout)."
    )
    args = parser.parse_args()

    scripts_dir = Path(args.scripts_dir)
    scripts = sorted(p for p in scripts_dir.glob("*.py") if p.name != "__init__.py")
    if not scripts:
        sys.exit(f"No .py scripts found under {scripts_dir}")

    results: list[ProbeResult] = []
    for i, script in enumerate(scripts, 1):
        print(f"[{i}/{len(scripts)}] probing {script.name} ...", file=sys.stderr)
        r = probe_script(
            script,
            source_problem=args.source_problem,
            target_problem=args.problem_id,
            n_epochs=args.n_epochs,
            seed=args.seed,
            timeout_s=args.timeout,
        )
        results.append(r)
        print(
            f"    -> {r.category}{': ' + r.error if r.error else ''}", file=sys.stderr
        )

    table = (
        _render_markdown(results, args.source_problem, args.problem_id)
        if args.format == "markdown"
        else _render_csv(results)
    )
    if args.out:
        Path(args.out).write_text(table, encoding="utf-8")
        print(f"Wrote {args.out}", file=sys.stderr)
    else:
        print(table)

    c = _tally(results)
    breakdown = ", ".join(f"{v} {k}" for k, v in sorted(c.items()))
    print(
        f"\nSUMMARY: {c.get('transfers', 0)}/{len(results)} transfer "
        f"{args.source_problem} -> {args.problem_id} ({breakdown})",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
