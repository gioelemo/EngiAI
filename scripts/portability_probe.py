#!/usr/bin/env python3
"""Portability probe: cross-run problem-A-authored training scripts on problem B.

The training-code harness injects ``--problem-id`` so a single prompt targets any
EngiBench problem, and the EngiOpt template sizes itself from the problem at run
time. But in the open-synthesis tiers (T6v2) the AGENT writes the whole model, and
its code may still bake in problem-A-specific shapes -- e.g. a flatten dim
``nn.Linear(9216, ...)`` computed for beams2d's 50x100 designs, which then fails on
photonics2d's 120x120. This probe re-runs each beams2d-authored T6v2 script with
``--problem-id photonics2d`` (a 1-epoch dry-run) and records which transfer
unchanged vs which crash, emitting a small table for the paper's portability
footnote.

    python scripts/portability_probe.py \
        --scripts-dir outputs/training_scripts/t6v2 --problem-id photonics2d

The authored scripts live under gitignored ``outputs/``; point ``--scripts-dir`` at
wherever a grid saved them.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# A concise crash signature: the last exception-looking line of the traceback.
_EXC_LINE = ("Error", "Exception", "error:", "Traceback")


@dataclass
class ProbeResult:
    """One script's portability outcome on the target problem."""

    name: str
    transfers: bool
    duration_s: float
    error: str = ""  # concise crash reason when ``transfers`` is False


def _concise_error(stderr: str, stdout: str) -> str:
    """Pull the most informative one-line crash reason from a failed run."""
    lines = [ln.strip() for ln in (stderr + "\n" + stdout).splitlines() if ln.strip()]
    # Prefer the last "SomeError: message" line (the actual exception).
    for ln in reversed(lines):
        if any(tok in ln for tok in _EXC_LINE) and ":" in ln:
            return ln[:200]
    return (lines[-1][:200] if lines else "unknown error").strip()


def probe_script(
    script: Path,
    *,
    problem_id: str,
    n_epochs: int = 1,
    seed: int = 1,
    timeout_s: float = 180.0,
) -> ProbeResult:
    """Run ``script`` on ``problem_id`` for ``n_epochs`` and classify the outcome.

    A clean exit means the authored model constructs, does its forward pass, and
    completes a training epoch on the target problem's shape -- i.e. it transfers.
    A non-zero exit (a hardcoded-shape crash, a missing symbol, ...) or a timeout
    means it does not.
    """
    cmd = [
        sys.executable,
        str(script),
        "--problem-id",
        problem_id,
        "--n-epochs",
        str(n_epochs),
        "--seed",
        str(seed),
    ]
    # MPS often lacks a kernel the authored models hit; fall back to CPU so a
    # transfer failure reflects the CODE, not the device (matches the dry-run env).
    env = {**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1", "WANDB_MODE": "disabled"}
    start = time.monotonic()
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s, check=False, env=env
        )
    except subprocess.TimeoutExpired:
        return ProbeResult(script.name, False, timeout_s, f"timeout >{timeout_s:.0f}s")
    dur = time.monotonic() - start
    if proc.returncode == 0:
        return ProbeResult(script.name, True, dur)
    return ProbeResult(
        script.name, False, dur, _concise_error(proc.stderr, proc.stdout)
    )


def _render_markdown(results: list[ProbeResult], problem_id: str) -> str:
    n = len(results)
    k = sum(r.transfers for r in results)
    rows = [
        f"| `{r.name}` | {'✅ transfers' if r.transfers else '❌ crash'} | "
        f"{r.duration_s:.1f}s | {r.error or '-'} |"
        for r in results
    ]
    header = (
        f"# Portability probe -> {problem_id}\n\n"
        f"**{k}/{n} beams2d-authored T6v2 models transfer unchanged.**\n\n"
        "| script | outcome | time | crash reason |\n"
        "|--------|---------|------|--------------|\n"
    )
    return header + "\n".join(rows) + "\n"


def _render_csv(results: list[ProbeResult]) -> str:
    out = ["name,transfers,duration_s,error"]
    out += [
        f'{r.name},{int(r.transfers)},{r.duration_s:.1f},"{r.error}"' for r in results
    ]
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scripts-dir",
        default="outputs/training_scripts/t6v2",
        help="Directory of authored .py training scripts to probe.",
    )
    parser.add_argument("--problem-id", default="photonics2d")
    parser.add_argument("--n-epochs", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=180.0)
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
            problem_id=args.problem_id,
            n_epochs=args.n_epochs,
            timeout_s=args.timeout,
        )
        results.append(r)
        print(
            f"    -> {'transfers' if r.transfers else 'CRASH: ' + r.error}",
            file=sys.stderr,
        )

    table = (
        _render_markdown(results, args.problem_id)
        if args.format == "markdown"
        else _render_csv(results)
    )
    if args.out:
        Path(args.out).write_text(table)
        print(f"Wrote {args.out}", file=sys.stderr)
    else:
        print(table)

    k = sum(r.transfers for r in results)
    print(
        f"\nSUMMARY: {k}/{len(results)} transfer to {args.problem_id}", file=sys.stderr
    )


if __name__ == "__main__":
    main()
