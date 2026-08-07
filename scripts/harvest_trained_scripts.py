#!/usr/bin/env python3
"""Harvest the exact per-trial TRAINED T6v2 scripts from Weave (portability-probe input).

The local ``outputs/training_scripts/`` directory is a messy accumulator: it holds
every ``write_training_script`` DRAFT the agent wrote, plus eval adapters/wrappers,
not just the script whose model was actually trained and scored on the cluster.
Running ``scripts/portability_probe.py`` over it therefore counts scripts that were
never trained -- inflating the denominator with dead drafts.

This harvester reproduces the resolution the novel-design figure uses
(``scripts/extract_novel_designs.py``): for each trained checkpoint (a wandb model
artifact aliased ``seed_{N}``), it fetches the cell's Weave-logged
``write_training_script`` scripts and keeps the ONE that strict-loads that
checkpoint -- by construction the script that produced that trained model. The
output directory then holds exactly one script per trained trial (named
``<model>_seed<N>.py``), the faithful input for the portability probe.

Example (both Photonics2D T6v2 cells, all ten seeds)::

    python scripts/harvest_trained_scripts.py --problem photonics2d \
        --entity gioelemo-ethz \
        --project "gpt-5-mini=engiopt-grid-photonics-gpt-5-mini-t6v2" \
        --project "gemini-3-flash=engiopt-grid-photonics-gemini-3-flash-preview-t6v2" \
        --out-dir outputs/portability/trained_photonics2d \
        --manifest outputs/portability/trained_photonics2d/manifest.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.extract_novel_designs import (  # noqa: E402
    _SUFFIXES,
    build_from_candidate,
    configure_cli_logging,
    download_checkpoint,
    fetch_weave_scripts,
)

# Tried in order when a run config did not record ``latent_dim``; a strict
# state-dict load only succeeds at the dimension the model was built with, so
# probing a few is unambiguous (a wrong dim just raises and is skipped).
_FALLBACK_LATENT_DIMS = (32, 64, 128, 16, 256)


# Named explicitly rather than via __name__: run as a script -- which is how
# these are documented and invoked -- __name__ is "__main__", a sibling of
# "scripts" under root, so the handler configure_cli_logging installs would
# never see these records and every info line would vanish.
logger = logging.getLogger("scripts.harvest_trained_scripts")


def _weave_from_wandb(entity: str, project: str) -> str:
    """The cell's Weave project mirrors the wandb one (engiopt-grid -> engiai-grid)."""
    return f"{entity}/{project.replace('engiopt-grid', 'engiai-grid')}"


def _match_trained_script(  # noqa: PLR0913
    candidates: list[Path],
    ckpt: Any,
    latent_dim: int | None,
    *,
    problem_id: str,
    device: Any,
    conditions_tensor: Any,
    design_shape: tuple[int, ...],
) -> tuple[Path | None, bool]:
    """The candidate whose authored class strict-loads ``ckpt`` AND runs (the trained one).

    A checkpoint loads cleanly only into the architecture that produced it, so a
    successful strict ``load_state_dict`` identifies the trained *architecture*. But
    several drafts in a trial can share that architecture while differing in
    non-architectural code (a stray unimported ``torch`` reference, a broken sampler),
    so a bare strict-load can latch onto a buggy draft. We therefore prefer a
    candidate that also *samples* without error -- the faithful runnable trained
    script -- and fall back to a load-only match only if none runs (never dropping a
    resolved trial). ``latent_dim`` from the run config is used when present;
    otherwise a few common dims are tried (only the correct one loads).

    Returns ``(script, runs)`` where ``runs`` is ``True`` for a load+sample match.
    """
    from benchmarks.shared.functional_adapter import route_conditions
    from src.tools.functional_eval import sample_designs

    dims = [latent_dim] if latent_dim is not None else list(_FALLBACK_LATENT_DIMS)
    fallback: Path | None = None  # first strict-load match, used only if none runs
    for cand in candidates:
        for dim in dims:
            try:
                module, model, contract = build_from_candidate(
                    cand, ckpt, dim, problem_id=problem_id, device=device
                )
            except Exception:  # wrong class / dim / no CONTRACT / import error
                continue
            if fallback is None:
                fallback = cand
            try:
                routed = route_conditions(
                    conditions_tensor, contract.conditioning_layout
                )
                sample_designs(
                    module,
                    model,
                    routed,
                    n_samples=int(conditions_tensor.shape[0]),
                    latent_dim=dim,
                    design_shape=design_shape,
                    device=device,
                )
            except Exception:  # loads but does not run -> a buggy draft; keep looking
                continue
            return cand, True
    return fallback, False


def _parse_seeds(spec: str) -> list[int]:
    """``"1-10"`` or ``"1,2,5"`` -> list of ints."""
    if "-" in spec and "," not in spec:
        lo, hi = (int(x) for x in spec.split("-", 1))
        return list(range(lo, hi + 1))
    return [int(x) for x in spec.split(",") if x.strip()]


def harvest(  # noqa: PLR0913
    problem: str,
    entity: str,
    projects: list[tuple[str, str]],
    seeds: list[int],
    out_dir: Path,
    device: Any,
) -> list[dict[str, Any]]:
    """Resolve + write one trained script per (project, seed); return manifest rows."""
    from src.tools.functional_eval import _build_problem, _sample_conditions

    out_dir.mkdir(parents=True, exist_ok=True)
    # A couple of real conditions on the source problem, so the runnability check
    # (strict-load + sample) exercises each candidate's forward + sampler paths.
    prob = _build_problem(problem, 1)
    design_shape = tuple(prob.design_space.shape)
    conditions_tensor, _sampled, _real = _sample_conditions(prob, 2, device, 1)

    rows: list[dict[str, Any]] = []
    for label, project in projects:
        weave_dir = fetch_weave_scripts(_weave_from_wandb(entity, project))
        candidates = sorted(weave_dir.glob("*.py"))
        logger.info(
            f"[{label}] {project}: {len(candidates)} weave scripts to match against"
        )
        for seed in seeds:
            row: dict[str, Any] = {
                "problem": problem,
                "model": label,
                "seed": seed,
                "resolved": 0,
                "runs": 0,
                "suffix": "",
                "sha8": "",
                "source": "",
            }
            try:
                ckpt, latent_dim, suffix = download_checkpoint(
                    entity=entity,
                    project=project,
                    problem_id=problem,
                    algorithm="cgan_cnn_2d",
                    seed=seed,
                    device=device,
                    suffixes=_SUFFIXES,
                )
            except SystemExit as exc:
                logger.warning(f"  seed {seed}: no trained artifact ({exc})")
                row["source"] = "no-artifact"
                rows.append(row)
                continue
            row["suffix"] = suffix
            cand, runs = _match_trained_script(
                candidates,
                ckpt,
                latent_dim,
                problem_id=problem,
                device=device,
                conditions_tensor=conditions_tensor,
                design_shape=design_shape,
            )
            if cand is None:
                logger.warning(
                    f"  seed {seed}: no strict-load match among {len(candidates)}"
                )
                row["source"] = "no-match"
                rows.append(row)
                continue
            content = cand.read_text()
            sha8 = hashlib.sha1(content.encode()).hexdigest()[:8]
            out = out_dir / f"{label}_seed{seed}.py"
            out.write_text(content)
            tag = "" if runs else "  [load-only fallback, did not sample]"
            logger.info(
                f"  seed {seed}: matched {cand.name} -> {out.name} (sha {sha8}){tag}"
            )
            row.update(resolved=1, runs=int(runs), sha8=sha8, source=cand.name)
            rows.append(row)
    return rows


def _write_manifest(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "problem",
                "model",
                "seed",
                "resolved",
                "runs",
                "suffix",
                "sha8",
                "source",
            ],
        )
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--problem", required=True, choices=["beams2d", "photonics2d"])
    p.add_argument("--entity", required=True, help="wandb entity")
    p.add_argument(
        "--project",
        action="append",
        default=[],
        required=True,
        metavar="LABEL=PROJECT",
        help="a T6v2 cell's wandb project, prefixed with a short model label "
        "(repeatable), e.g. 'gpt-5-mini=engiopt-grid-photonics-gpt-5-mini-t6v2'",
    )
    p.add_argument("--seeds", default="1-10", help="'1-10' or '1,2,5' (default 1-10)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=None)
    args = p.parse_args()

    import torch as th

    device = th.device("cpu")  # strict-load only; CPU sidesteps MPS quirks

    projects: list[tuple[str, str]] = []
    for spec in args.project:
        label, _, project = spec.partition("=")
        if not project:
            raise SystemExit(f"--project must be LABEL=PROJECT, got {spec!r}")
        projects.append((label, project))

    rows = harvest(
        args.problem,
        args.entity,
        projects,
        _parse_seeds(args.seeds),
        args.out_dir,
        device,
    )

    n_ok = sum(r["resolved"] for r in rows)
    logger.info(
        f"\nHARVEST {args.problem}: {n_ok}/{len(rows)} trials resolved to a trained script"
    )
    manifest = args.manifest or (args.out_dir / "manifest.csv")
    _write_manifest(rows, manifest)
    logger.info(f"wrote manifest {manifest}")


if __name__ == "__main__":
    configure_cli_logging()
    main()
