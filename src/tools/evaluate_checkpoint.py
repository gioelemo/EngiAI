"""Evaluate one W&B checkpoint into a metrics CSV -- the CLI the baseline scripts run.

The ``generate_baselines.sh`` scripts used to call engiopt's per-algorithm
``engiopt.<algo>.evaluate_<algo>`` modules, which EngiOpt PR #75 deleted. This
goes through ``evaluate_model`` instead, so a baseline is produced by exactly the
code path that later grades an agent's model: W&B staging plus
``python -m engiopt.evaluate``, or the in-process MMD-only twin with ``--mmd-only``.

Usage::

    python -m src.tools.evaluate_checkpoint --problem-id beams2d \\
        --algorithm cgan_cnn_2d --seed 1 --wandb-entity engibench \\
        --wandb-project engiopt --output-csv out.csv
"""

from __future__ import annotations

import argparse
import os
import sys

from src.tools.algorithms import SUPPORTED_ALGORITHMS
from src.tools.mmd_eval import MMD_ONLY_ENV_VAR
from src.tools.problems import SUPPORTED_PROBLEMS


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--problem-id", required=True, choices=list(SUPPORTED_PROBLEMS))
    parser.add_argument(
        "--algorithm", required=True, choices=sorted(SUPPORTED_ALGORITHMS)
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n-samples", type=int, default=50)
    parser.add_argument("--sigma", type=float, default=10.0)
    parser.add_argument("--wandb-project", required=True)
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument(
        "--mmd-only",
        action="store_true",
        help="Compute mmd/dpp only, skipping the simulator-based metrics "
        "(photonics2d: the full eval is ~80 min per seed).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Evaluate the checkpoint; return a process exit code."""
    args = _parse_args(argv)
    if args.mmd_only:
        # Read by evaluate_model at call time, so it must be set before the call.
        os.environ[MMD_ONLY_ENV_VAR] = "1"

    # Deferred: it pulls in torch, and --help / argument errors should be instant.
    from src.tools.engiopt import evaluate_model  # noqa: PLC0415

    result = evaluate_model.invoke(
        {
            "problem_id": args.problem_id,
            "algorithm": args.algorithm,
            "seed": args.seed,
            "n_samples": args.n_samples,
            "sigma": args.sigma,
            "wandb_entity": args.wandb_entity,
            "wandb_project": args.wandb_project,
            "output_csv": args.output_csv,
        }
    )
    if not result.get("success"):
        print(result.get("error", "evaluation failed"), file=sys.stderr)
        return 1
    print(result.get("message") or f"Wrote {args.output_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
