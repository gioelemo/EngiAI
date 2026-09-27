"""MMD-only evaluation for training-code problems whose per-design simulation is
prohibitively expensive.

The training-code scorer grades ``model_quality`` solely on the ``mmd`` value
(``clip(baseline_mmd / agent_mmd, 0, 1)``); ``iog/cog/fog`` require the problem's
``optimize()``/``simulate()`` solve (for photonics2d ~80 min for 50 designs) and
are surfaced only as diagnostics. This module computes the SAME ``mmd`` (and the
cheap ``dpp`` diversity) directly from the design tensors, skipping the simulation
loop, so a run whose problem sets ``TRAINING_CODE_MMD_ONLY`` reproduces the
identical ``model_quality`` at ~ms cost instead of timing out.

The in-process twin ``evaluate_cgan_mmd_only`` -- the photonics baseline eval, and
``engiopt.evaluate_model``'s canonical ``cgan_cnn_2d`` branch when
:func:`mmd_only_enabled` is true -- scores through :func:`mmd_only_metrics`. The
other grid eval paths honour the same flag through engiopt's metric registry
instead (``functional_eval._score_context`` computes only the cheap metrics; other
algorithms pass ``--metrics mmd dpp viol`` to ``python -m engiopt.evaluate``), so
the choice is made once by the harness. The graded metric, ``mmd``, is the same on
every path. ``viol`` is not: upstream declares it cheap, so the registry paths
report it, while this twin leaves it ``NaN``. Default (flag unset) is the full
oracle, iog/cog/fog included -- beams2d is unchanged.
"""

from __future__ import annotations

import math
import os
from typing import Any

# Heavy deps (numpy, engiopt.metrics, gymnasium) are imported lazily inside the
# function so importing this module stays cheap; mirror the repo convention.
# ruff: noqa: PLC0415

MMD_ONLY_ENV_VAR = "TRAINING_CODE_MMD_ONLY"


def mmd_only_enabled() -> bool:
    """True if the harness asked to skip the simulation-based eval metrics.

    Set per-run by ``evaluate_agent`` for problems whose ``simulate()`` is too
    expensive to run per design (mirrors the ``TRAINING_CODE_PROBLEM_ID`` /
    ``TRAINING_CODE_EPOCHS`` env levers).
    """
    return os.getenv(MMD_ONLY_ENV_VAR, "").strip().lower() in {"1", "true", "yes"}


def mmd_only_metrics(
    problem: Any, gen_designs: Any, dataset_designs: Any, sigma: float
) -> dict[str, float]:
    """Compute ``mmd`` (+ ``dpp``) WITHOUT the per-design optimize/simulate loop.

    Reproduces the ``mmd``/``dpp`` of engiopt's registered metrics
    (``engiopt.evaluation.metrics.builtin``, and of the ``engiopt.metrics.metrics``
    aggregate EngiOpt PR #75 removed) exactly -- same ``engiopt.metrics``
    primitives, same "flatten dataset designs only for Dict spaces" handling
    (photonics2d is a ``Box``, so that is a passthrough) -- and returns the full
    six-key lowercase schema so every downstream consumer (the twin's CSV, parsed
    by ``_parse_eval_csv``) keys it identically to the full oracle.
    ``iog/cog/fog/viol`` are ``NaN``.
    """
    import numpy as np
    from engiopt.metrics import dpp_diversity, mmd
    from gymnasium import spaces

    # Match EvaluationContext.ref_flat (and the pre-#75 engiopt.metrics.metrics):
    # dataset designs are flattened only for Dict design spaces. gen_designs are
    # already the correct (n, ...) array.
    if isinstance(problem.design_space, spaces.Dict):
        flattened_ds = np.array(
            [np.array(spaces.flatten(problem.design_space, d)) for d in dataset_designs]
        )
    else:
        flattened_ds = dataset_designs

    mmd_value = float(mmd(gen_designs, flattened_ds, sigma=sigma))
    dpp_value = float(dpp_diversity(gen_designs, sigma=sigma))
    nan = math.nan
    return {
        "iog": nan,
        "cog": nan,
        "fog": nan,
        "mmd": mmd_value,
        "dpp": dpp_value,
        "viol": nan,
    }
