"""Problem type definitions and registry for EngiBench integration.

This is the SINGLE FILE to update when adding a new problem type:
1. Add import for the problem class
2. Add to ProblemId Literal type
3. Add to PROBLEM_CLASSES mapping

Everything else (SUPPORTED_PROBLEMS, registries) is derived automatically.
"""

import logging
import os
from typing import Literal, get_args

from engibench.problems.beams2d.v1 import Beams2D  # type: ignore[import-untyped]
from engibench.problems.photonics2d.v0 import (
    Photonics2D,  # type: ignore[import-untyped]
)

logger = logging.getLogger(__name__)

# Type alias for problem IDs - this is the single source of truth for supported problems
ProblemId = Literal["beams2d", "photonics2d"]

# Map problem IDs to their class implementations
PROBLEM_CLASSES = {
    "beams2d": Beams2D,
    "photonics2d": Photonics2D,
}

# Supported problem types - automatically derived from ProblemId
SUPPORTED_PROBLEMS = list(get_args(ProblemId))

# Env var the eval harness sets per training-code run to bind the whole pipeline
# to the registered benchmark's problem (see ``harness_problem_id``).
PROBLEM_ID_ENV_VAR = "TRAINING_CODE_PROBLEM_ID"


def harness_problem_id(problem_id: str) -> str:
    """Return the harness-injected ``problem_id`` if set, else ``problem_id``.

    The evaluation harness sets ``TRAINING_CODE_PROBLEM_ID`` per training-code run
    (from the registered benchmark, e.g. ``training_code_photonics2d`` ->
    ``photonics2d``) so the whole pipeline -- SLURM training, the local dry-run,
    contract validation, and model evaluation -- targets that problem without the
    prompt having to name it. Unset -> the tool/agent-supplied value (default
    ``beams2d``), so behaviour is unchanged when the harness does not set it.

    The override is stripped and validated against :data:`SUPPORTED_PROBLEMS`; an
    empty/whitespace or unsupported value (e.g. a typo in a manual export) is
    ignored with a warning and the supplied ``problem_id`` is kept, rather than
    silently binding the pipeline to a bogus problem.
    """
    override = os.getenv(PROBLEM_ID_ENV_VAR)
    override = override.strip() if override else ""
    if not override:
        return problem_id
    if override not in SUPPORTED_PROBLEMS:
        logger.warning(
            "Ignoring %s=%r (not a supported problem: %s); using %r.",
            PROBLEM_ID_ENV_VAR,
            override,
            ", ".join(SUPPORTED_PROBLEMS),
            problem_id,
        )
        return problem_id
    if override != problem_id:
        logger.debug(
            "%s overriding problem_id %r -> %r",
            PROBLEM_ID_ENV_VAR,
            problem_id,
            override,
        )
    return override


# Export problem classes for type hints
__all__ = [
    "PROBLEM_CLASSES",
    "PROBLEM_ID_ENV_VAR",
    "SUPPORTED_PROBLEMS",
    "Beams2D",
    "Photonics2D",
    "ProblemId",
    "harness_problem_id",
]
