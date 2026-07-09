"""Structural code-novelty scoring for the training-code benchmark.

Measures how structurally different a candidate training script is from a set of
reference sources (the engiopt cgan template). Used as a RECORDED diagnostic -- it
is most informative for the T6 "open synthesis" tier, where the agent is asked to
author a genuinely NOVEL algorithm rather than reproduce the reference; the
fill-blank tiers (T2-T5) are derived from the reference and so score near 0 by
design.

Name-agnostic: novelty is computed over the sequence of AST node *types*, so
renaming variables/classes or reformatting does not inflate it -- only structural
divergence does.
"""

from __future__ import annotations

import ast
import difflib


def _ast_node_types(src: str) -> list[str]:
    """The pre-order sequence of AST node type names (structure, name-agnostic)."""
    return [type(node).__name__ for node in ast.walk(ast.parse(src))]


def code_novelty(candidate_src: str, reference_srcs: list[str]) -> float | None:
    """Return 1.0 (maximally novel) .. 0.0 (structurally identical to a reference).

    ``novelty = 1 - max structural similarity to any reference``, where similarity
    is the difflib ratio over the AST-node-type sequences. Returns ``None`` if the
    candidate doesn't parse or no reference parses (inconclusive -- callers record
    it as missing rather than as maximally novel).
    """
    try:
        cand = _ast_node_types(candidate_src)
    except SyntaxError:
        return None
    if not cand:
        return None

    sims: list[float] = []
    for ref in reference_srcs:
        try:
            ref_types = _ast_node_types(ref)
        except SyntaxError:
            continue
        sims.append(difflib.SequenceMatcher(None, cand, ref_types).ratio())
    if not sims:
        return None
    return round(1.0 - max(sims), 4)
