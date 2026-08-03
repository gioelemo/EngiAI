"""Unit tests for the pure helpers of scripts/harvest_trained_scripts.py.

The network-bound resolution (wandb download + Weave fetch + strict-load) is
exercised end-to-end by the harvest runs themselves; here we only pin the small
deterministic helpers so a refactor can't silently change seed parsing or the
wandb->weave project mapping the harvester relies on.
"""

from __future__ import annotations

import pytest

from scripts.harvest_trained_scripts import _parse_seeds, _weave_from_wandb


@pytest.mark.unit
@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("1-10", list(range(1, 11))),
        ("3-5", [3, 4, 5]),
        ("1,2,5", [1, 2, 5]),
        ("7", [7]),
        ("2, 4 , 6", [2, 4, 6]),
    ],
)
def test_parse_seeds(spec: str, expected: list[int]) -> None:
    assert _parse_seeds(spec) == expected


@pytest.mark.unit
def test_weave_from_wandb_maps_grid_prefix() -> None:
    # The cell's Weave project mirrors the wandb one with the engiai-grid prefix.
    assert (
        _weave_from_wandb("gioelemo-ethz", "engiopt-grid-photonics-gpt-5-mini-t6v2")
        == "gioelemo-ethz/engiai-grid-photonics-gpt-5-mini-t6v2"
    )
    assert (
        _weave_from_wandb("ent", "engiopt-grid-gemini-3-flash-preview-t6v2")
        == "ent/engiai-grid-gemini-3-flash-preview-t6v2"
    )


@pytest.mark.unit
def test_weave_from_wandb_leaves_non_grid_project_untouched() -> None:
    # A project without the engiopt-grid prefix passes through unchanged.
    assert _weave_from_wandb("ent", "engiopt-clean-100") == "ent/engiopt-clean-100"
