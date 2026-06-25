"""Tests for the renamed + region-tagged source-of-truth.

`benchmarks/problems/training_code_beams2d/templates/cgan_cnn_2d/cgan_cnn_2d.py`
is the single file the blanker derives every tier from. These tests pin:

  * the exact set of tagged regions,
  * that the source (markers are comments) is valid Python,
  * that blanking nothing yields a runnable file that honours all four
    section-4 cross-file contracts (via contract_validator), and
  * that representative tier region-sets blank cleanly while preserving the
    class signatures, the `Generator = NetG` alias, and the B8 checkpoint.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from benchmarks.problems.training_code_beams2d.blanker import (
    available_regions,
    blank,
    parse_regions,
)
from benchmarks.shared.contract_validator import validate

_SOURCE_PATH = (
    Path(__file__).resolve().parents[2]
    / "benchmarks"
    / "problems"
    / "training_code_beams2d"
    / "templates"
    / "cgan_cnn_2d"
    / "cgan_cnn_2d.py"
)

# The canonical regions every non-functional tier draws from (t5 = all of them).
_EXPECTED_REGIONS = {
    "B1c",
    "B2",
    "B3.G.init",
    "B3.G.forward",
    "B3.D.init",
    "B3.D.forward",
    "B4a",
    "B4b",
    "B5",
    "B6",
    "B7",
}

# B9.sample is the functional-track sampler region -- present in the template but
# authored only by the *-func tiers (every other tier strips it).
_TAGGED_REGIONS = _EXPECTED_REGIONS | {"B9.sample"}

# Tier region-sets mirroring generate_prompts._CGAN_CNN_TIERS. (T4's "B3" expands
# to the four method-body regions; the *-func tiers add the B9.sample adapter.)
_TIER_REGIONS = {
    "t2": {"B2", "B6", "B7"},
    "t3": {"B4a", "B4b", "B5"},
    "t4": {"B3.G.init", "B3.G.forward", "B3.D.init", "B3.D.forward"},
    "t5": set(_EXPECTED_REGIONS),  # whole module: every canonical region
    "t4-func": {"B3.G.init", "B3.G.forward", "B3.D.init", "B3.D.forward", "B9.sample"},
    "t5-func": _EXPECTED_REGIONS | {"B9.sample"},
}


@pytest.fixture(scope="module")
def source() -> str:
    return _SOURCE_PATH.read_text()


def test_source_parses_as_python(source: str) -> None:
    ast.parse(source)  # markers are comments; the un-blanked source is valid


def test_tagged_regions_match_expected(source: str) -> None:
    assert available_regions(source) == _TAGGED_REGIONS


def test_every_region_is_blanked_by_some_tier(source: str) -> None:
    """No region is orphaned: the union of tier sets covers all markers."""
    union: set[str] = set()
    for regions in _TIER_REGIONS.values():
        union |= regions
    assert union == available_regions(source)


def test_blank_nothing_is_runnable_and_honours_contracts(
    source: str, tmp_path: Path
) -> None:
    """Markers stripped, code intact -> valid Python passing all 4 contracts.

    The contract check imports the candidate, which imports engibench. On
    Linux + Python 3.13.13 (the GitHub Actions runner) engibench's
    ``list_problems()`` initializer raises ``AttributeError: __file__``, so
    skip there rather than fail -- same guard as the contract_validator tests.
    """
    kept = blank(source, set())
    ast.parse(kept)  # still valid Python (engibench-independent)
    assert not parse_regions(kept)  # no real REGION/END markers remain

    try:
        import engibench.utils.all_problems  # noqa: F401
    except Exception as e:  # pragma: no cover - environment-specific guard
        pytest.skip(f"engibench.utils.all_problems is not importable: {e}")

    candidate = tmp_path / "cgan_cnn_2d_unblanked.py"
    candidate.write_text(kept)
    report = validate(candidate)
    assert report.symbol.ok, report.symbol.detail
    assert report.signature.ok, report.signature.detail
    assert report.checkpoint.ok, report.checkpoint.detail
    assert report.artifact_name.ok, report.artifact_name.detail
    assert report.ok


@pytest.mark.parametrize("tier", sorted(_TIER_REGIONS))
def test_each_tier_blanks_cleanly(source: str, tier: str) -> None:
    regions = _TIER_REGIONS[tier]
    out = blank(source, regions, contracts={r: f"contract for {r}" for r in regions})
    # Every targeted region produced a BLANK marker + fill placeholder.
    for region in regions:
        assert f"# BLANK {region}" in out
    assert out.count("<fill here>") == len(regions)
    # Preserved structure: class signatures, the alias, and the B8 checkpoint
    # contract survive in every tier.
    assert "class NetG(nn.Module):" in out
    assert "class NetD(nn.Module):" in out
    assert "Generator = NetG" in out
    assert '"generator": net_g.state_dict()' in out
    assert 'wandb.Artifact(f"{args.problem_id}_{args.algo}_generator"' in out


def test_t4_keeps_method_signatures_and_docstrings(source: str) -> None:
    """T4 blanks the NetG/NetD bodies but keeps signatures + shape contracts."""
    out = blank(source, _TIER_REGIONS["t4"])
    # Signatures + the forward shape-contract docstrings are preserved.
    assert "def __init__(" in out
    assert "def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:" in out
    assert "Forward pass for the Generator." in out  # docstring kept
    # Bodies are gone.
    assert "self.up_blocks = nn.Sequential(" not in out
    assert "z_feat = self.z_path(z)" not in out
    # Non-B3 regions remain intact (e.g. the training step still has code).
    assert "opt_g.zero_grad()" in out
