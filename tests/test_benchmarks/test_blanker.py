"""Tests for the training-code blanker.

Exercised against small synthetic tagged fixtures rather than the real
renamed cgan_cnn_2d.py (a separate content artifact), so the tool's behaviour
is pinned independently of the source-of-truth.

Every test runs against BOTH per-problem copies of the module. beams2d and
photonics2d currently ship byte-identical blankers, so the parametrisation
costs nothing today and catches the copies drifting apart tomorrow.
"""

from __future__ import annotations

import ast
import importlib
import pathlib
import textwrap

import pytest

_BLANKER_MODULES = [
    "benchmarks.problems.training_code_beams2d.blanker",
    "benchmarks.problems.training_code_photonics2d.blanker",
]


@pytest.fixture(params=_BLANKER_MODULES, ids=["beams2d", "photonics2d"])
def blanker(request: pytest.FixtureRequest):
    """The blanker module under test, once per problem that ships a copy."""
    return importlib.import_module(request.param)


@pytest.mark.unit
def test_blanker_copies_are_identical() -> None:
    """The per-problem blankers are copies of one file, so they must not drift.

    The behavioural tests below already run against both, but they only cover
    the behaviour they assert. This pins the whole file, so a change landing in
    one copy and not the other fails loudly and immediately.

    If the copies ever need to differ for real, delete this test and hoist the
    shared part into ``benchmarks/shared/`` instead of letting them diverge
    silently.
    """
    sources = []
    for name in _BLANKER_MODULES:
        path = importlib.import_module(name).__file__
        assert path is not None, f"{name} has no __file__"
        sources.append(pathlib.Path(path).read_bytes())
    beams, photonics = sources
    assert beams == photonics, (
        "the two blanker.py copies have diverged; see the docstring above"
    )


# A tiny but representative tagged source: top-level region (B3-like class
# body) + two regions inside `if __name__ == "__main__":` (B2/B6/B7-like).
_TAGGED = textwrap.dedent(
    '''\
    """Module docstring."""

    import torch


    class NetG:
        def __init__(self):
            # REGION B3
            self.layer = torch.nn.Linear(2, 2)
            self.depth = 3
            # END B3
            self.tag = "kept"


    if __name__ == "__main__":
        seed = 1

        # REGION B2
        loader = make_loader(seed)
        n_batches = len(loader)
        # END B2

        run(loader)

        # REGION B7
        for step in range(n_batches):
            log(step)
        # END B7
    '''
)


def test_parse_regions_finds_all_spans(blanker) -> None:
    spans = blanker.parse_regions(_TAGGED)
    assert set(spans) == {"B3", "B2", "B7"}
    # B3 sits inside a method body, so its marker lines are 8-space indented.
    assert spans["B3"].indent == " " * 8
    # B2/B7 sit inside the __main__ block: 4-space indent.
    assert spans["B2"].indent == " " * 4
    assert spans["B7"].indent == " " * 4
    assert blanker.available_regions(_TAGGED) == {"B3", "B2", "B7"}


def test_blank_single_region_inserts_marker_and_fill(blanker) -> None:
    out = blanker.blank(_TAGGED, {"B2"}, contracts={"B2": "build the loader"})
    assert "# BLANK B2" in out
    assert "# build the loader" in out
    assert "<fill here>" in out
    # The blanked region's code is gone; other regions' code remains.
    assert "loader = make_loader(seed)" not in out
    assert "self.layer = torch.nn.Linear(2, 2)" in out  # B3 kept
    assert "log(step)" in out  # B7 kept
    # No REGION/END marker comments survive anywhere in the output.
    assert "# REGION" not in out
    assert "# END" not in out


def test_blank_preserves_region_indentation(blanker) -> None:
    out = blanker.blank(_TAGGED, {"B3"}, contracts={"B3": "build layers"})
    # B3 is in a method body -> the BLANK marker is indented 8 spaces.
    assert "        # BLANK B3" in out
    assert "        <fill here>" in out
    # Code after the kept END marker (self.tag) is preserved at its indent.
    assert '        self.tag = "kept"' in out


def test_kept_regions_have_markers_stripped_but_code_intact(blanker) -> None:
    # Blank nothing: every region's code stays, all markers are removed.
    out = blanker.blank(_TAGGED, set())
    assert "# REGION" not in out
    assert "# END" not in out
    assert "loader = make_loader(seed)" in out
    assert "self.layer = torch.nn.Linear(2, 2)" in out
    assert "log(step)" in out
    assert "<fill here>" not in out


def test_blank_multiple_regions(blanker) -> None:
    out = blanker.blank(
        _TAGGED,
        {"B2", "B7"},
        contracts={"B2": "loader", "B7": "logging"},
    )
    assert out.count("<fill here>") == 2
    assert "# BLANK B2" in out
    assert "# BLANK B7" in out
    # B3 (not in the set) keeps its code.
    assert "self.depth = 3" in out


def test_blank_without_contract_still_emits_marker(blanker) -> None:
    out = blanker.blank(_TAGGED, {"B2"})  # no contracts dict
    assert "# BLANK B2" in out
    assert "<fill here>" in out


def test_custom_fill_marker(blanker) -> None:
    out = blanker.blank(_TAGGED, {"B2"}, fill_marker="# TODO(agent): fill")
    assert "# TODO(agent): fill" in out
    assert "<fill here>" not in out


def test_non_blanked_output_is_valid_python(blanker) -> None:
    """Blanking nothing yields a runnable file (markers stripped, code kept)."""
    out = blanker.blank(_TAGGED, set())
    ast.parse(out)  # must not raise


def test_unknown_region_raises(blanker) -> None:
    with pytest.raises(blanker.BlankerError, match="unknown region"):
        blanker.blank(_TAGGED, {"B99"})


def test_unclosed_region_raises(blanker) -> None:
    bad = "# REGION B1\nx = 1\n"
    with pytest.raises(blanker.BlankerError, match="unclosed REGION 'B1'"):
        blanker.parse_regions(bad)


def test_end_without_region_raises(blanker) -> None:
    bad = "x = 1\n# END B1\n"
    with pytest.raises(blanker.BlankerError, match="no open REGION"):
        blanker.parse_regions(bad)


def test_mismatched_end_raises(blanker) -> None:
    bad = "# REGION B1\nx = 1\n# END B2\n"
    with pytest.raises(blanker.BlankerError, match="does not match open REGION"):
        blanker.parse_regions(bad)


def test_nested_regions_raise(blanker) -> None:
    bad = "# REGION B1\n# REGION B2\nx = 1\n# END B2\n# END B1\n"
    with pytest.raises(blanker.BlankerError, match="nested REGION"):
        blanker.parse_regions(bad)


def test_duplicate_region_id_raises(blanker) -> None:
    bad = "# REGION B1\nx = 1\n# END B1\n# REGION B1\ny = 2\n# END B1\n"
    with pytest.raises(blanker.BlankerError, match="duplicate REGION id 'B1'"):
        blanker.parse_regions(bad)


def test_invalid_python_source_raises(blanker) -> None:
    bad = "def broken(:\n    # REGION B1\n    x = 1\n    # END B1\n"
    with pytest.raises(blanker.BlankerError, match="not valid Python"):
        blanker.blank(bad, {"B1"})


def test_region_splitting_a_statement_raises(blanker) -> None:
    """A marker landing mid-statement is rejected by the AST alignment check.

    The region content here (`1 +`) is a dangling binary operator that cannot
    parse on its own, so the dedented-content AST check fires. (The check is
    best-effort: fragments that happen to parse standalone -- e.g. trailing-
    comma tuples -- can slip through, which is why region authoring is also
    guarded by the contract_validator on the filled result.)
    """
    bad = textwrap.dedent(
        """\
        x = (
            # REGION B1
            1 +
            # END B1
            2
        )
        """
    )
    with pytest.raises(blanker.BlankerError, match="complete statement sequence"):
        blanker.blank(bad, set())


def test_region_with_return_statement_validates(blanker) -> None:
    """A method-body region containing `return` is valid (not a split).

    `return` is illegal at module scope, so the AST alignment check parses
    region content inside a dummy function scope. A forward-pass body -- the
    common B3 case -- must validate.
    """
    src = textwrap.dedent(
        """\
        class NetG:
            def forward(self, z):
                # REGION B3.G.forward
                h = self.layers(z)
                return h
                # END B3.G.forward
        """
    )
    out = blanker.blank(
        src, {"B3.G.forward"}, contracts={"B3.G.forward": "compose layers"}
    )
    assert "# BLANK B3.G.forward" in out
    assert "return h" not in out
    # Blanking nothing keeps the return and stays valid Python.
    kept = blanker.blank(src, set())
    ast.parse(kept)
    assert "return h" in kept


def test_contract_multiline_is_commented(blanker) -> None:
    out = blanker.blank(
        _TAGGED,
        {"B2"},
        contracts={"B2": "line one\n\nline three"},
    )
    assert "# line one" in out
    assert "# line three" in out
    # Blank line in the contract becomes a bare `#` comment, not stray text.
    lines = out.splitlines()
    blank_idx = next(i for i, ln in enumerate(lines) if ln.strip() == "# line one")
    assert lines[blank_idx + 1].strip() == "#"


# --- strip_regions: remove a region entirely (functional B9.sample) ----------


def test_strip_region_removes_content_and_markers(blanker) -> None:
    """A stripped region leaves nothing -- not its code, not its markers."""
    out = blanker.blank(_TAGGED, set(), strip_regions={"B2"})
    assert "# REGION B2" not in out
    assert "# END B2" not in out
    assert "# BLANK B2" not in out
    assert "loader = make_loader(seed)" not in out
    # Other regions are untouched (kept, markers stripped).
    assert "self.layer = torch.nn.Linear(2, 2)" in out


def test_strip_region_is_byte_identical_to_source_without_it(blanker) -> None:
    """Stripping a region yields the same blanked output as a source that never
    had the region -- the property the canonical tiers rely on for B9.sample."""
    without_extra = textwrap.dedent(
        '''\
        """M."""

        x = 1
        # REGION KEEP
        y = 2
        # END KEEP
        z = 3
        '''
    )
    with_extra = textwrap.dedent(
        '''\
        """M."""

        x = 1
        # REGION KEEP
        y = 2
        # END KEEP
        z = 3
        # REGION EXTRA
        extra = 99
        # END EXTRA
        '''
    )
    stripped = blanker.blank(with_extra, {"KEEP"}, strip_regions={"EXTRA"})
    baseline = blanker.blank(without_extra, {"KEEP"})
    assert stripped == baseline


def test_strip_and_blank_overlap_raises(blanker) -> None:
    with pytest.raises(
        blanker.BlankerError, match="both regions_to_blank and strip_regions"
    ):
        blanker.blank(_TAGGED, {"B2"}, strip_regions={"B2"})


def test_strip_unknown_region_raises(blanker) -> None:
    with pytest.raises(blanker.BlankerError, match="unknown region"):
        blanker.blank(_TAGGED, set(), strip_regions={"B99"})
