"""Every runnable tier and prompt style must have a stats-table display label.

``gen_stats_tables.py`` maps the tier / prompt-style found in the DATA to a
LaTeX label. Nothing upstream constrains that value to the label maps:
``stats_core.load_grid`` filters by problem and algorithm only, so any cell that
was actually run reaches ``_rows``. A style that exists but was never labelled
therefore surfaces only when someone runs it -- which, for a paper table, is the
worst possible moment.

That is not hypothetical. ``hpc-train-diff`` was missing from ``HPC_PROMPT``
(and from ``gen_tool_table.STYLE_LABELS``), and ``t6`` from ``TC_TIER``: three
of four HPC styles and seven of eight tiers, in each case the asymmetry of a
copy-paste omission rather than a decision.

``_rows`` now degrades to the raw value instead of raising, so a gap is cosmetic
rather than fatal. This test is what keeps it from being cosmetic-and-permanent.

Deliberate omissions are asserted explicitly below rather than skipped, so
removing one is a visible edit. ``hpc_stats._LADDER`` is NOT checked here: it is
an ordered ladder for a monotonic trend test, not a label map, and its omission
of explicit-diffusion is argued in place.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from benchmarks.evaluations.plots import utils as plot_utils  # noqa: E402
from benchmarks.evaluations.plots.gen_tool_table import STYLE_LABELS  # noqa: E402
from benchmarks.evaluations.stats.gen_stats_tables import (  # noqa: E402
    HPC_PROMPT,
    TC_TIER,
    WF_STYLE,
    _rows,
)
from benchmarks.problems.training_code_beams2d import (  # noqa: E402
    generate_prompts as tc,
)


def _styles(prefix: str) -> set[str]:
    """Runnable prompt styles with ``prefix``, from the canonical list."""
    return {s for s in plot_utils.KNOWN_PROMPT_STYLES if s.startswith(prefix)}


@pytest.mark.unit
def test_every_hpc_style_has_a_stats_label() -> None:
    assert _styles("hpc-train-") == set(HPC_PROMPT)


@pytest.mark.unit
def test_every_workflow_style_has_a_stats_label() -> None:
    assert _styles("workflow-") == set(WF_STYLE)


@pytest.mark.unit
def test_every_registered_tier_has_a_stats_label() -> None:
    """Both algorithms' tiers, since either can be the grid's `--algorithm`."""
    registered: set[str] = set()
    for algo in tc.ALGORITHMS.values():
        registered |= set(algo["tiers"])
    assert registered <= set(TC_TIER), (
        f"tiers with no TC_TIER label: {sorted(registered - set(TC_TIER))}"
    )


@pytest.mark.unit
def test_every_hpc_style_has_a_tool_table_label() -> None:
    """The other consumer of the same styles, which degraded quietly instead."""
    assert _styles("hpc-train-") <= set(STYLE_LABELS)


@pytest.mark.unit
def test_rows_degrades_on_an_unlabelled_value() -> None:
    """An unlabelled value must cost one ugly cell, not the whole table.

    The regression this guards is specifically that `_rows` used to index
    `axis_labels[...]`, so ONE missing label discarded every correctly-labelled
    row with it.
    """
    pd = pytest.importorskip("pandas")
    tbl = pd.DataFrame(
        [
            {
                "disp": "GPT-5-mini",
                "mrank": 0,
                "tier": "t-unlabelled",
                "n": 5,
                "s_tc_median": 0.8,
                "s_tc_median_ci_lo": 0.7,
                "s_tc_median_ci_hi": 0.9,
            },
            {
                "disp": "GPT-5-mini",
                "mrank": 0,
                "tier": "t2",
                "n": 5,
                "s_tc_median": 0.9,
                "s_tc_median_ci_lo": 0.8,
                "s_tc_median_ci_hi": 1.0,
            },
        ]
    )
    rows = _rows(tbl, "tier", TC_TIER, list(TC_TIER))
    assert len(rows) == 2, "the labelled row must survive an unlabelled sibling"
    assert any("T2" in r for r in rows)
    assert any("t-unlabelled" in r for r in rows), "unknown value renders raw"
