"""An UNSCORABLE trial must stay null at every sink, never become a number.

The scorer nulls ``model_quality_score`` and ``training_code_score`` when a trial
cannot be graded. That is only worth anything if nothing downstream converts the
null back into a value -- which is precisely how the previous design failed:
``model_quality_graded=False`` was recorded faithfully and no sink ever read it,
so the flag protected nothing.

Two conversions are guarded here:

  * the aggregation sinks (plot/table scripts), which must REFUSE a cell rather
    than drop the trial -- dropping shrinks the cell's N while the output still
    presents it as whole;
  * ``combined_overall_score``, where a null used to fall through to the generic
    registry-weighted path and come out as a meaningless 0.0 for every
    training-code trial.
"""

from __future__ import annotations

import pytest

from benchmarks.evaluations.extract_data import _compute_combined_overall_score
from benchmarks.evaluations.plots.utils import reject_unscorable

_GRADED = {
    "model_quality_score": 1.0,
    "training_code_score": 1.0,
    "model_quality_unscorable_reason": None,
}
_UNSCORABLE = {
    "model_quality_score": None,
    "training_code_score": None,
    "model_quality_unscorable_reason": "no_committed_baseline",
}
# What the ENGIAI_ALLOW_UNGRADED_QUALITY escape hatch emits: a real 1.0 score,
# with the reason still recorded.
_OPTED_IN_UNGRADED = {
    "model_quality_score": 1.0,
    "training_code_score": 1.0,
    "model_quality_unscorable_reason": "no_committed_baseline",
}


@pytest.mark.unit
def test_reject_unscorable_passes_a_fully_graded_cell():
    reject_unscorable([_GRADED, _GRADED], "cell.json")


@pytest.mark.unit
def test_reject_unscorable_raises_on_a_null_trial():
    with pytest.raises(ValueError, match="UNSCORABLE") as err:
        reject_unscorable([_GRADED, _UNSCORABLE], "some/cell.json")
    msg = str(err.value)
    # The message IS the product of the guard: it has to name the file, the
    # count, and the cause, or the reader cannot act on it.
    assert "some/cell.json" in msg
    assert "1/2" in msg
    assert "no_committed_baseline" in msg


@pytest.mark.unit
def test_reject_unscorable_catches_the_escape_hatch_too():
    """Keying on the reason, not the null score, is what makes this work.

    With ENGIAI_ALLOW_UNGRADED_QUALITY=1 an ungradable trial carries a real 1.0.
    A score-based guard would wave it into a figure indistinguishable from a
    calibrated one -- the same shape as the bug being fixed.
    """
    with pytest.raises(ValueError, match="UNSCORABLE"):
        reject_unscorable([_GRADED, _OPTED_IN_UNGRADED], "cell.json")


@pytest.mark.unit
def test_combined_overall_score_propagates_none():
    """A null composite must stay null, not fall through to the generic path.

    The generic path maps design_quality/tool_efficiency/task_completion, none of
    which a training-code trial populates, so falling through yields 0.0 -- the
    outcome the null exists to avoid.
    """
    score = _compute_combined_overall_score(
        output_quality={"training_code_score": None},
        task_completion={},
        tool_use={"efficiency_ratio": 0.9},
        problem_type="training_code_beams2d",
    )
    assert score is None


@pytest.mark.unit
def test_combined_overall_score_still_returns_a_graded_composite():
    score = _compute_combined_overall_score(
        output_quality={"training_code_score": 0.75},
        task_completion={},
        tool_use={"efficiency_ratio": 0.9},
        problem_type="training_code_beams2d",
    )
    assert score == pytest.approx(0.75)
