"""Tests for extract_data.py's training_code_beams2d support.

Regression guard for the S1 finding: the offline data extractor read
output_quality / task_completion / tool_use / rag_evaluation / hpc_workflow
scorer outputs but NOT ``training_code`` — so every training-code trial extracted
with no model_quality/MMD and a meaningless ``combined_overall_score=0.0``. These
tests pin the fix: the training_code metrics are surfaced, the composite maps to
``combined_overall_score``, and the per-trial seed + cell dimensions are read from
``example.conditions`` (not the global ``metadata.seed``).
"""

import pytest

from benchmarks.evaluations import extract_data as ed
from benchmarks.evaluations.extract_data import (
    TRAINING_CODE_OUTPUT_FIELDS,
    _compute_combined_overall_score,
    _process_score_call_for_complete_data,
    _resolve_weave_project,
)


@pytest.mark.unit
def test_resolve_weave_project_prepends_entity_for_bare_name(monkeypatch):
    """A bare project name (the per-cell matrix convention, e.g.
    WEAVE_PROJECT=engiai-t6-gpt) is prefixed with the wandb entity so the
    weave:///{project}/op/... read filters resolve instead of 404-ing."""
    monkeypatch.setattr(ed.config, "wandb_entity", "gioelemo-ethz")
    assert _resolve_weave_project("engiai-t6-gpt") == "gioelemo-ethz/engiai-t6-gpt"
    # Whitespace-padded bare name is stripped, then prefixed.
    assert _resolve_weave_project("  engiai-t6-gpt  ") == "gioelemo-ethz/engiai-t6-gpt"
    # Already a full entity/project -> unchanged.
    assert _resolve_weave_project("someone/engiai-t6-gpt") == "someone/engiai-t6-gpt"
    # Empty / whitespace-only -> nothing to resolve.
    assert _resolve_weave_project("") == ""
    assert _resolve_weave_project("   ") == ""


@pytest.mark.unit
def test_resolve_weave_project_no_entity_returns_bare(monkeypatch):
    """With no configured entity and no wandb default, a bare name is returned
    unchanged (best-effort -- don't crash the extractor)."""
    import wandb

    monkeypatch.setattr(ed.config, "wandb_entity", "")

    class _FakeApi:
        default_entity = None

    monkeypatch.setattr(wandb, "Api", lambda *_a, **_k: _FakeApi())
    assert _resolve_weave_project("engiai-t6-gpt") == "engiai-t6-gpt"


class _FakeScoreCall:
    """Minimal stand-in for a Weave predict_and_score call object."""

    def __init__(self, example: dict, scores: dict, model: str = "openai:gpt-5-mini"):
        self.inputs = {"example": example}
        self.output = {
            "scores": scores,
            "model": model,
            "response_length": 1234,
            "model_latency": 5.6,
        }

    def children(self):
        return []


def _training_code_scores() -> dict:
    """A representative training_code scorer output (mirrors score_training_code)."""
    return {
        "training_code": {
            "training_code_score": 0.85,
            "model_quality_score": 1.0,
            "code_quality_score": 1.0,
            "job_completion_score": 1.0,
            "dryrun_score": 1.0,
            "syntax_score": 1.0,
            "slurm_accepted_score": 1.0,
            "model_quality_passed": True,
            "code_quality_passed": True,
            "job_completed": True,
            "dryrun_passed": True,
            "syntax_valid": True,
            "slurm_accepted": True,
            "eval_metrics": {"MMD": 0.19, "DPP": 0.5},
            "eval_metrics_count": 2,
            "eval_MMD": 0.19,
            "eval_DPP": 0.5,
            "example_id": 2,
        },
        "task_completion": {"success_rate": 1.0},
        "tool_use": {
            "efficiency_ratio": 0.9,
            "actual_call_count": 8,
            "tool_call_breakdown": {},
        },
    }


def _training_code_example(seed: int = 3) -> dict:
    return {
        "conditions": {
            "seed": seed,
            "tier": "t2",
            "verbosity": "terse",
            "algorithm": "cgan_cnn_2d",
            "problem_id": "beams2d",
        },
        "metadata": {
            "example_id": 2,
            "problem_type": "training_code_beams2d",
            "prompt_style": "t2-terse",
            "seed": None,  # global --seed; identical for every sample
            "run_id": None,
            "tier": "t2",
            "verbosity": "terse",
        },
    }


class TestTrainingCodeExtraction:
    def test_training_code_metrics_are_extracted(self):
        call = _FakeScoreCall(_training_code_example(), _training_code_scores())
        result = _process_score_call_for_complete_data(
            call,
            model_filter=None,
            seen_models=set(),
            problem_type_filter="training_code_beams2d",
        )
        assert result is not None
        # Core composite + the headline model-quality dimension.
        assert result["training_code_score"] == pytest.approx(0.85)
        assert result["model_quality_score"] == pytest.approx(1.0)
        assert result["job_completed"] is True
        # Flat eval metrics surfaced; nested dict intentionally NOT a column.
        assert result["eval_MMD"] == pytest.approx(0.19)
        assert result["eval_DPP"] == pytest.approx(0.5)
        assert "eval_metrics" not in result

    def test_combined_overall_score_equals_composite(self):
        """The registry-weighted composite maps to combined_overall_score (not 0.0)."""
        call = _FakeScoreCall(_training_code_example(), _training_code_scores())
        result = _process_score_call_for_complete_data(
            call,
            model_filter=None,
            seen_models=set(),
            problem_type_filter="training_code_beams2d",
        )
        assert result is not None
        assert result["combined_overall_score"] == pytest.approx(0.85)

    def test_per_trial_seed_and_cell_dims_from_conditions(self):
        """Seed + tier/verbosity/algorithm come from conditions, not metadata.seed."""
        call = _FakeScoreCall(_training_code_example(seed=4), _training_code_scores())
        result = _process_score_call_for_complete_data(
            call,
            model_filter=None,
            seen_models=set(),
            problem_type_filter="training_code_beams2d",
        )
        assert result is not None
        assert result["trial_seed"] == 4
        assert result["seed"] == 4  # global metadata.seed was None -> use trial seed
        assert result["tier"] == "t2"
        assert result["verbosity"] == "terse"
        assert result["algorithm"] == "cgan_cnn_2d"

    def test_seeds_distinguish_replicates(self):
        """Two samples differing only by conditions.seed extract distinct seeds."""
        seeds = []
        for s in (1, 2, 3, 4, 5):
            call = _FakeScoreCall(
                _training_code_example(seed=s), _training_code_scores()
            )
            result = _process_score_call_for_complete_data(
                call,
                model_filter=None,
                seen_models=set(),
                problem_type_filter="training_code_beams2d",
            )
            assert result is not None
            seeds.append(result["seed"])
        assert seeds == [1, 2, 3, 4, 5]

    def test_field_list_excludes_nested_eval_metrics(self):
        assert "eval_metrics" not in TRAINING_CODE_OUTPUT_FIELDS
        assert "training_code_score" in TRAINING_CODE_OUTPUT_FIELDS


class TestCombinedScoreShortCircuit:
    def test_returns_training_code_score_when_present(self):
        out = _compute_combined_overall_score(
            {"training_code_score": 0.72}, {}, {}, problem_type="training_code_beams2d"
        )
        assert out == pytest.approx(0.72)

    def test_non_training_code_unaffected(self):
        """A normal output_quality record still uses the category-weighted path."""
        out = _compute_combined_overall_score(
            {"design_quality_score": 0.6},
            {"success_rate": 1.0},
            {"efficiency_ratio": 1.0},
            problem_type="beams2d",
        )
        # No training_code_score -> not short-circuited; a real number is computed.
        assert out is not None
        assert out != pytest.approx(0.72)


class TestSelfCorrectionBudgetBackfill:
    """extract_data self-heals the PR#277 budget columns for cells scored before
    they existed: submit_count is derived from tool_submit_slurm_job (~= the
    scorer's full-run submit count -- equal except a rare full-run submit that
    errored with no job_id) and resolved@k from model_quality_passed. Only fills
    when absent."""

    @staticmethod
    def _old_scores(*, submit_calls: int, mq: bool) -> dict:
        """A pre-#277 training_code scorer output: NO budget columns."""
        return {
            "training_code": {
                "training_code_score": 0.85 if mq else 0.30,
                "model_quality_passed": mq,
                "model_quality_score": 1.0 if mq else 0.0,
                "job_completed": True,
                "example_id": 2,
                # predates the budget feature: no submit_count / resolved_at_*
            },
            "task_completion": {"success_rate": 1.0},
            "tool_use": {
                "efficiency_ratio": 0.9,
                "actual_call_count": 8,
                "tool_call_breakdown": {"submit_slurm_job": submit_calls},
            },
        }

    def _extract(self, scores: dict) -> dict:
        call = _FakeScoreCall(_training_code_example(), scores)
        result = _process_score_call_for_complete_data(
            call,
            model_filter=None,
            seen_models=set(),
            problem_type_filter="training_code_beams2d",
        )
        assert result is not None
        return result

    def test_backfills_resolved_curve_for_two_submits(self):
        r = self._extract(self._old_scores(submit_calls=2, mq=True))
        assert r["submit_count"] == 2
        assert r["self_correction_rounds"] == 1
        assert r["resolved_at_1"] == 0.0  # took >1 submit to reach a scorable model
        assert r["resolved_at_2"] == 1.0
        assert r["resolved_at_3"] == 1.0
        assert r["resolved_at_k"] == 1.0  # default k=3
        assert r["submitted_within_budget"] is True

    def test_over_default_budget_is_unresolved_and_over_budget(self):
        r = self._extract(self._old_scores(submit_calls=5, mq=True))
        assert r["submit_count"] == 5
        assert r["self_correction_rounds"] == 4
        assert r["resolved_at_3"] == 0.0  # 5 > 3
        assert r["resolved_at_k"] == 0.0
        assert r["submitted_within_budget"] is False

    def test_unresolved_when_model_quality_failed(self):
        r = self._extract(self._old_scores(submit_calls=1, mq=False))
        assert r["submit_count"] == 1
        assert r["resolved_at_1"] == 0.0  # model_quality failed -> never resolved
        assert r["resolved_at_k"] == 0.0
        assert r["submitted_within_budget"] is True  # within budget, just unresolved

    def test_does_not_overwrite_native_scorer_values(self):
        """A freshly-scored cell already carries submit_count -> backfill skips it."""
        scores = self._old_scores(submit_calls=9, mq=True)  # breakdown says 9
        scores["training_code"].update(
            {
                "submit_count": 1,  # native scorer value (differs from breakdown)
                "self_correction_rounds": 0,
                "submitted_within_budget": True,
                "max_submit_jobs": 3,
                "resolved_at_k": 1.0,
                "resolved_at_1": 1.0,
                "resolved_at_2": 1.0,
                "resolved_at_3": 1.0,
            }
        )
        r = self._extract(scores)
        assert r["submit_count"] == 1  # native kept, NOT 9 from the breakdown
        assert r["resolved_at_1"] == 1.0

    def test_zero_submissions(self):
        """No full-run submit. The realistic case (mq=False, never submitted) is
        unresolved. The degenerate (mq=True, 0 submits) cannot occur in a real
        trace -- model_quality implies a completed job implies >=1 submit -- but the
        formula yields resolved@1=1.0, matching the native _resolved_within rather
        than special-casing zero; pinned here so the behavior is intentional."""
        r = self._extract(self._old_scores(submit_calls=0, mq=False))
        assert r["submit_count"] == 0
        assert r["self_correction_rounds"] == 0  # max(0, 0 - 1)
        assert r["resolved_at_1"] == 0.0
        assert r["resolved_at_k"] == 0.0
        assert r["submitted_within_budget"] is True  # 0 <= 3

        r2 = self._extract(self._old_scores(submit_calls=0, mq=True))
        assert r2["submit_count"] == 0
        assert r2["resolved_at_1"] == 1.0  # degenerate; == native formula output
