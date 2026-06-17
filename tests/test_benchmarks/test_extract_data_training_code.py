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

from benchmarks.evaluations.extract_data import (
    TRAINING_CODE_OUTPUT_FIELDS,
    _compute_combined_overall_score,
    _process_score_call_for_complete_data,
)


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
