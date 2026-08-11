"""Tests for problem configuration and registry."""

import pytest

from benchmarks.shared.problem_config import (
    ConditionConfig,
    ObjectiveConfig,
    ProblemConfig,
)
from benchmarks.shared.problem_registry import (
    get_problem_config,
    list_problems,
    register_problem,
)


class TestObjectiveConfig:
    """Tests for ObjectiveConfig dataclass."""

    def test_valid_config(self):
        """Test creating a valid objective config."""
        obj = ObjectiveConfig(
            name="compliance",
            field_name="final_compliance",
            target_field="c",
            direction="minimize",
        )
        assert obj.name == "compliance"
        assert obj.direction == "minimize"
        assert obj.weight == 1.0

    def test_invalid_direction(self):
        """Test that invalid direction raises error."""
        with pytest.raises(ValueError, match="direction must be"):
            ObjectiveConfig(
                name="test",
                field_name="test",
                target_field="test",
                direction="invalid",
            )

    def test_negative_threshold(self):
        """Test that negative threshold raises error."""
        with pytest.raises(
            ValueError, match="relative_error_threshold must be positive"
        ):
            ObjectiveConfig(
                name="test",
                field_name="test",
                target_field="test",
                relative_error_threshold=-0.1,
            )


class TestConditionConfig:
    """Tests for ConditionConfig dataclass."""

    def test_valid_config(self):
        """Test creating a valid condition config."""
        cond = ConditionConfig(
            name="volume_fraction",
            field_name="volfrac",
            constraint_type="equality",
            tolerance=0.01,
        )
        assert cond.name == "volume_fraction"
        assert cond.constraint_type == "equality"

    def test_invalid_constraint_type(self):
        """Test that invalid constraint type raises error."""
        with pytest.raises(ValueError, match="constraint_type must be"):
            ConditionConfig(
                name="test",
                field_name="test",
                constraint_type="invalid",
            )


class TestProblemConfig:
    """Tests for ProblemConfig dataclass."""

    def test_beams2d_config(self):
        """Test that beams2d config is valid."""
        config = get_problem_config("beams2d")
        assert config.name == "beams2d"
        assert len(config.objectives) == 1
        assert config.objectives[0].name == "compliance"
        assert len(config.conditions) == 1
        assert config.conditions[0].name == "volume_fraction"

    def test_photonics2d_config(self):
        """Test that photonics2d config is valid."""
        config = get_problem_config("photonics2d")
        assert config.name == "photonics2d"
        assert len(config.objectives) == 1
        assert config.objectives[0].name == "total_overlap"
        assert len(config.conditions) == 3

    def test_thermoelastic2d_config(self):
        """Test that thermoelastic2d config is valid."""
        config = get_problem_config("thermoelastic2d")
        assert config.name == "thermoelastic2d"
        assert len(config.objectives) == 3  # Multi-objective problem
        assert config.objectives[0].name == "structural_compliance"
        assert config.objectives[1].name == "thermal_compliance"
        assert config.objectives[2].name == "volume_fraction"
        assert len(config.conditions) == 7  # volfrac, rmin, weight, + 4 element arrays

        # Verify multi-objective weights sum to 1.0
        objective_weights = sum(obj.weight for obj in config.objectives)
        assert 0.99 <= objective_weights <= 1.01

    def test_training_code_beams2d_config(self):
        """Test that the training_code_beams2d config is valid.

        Handcrafted-prompt archetype (like hpc_train_beams2d): no HuggingFace
        dataset, no objectives. The `training_code` primary scorer and the
        section-9-mirroring score categories are forward-looking (Week-4).
        """
        config = get_problem_config("training_code_beams2d")
        assert config.name == "training_code_beams2d"
        assert config.dataset_name == ""
        assert config.objectives == []
        assert config.primary_scorer == "training_code"
        # Conditions: seed / tier / verbosity (all informational, not constraints).
        cond_names = [c.name for c in config.conditions]
        assert cond_names == ["seed", "tier", "verbosity"]
        assert config.get_constraint_conditions() == []
        # Category weights mirror section 9 and sum to 1.0 (model_quality
        # absorbs the dropped self_correction_used bonus: 0.50 -> 0.55).
        category_total = sum(c["weight"] for c in config.score_categories.values())
        assert 0.99 <= category_total <= 1.01
        assert config.score_categories["model_quality"]["weight"] == 0.55
        # Prompt-file template matches generate_prompts.py's output naming
        # (5 seeds -> "..._5_samples_{split}_{style}.json").
        assert config.prompt_file_template == (
            "training_code_beams2d_prompts_5_samples_{split}_{style}.json"
        )

    @pytest.mark.unit
    def test_default_prompt_file_template_formats_with_the_real_keys(self):
        """The ProblemConfig default must format with the keys evaluate_agent passes.

        Every registered problem overrides ``prompt_file_template``, so nothing
        else exercises the default -- which is how it sat broken. It used
        ``{samples}`` while ``evaluate_agent.py`` formats with ``n_samples``,
        raising ``KeyError('samples')`` for any problem added via the
        "Adding New Problem Types" recipe without setting the field.

        Keep this in sync with the ``.format(...)`` call in ``evaluate_agent``.
        """
        default = ProblemConfig.__dataclass_fields__["prompt_file_template"].default
        formatted = default.format(
            problem="your_problem",
            split="test",
            style="full",
            n_samples=5,
            seed=0,
        )
        assert formatted == "your_problem_prompts_5_samples_test_full_seed0.json"

    def test_weights_sum_to_one(self):
        """Test that category weights and metric weights sum to approximately 1.0."""
        config = get_problem_config("beams2d")

        # Test category weights sum to 1.0
        category_total = sum(
            cat_config["weight"] for cat_config in config.score_categories.values()
        )
        assert 0.99 <= category_total <= 1.01

        # Test metric weights within each category sum to 1.0
        for category_name, category_config in config.score_categories.items():
            metric_weights = {k: v for k, v in category_config.items() if k != "weight"}
            if metric_weights:  # Only check if there are metrics
                metric_total = sum(metric_weights.values())
                assert 0.99 <= metric_total <= 1.01, (
                    f"Category '{category_name}' metrics don't sum to 1.0: {metric_total}"
                )

    def test_get_objective_by_name(self):
        """Test retrieving objective by name."""
        config = get_problem_config("beams2d")
        obj = config.get_objective_by_name("compliance")
        assert obj is not None
        assert obj.name == "compliance"

        # Non-existent objective
        assert config.get_objective_by_name("nonexistent") is None

    def test_get_condition_by_name(self):
        """Test retrieving condition by name."""
        config = get_problem_config("beams2d")
        cond = config.get_condition_by_name("volume_fraction")
        assert cond is not None
        assert cond.name == "volume_fraction"

    def test_get_constraint_conditions(self):
        """Test filtering constraint conditions."""
        beams_config = get_problem_config("beams2d")
        constraints = beams_config.get_constraint_conditions()
        assert len(constraints) == 1
        assert constraints[0].constraint_type == "equality"

        photonics_config = get_problem_config("photonics2d")
        constraints = photonics_config.get_constraint_conditions()
        assert len(constraints) == 0  # No actual constraints


class TestProblemRegistry:
    """Tests for problem registry functions."""

    def test_list_problems(self):
        """Test listing all problems."""
        problems = list_problems()
        assert "beams2d" in problems
        assert "photonics2d" in problems
        assert len(problems) >= 2

    def test_get_unknown_problem(self):
        """Test that getting unknown problem raises error."""
        with pytest.raises(ValueError, match="Unknown problem"):
            get_problem_config("nonexistent_problem")

    def test_register_new_problem(self):
        """Test registering a new problem."""
        new_config = ProblemConfig(
            name="test_problem",
            dataset_name="test/dataset",
            objectives=[
                ObjectiveConfig(
                    name="test_obj",
                    field_name="test",
                    target_field="test",
                )
            ],
        )

        register_problem(new_config)
        assert "test_problem" in list_problems()

        retrieved = get_problem_config("test_problem")
        assert retrieved.name == "test_problem"

    def test_duplicate_registration_fails(self):
        """Test that registering duplicate problem raises error."""
        config = get_problem_config("beams2d")
        with pytest.raises(ValueError, match="already registered"):
            register_problem(config)
