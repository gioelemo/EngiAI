# Photonics 2D Problem

This folder contains files for the **photonics2d** topology optimization problem.

## Problem Description

Photonics 2D is a topology optimization problem focused on designing optical structures that maximize the overlap between a target field distribution and the simulated field. The optimization balances:

- **Objective**: Maximize `total_overlap` (overlap integral between target and simulated fields)
- **Design variables**: Binary material distribution (0 = air, 1 = material)
- **Conditions** (parameters, not constraints):
  - `lambda1`: First eigenvalue/wavelength parameter
  - `lambda2`: Second eigenvalue/wavelength parameter
  - `blur_radius`: Gaussian blur radius for smoothing

  On `photonics2d.v1` the problem's `conditions` dataclass reports **six** fields:
  the three above plus `num_elems_x`, `num_elems_y` and `num_optimization_steps`.
  Those three are solver settings that are constant across the dataset, so this
  benchmark still varies only the three physical parameters. They matter anyway
  wherever the width is read off the problem rather than off this list — most
  visibly `n_conds` for a conditional generative model, which is 6 on v1.

## Dataset

- **HuggingFace**: `IDEALLab/photonics_2d_120_120_v1`
- **Splits**: train, val, test
- **Fields**:
  - `design`: 2D binary array (material distribution)
  - `total_overlap`: Target overlap value
  - `conditions`: Dict with `lambda1`, `lambda2`, `blur_radius`

## Files

- `generate_prompts.py`: Script to generate problem prompts for all dataset splits
- `README.md`: This file

## Usage

### Generate Prompts

```bash
python benchmarks/problems/photonics2d/generate_prompts.py --split test --samples 5
```

This will create prompt files in `data/generated/`:
- `photonics2d_prompts_5_samples_test_full_seed0.json`
- Or similar files for other splits, `--style` values and `--seed`s
  (pattern: `photonics2d_prompts_{samples}_samples_{split}_{style}_seed{seed}.json`;
  an omitted `--seed` becomes `seed0`)

### Evaluate with Generic Scorer

```bash
python benchmarks/evaluations/evaluate_agent.py \
    --problem photonics2d \
    --scorers output_quality \
    --samples 5
```

The `--samples` and `--seed` here must match the ones the prompts were
generated with: `evaluate_agent.py` builds the prompt file name from them.

## Differences from Beams2D

1. **Objective**: `total_overlap` (maximize) instead of `compliance` (minimize)
2. **No constraints**: All fields (`lambda1`, `lambda2`, `blur_radius`) are parameters, not constraints
3. **Domain**: Optical field optimization instead of structural mechanics
4. **Evaluation**: Focuses on field overlap rather than structural performance

## Generic Scorer Support

Photonics2D is fully supported by the generic scorer (`score_output_quality`) via the problem registry in `benchmarks/shared/problem_registry.py`:

```python
"photonics2d": ProblemConfig(
    name="photonics2d",
    dataset_name="IDEALLab/photonics_2d_120_120_v1",
    design_field="optimal_design",
    tool_name="simulate_design",
    objectives=[
        ObjectiveConfig(
            name="total_overlap",
            field_name="total_overlap",
            target_field="total_overlap",
            direction="maximize",
            relative_error_threshold=0.2,
            aliases=["overlap"],
        )
    ],
    conditions=[
        ConditionConfig(name="lambda1", field_name="lambda1", constraint_type="none"),
        ConditionConfig(name="lambda2", field_name="lambda2", constraint_type="none"),
        ConditionConfig(name="blur_radius", field_name="blur_radius", constraint_type="none"),
    ],
    # score_categories=... (design_quality 0.65 / tool_efficiency 0.20 / task_completion 0.15)
)
```

No custom scorer code needed!
