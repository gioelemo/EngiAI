# EngiAI Benchmarks

This directory contains benchmarking and evaluation infrastructure for the EngiAI multi-agent system.

## Overview

The benchmarks evaluate the agent's performance on engineering design tasks across:
- **Multiple problem types** (beams2d, photonics2d, thermoelastic2d)
- **Multiple LLM models** (GPT-4o, Google Gemini, etc.)
- **Different configurations** (temperature, parameters, etc.)

Results are tracked using [Weave](https://wandb.ai/site/weave) for easy comparison and visualization.

## Directory Structure

```
benchmarks/
├── README.md                    # This file
├── shared/                      # Shared infrastructure
│   ├── problem_registry.py     # Central problem definitions
│   ├── problem_config.py       # ProblemConfig dataclass
│   ├── prompt_generation.py    # Shared generate_prompts.py CLI
│   ├── explore_dataset.py      # Dataset explorer
│   ├── scorers/                # Evaluation scorers
│   │   ├── output_quality_scorer.py    # Design quality scorer
│   │   ├── task_completion_scorer.py   # Task completion checker
│   │   ├── tool_use_scorer.py          # Tool usage efficiency
│   │   ├── rag_scorer.py               # RAG parameter accuracy
│   │   ├── hpc_workflow_scorer.py      # HPC workflow completion
│   │   └── training_code_scorer.py     # Training-code generation
│   ├── metrics.py             # MMD, DPP, RVC, optimality gap computation
│   ├── utils.py               # Shared helper functions
│   └── ...                    # Training-code contract, blanking and adapter helpers
├── problems/                    # Problem-specific prompt generation
│   ├── beams2d/                # 2D beam topology optimization
│   │   ├── README.md
│   │   ├── generate_prompts.py
│   │   ├── validate_prompts.py  # (beams2d only)
│   │   └── data/
│   │       ├── generated/      # Generated prompts
│   │       ├── validated/      # Validation reports
│   │       └── raw/           # Raw data samples (for exploration)
│   ├── photonics2d/            # 2D photonics optimization
│   │   ├── README.md
│   │   ├── generate_prompts.py
│   │   └── data/
│   │       └── generated/      # Generated prompts
│   ├── thermoelastic2d/        # 2D thermoelastic multi-objective
│   │   ├── README.md
│   │   ├── generate_prompts.py
│   │   └── data/
│   │       └── generated/      # Generated prompts
│   ├── rag_beams2d/            # RAG retrieval (handcrafted prompts)
│   ├── hpc_train_beams2d/      # HPC orchestration (data/baseline/ holds baselines)
│   ├── hpc_train_photonics2d/
│   ├── training_code_beams2d/  # Training-code generation (templates/, data/baseline/)
│   └── training_code_photonics2d/
├── spikes/                     # One-off feasibility spikes
└── evaluations/                # Unified evaluation framework
    ├── README.md
    ├── evaluate_agent.py      # Main evaluation script (saves to Weave)
    ├── extract_data.py        # Extract per-design data from Weave to JSON
    ├── compute_global_metrics.py  # Compute global metrics from JSON
    ├── compute_hpc_metrics.py # Metrics for the HPC and training-code problems
    ├── run_full_benchmark.py  # Run complete evaluation pipeline
    ├── plots/                 # Figures and tables (run_all.py)
    ├── stats/                 # Statistical analysis (see stats/README.md)
    └── results/               # Results organized by model and problem
        ├── models/                # LLM agent results (JSON format)
        │   └── {model-name}/
        │       └── {problem-type}/
        │           └── {prompt-style}/
        │               └── {rag-status}/
        │                   ├── design_data.json              # Per-design metrics (all seeds)
        │                   ├── global_metrics.json           # Global metrics (all seeds)
        │                   └── comparisons/          # Design comparison images
        │                       ├── seed_1/
        │                       └── seed_2/
```

## Quick Start

### 1. Generate Prompts for a Problem

First, generate prompts from the dataset for the problem you want to evaluate:

```bash
conda activate engiai
cd benchmarks/problems/beams2d
python generate_prompts.py --samples 5
```

### 2. (Optional) Validate Prompts

Ensure the generated prompts are well-formed (currently only available for beams2d):

```bash
python validate_prompts.py --samples 5   # same --samples/--split/--style/--seed as generate_prompts.py
```

### 3. Evaluate Agent

Run the evaluation on your chosen problem and model:

```bash
cd ../../evaluations
python evaluate_agent.py --problem beams2d --model gpt-4o --samples 5
```

`evaluate_agent.py` loads
`<problem>_prompts_<samples>_samples_<split>_<style>_seed<seed>.json`, so pass
the same `--samples` and `--seed` (and `--prompt-style` for the `--style` you
generated) on both commands; otherwise it stops with "File not found".
`run_full_benchmark.py` generates matching prompts for you.

### 4. View Results

- **Local:** Check `evaluations/results/models/{model}/{problem}/{prompt_style}/{rag_status}/comparisons/seed_N/` for comparison images
- **Weave Dashboard:** View full metrics, traces, and comparisons in the Weave UI

## Seed-Based Evaluation

To collect statistics across multiple optimization runs (matching the EngiOpt paper methodology), run evaluations with different seeds:

### Single Seed Evaluation

```bash
python ../problems/beams2d/generate_prompts.py --samples 50 --seed 1
python evaluate_agent.py \
  --problem beams2d \
  --samples 50 \
  --seed 1
```

This evaluates the agent and saves results to Weave. To extract metrics:

```bash
# Extract per-design data from Weave (seed is auto-detected from evaluation metadata)
python extract_data.py --problem beams2d

# Compute global metrics from extracted data
python compute_global_metrics.py --problem beams2d
```

**Note:** Seeds are automatically detected from the evaluation metadata stored in Weave. The scripts aggregate data from all seeds found in the evaluations into single `design_data.json` and `global_metrics.json` files.

### Multiple Seeds for Statistical Analysis

Run the same evaluation with different seeds to collect statistics:

```bash
# Run 10 seeds matching EngiOpt paper methodology
for seed in {1..10}; do
  python ../problems/beams2d/generate_prompts.py --samples 50 --seed $seed
  python evaluate_agent.py \
    --problem beams2d \
    --samples 50 \
    --seed $seed
done

# After all evaluations complete, extract and compute metrics once
python extract_data.py --problem beams2d
python compute_global_metrics.py --problem beams2d
```

All seeds are aggregated into single files: `design_data.json` and `global_metrics.json`.

### Analyze Results

After running multiple seeds, use the plotting tools:

```bash
cd benchmarks/evaluations/plots
python run_all.py --problem beams2d
```

Plots are generated for all models found in the results directory. You can filter by prompt style or RAG status:

```bash
python run_all.py --problem beams2d --prompt-style full --rag-status no_rag
```

This generates:
- Global metrics visualization (MMD, DPP, RVC, optimality gaps)
- Per-design metrics analysis
- Tool usage statistics

### Metrics Output Format

The global metrics file (`global_metrics.json`) contains per-seed results with:
- `iog` - Initial Optimality Gap
- `cog` - Cumulative Optimality Gap
- `fog` - Final Optimality Gap
- `mmd` - Maximum Mean Discrepancy
- `dpp` - Determinantal Point Process diversity
- `rvc` - Ratio of Violated Constraints
- `seed` - Random seed used
- `problem` - Problem type
- `model` - Model identifier
- `prompt_style` - Prompt style used
- `rag_status` - RAG system status

The per-design metrics file (`design_data.json`) contains an array with individual design metrics from all seeds.

## Available Problems

### Beams 2D

**Dataset:** [IDEALLab/beams_2d_50_100_v0](https://huggingface.co/datasets/IDEALLab/beams_2d_50_100_v0)

**Description:** 2D beam topology optimization with varying volume fractions, minimum feature sizes, and load distributions.

**Documentation:** [problems/beams2d/README.md](problems/beams2d/README.md)

**Evaluation:**
```bash
python evaluations/evaluate_agent.py --problem beams2d --samples 10
```

### Photonics 2D

**Dataset:** [IDEALLab/photonics_2d_120_120_v1](https://huggingface.co/datasets/IDEALLab/photonics_2d_120_120_v1)

**Description:** Optical topology optimization for maximizing field overlap in photonic structures.

**Documentation:** [problems/photonics2d/README.md](problems/photonics2d/README.md)

**Evaluation:**
```bash
python evaluations/evaluate_agent.py --problem photonics2d --samples 10
```

### Thermoelastic 2D

**Dataset:** [IDEALLab/thermoelastic_2d_v0](https://huggingface.co/datasets/IDEALLab/thermoelastic_2d_v0)

**Description:** Multi-objective topology optimization combining structural stiffness, thermal performance, and material efficiency.

**Documentation:** [problems/thermoelastic2d/README.md](problems/thermoelastic2d/README.md)

**Evaluation:**
```bash
python evaluations/evaluate_agent.py --problem thermoelastic2d --samples 10
```

> **Runnable, but not yet a valid benchmark.** Each dataset sample
> has its own supports, loads and heat sinks, and the prompts do not pass them
> on, so the agent optimizes EngiBench's default layout, which no sample in the
> `thermoelastic_2d_v0` test split uses: the design-quality scores compare
> against the optimum of a different problem. Making it valid means moving the
> registry to `thermoelastic_2d_v1`, the dataset EngiBench 0.2.0 loads, and
> naming each sample's layout in its prompt, which the tools take as
> `boundary_conditions="<split>:<index>"`.

## Beyond design optimization

The three problems above compare a produced design against a ground-truth one.
The registry holds five more that evaluate *capabilities* instead, and they are
shaped differently: `dataset_name=""` and `objectives=[]`, which
`ProblemConfig` permits because the objectives requirement is conditional on
having a dataset. Each brings its own scorer and its own `score_categories`
rather than the shared design-quality/tool-efficiency/task-completion split.

All eight are valid `--problem` values.

### RAG retrieval — `rag_beams2d`

Does the agent *look up* engineering parameters in the indexed paper corpus and
apply them, rather than guessing defaults?

Scored by `rag_scorer.py` (`primary_scorer="rag_evaluation"`), which selects one
of four weightings depending on how many parameters the prompt hides. The rule
that makes it a retrieval test: **parameter accuracy only counts when
`search_documents` was actually called** — get the right number without
retrieving and you score zero on it.

Requires a running MMORE service with the papers indexed. `SKIP_ARXIV` is forced
on for these runs so the ArXiv agent cannot be used as a back door.

```bash
python benchmarks/problems/rag_beams2d/generate_prompts.py --style rag-eval
python benchmarks/evaluations/evaluate_agent.py --problem rag_beams2d \
    --prompt-style rag-eval --mmore
```

### HPC orchestration — `hpc_train_beams2d`, `hpc_train_photonics2d`

Can the agent drive a training run end to end on Euler: build the command with
the right seed/epochs/algorithm, submit it, monitor to completion, and evaluate
the result?

Scored by `hpc_workflow_scorer.py` against a fixed four-step sequence —
`generate_training_command` → `submit_slurm_job` → `monitor_job_until_complete`
→ `evaluate_model` — weighted 0.80 workflow completion, 0.20 tool efficiency.
The two problems are the same benchmark on different datasets.

Requires working SSH access to the cluster.

### Training-code generation — `training_code_beams2d`, `training_code_photonics2d`

Can the agent *author* the missing parts of a training script — and at the top
tier, a whole novel algorithm — then validate it, wrap it in SLURM, submit it and
produce a model that samples well?

This is the benchmark behind the journal extension. Scored by
`training_code_scorer.py` across six weighted terms: model_quality 0.55,
code_quality 0.15, job_completion 0.10, dryrun 0.10, syntax 0.05,
slurm_accepted 0.05.

`model_quality` is **graded, not binary**: `clip(baseline_mmd / agent_mmd, 0, 1)`
against the committed per-seed engiopt baseline, so matching or beating the
reference scores 1.0. With no baseline committed for that `(algorithm, seed)` --
or an eval that reported no usable MMD -- the trial is **UNSCORABLE**:
`model_quality_score` and `training_code_score` are both `None`, with the cause in
`model_quality_unscorable_reason`. Not 1.0 (full marks for an uncalibrated model)
and not 0.0 (a missing baseline is a harness gap, not an agent failure) -- `None`
keeps the trial rescorable. `evaluate_agent.py` preflights baseline coverage
before a run, and the plot/table scripts refuse to average such a cell.

Difficulty is a tier ladder (`--style t2-terse` … `t6v2-verbose`), each tier
blanking more of the reference file; the `t6v2` tiers supply no template at all
and let the agent declare its own interface. See
[problems/training_code_beams2d/](problems/training_code_beams2d/) for the tier
definitions and the agent-facing contract.

### Future Problems

- **3D Structures** - Three-dimensional topology optimization
- **Multi-Physics** - Additional combined physics problems

## Comparing Models

Use the full benchmark script to evaluate multiple seeds efficiently:

```bash
# Run complete pipeline for 10 seeds
python benchmarks/evaluations/run_full_benchmark.py \
  --problem beams2d \
  --model gpt-4o \
  --seeds 1 2 3 4 5 6 7 8 9 10 \
  --samples 50
```

Results are automatically organized by model in `results/models/{model}/{problem}/{prompt_style}/{rag_status}/` for easy comparison.

## Evaluation Metrics

The benchmarks use multiple scorer systems:

### Output Quality Scorer

The design-optimization problems use the output quality scorer (`score_output_quality`) which evaluates design quality:

- **Design Quality Metrics**
  - **IoU** (Intersection over Union) - Topology overlap
  - **Pixel Accuracy** - Element-wise accuracy
  - **MSE** (Mean Squared Error) - Density field error
- **Constraint Checking** - Configured per problem (e.g., volume fraction)
- **Objective Evaluation** - Configured per problem (e.g., compliance for beams2d, overlap for photonics2d)

The scorer is configuration-driven via `benchmarks.shared.problem_registry`.

Metric definitions are configured per problem in `shared/problem_registry.py`.

### Task Completion Scorer

Checks if the agent successfully completed required tool calls (e.g., `render_design`).

### Tool Use Scorer

Evaluates tool usage efficiency and sequence correctness.

### Global Metrics

Global metrics computed offline from extracted design data (via `compute_global_metrics.py`):

- **MMD** (Maximum Mean Discrepancy) - Similarity between generated designs and dataset distribution (lower is better)
- **DPP Diversity** - Design variability using Determinantal Point Process (higher is better)
- **RVC** (Ratio of Violated Constraints) - Fraction of designs violating constraints (lower is better)
- **IOG** (Initial Optimality Gap) - Average gap at start of optimization
- **COG** (Cumulative Optimality Gap) - Average gap accumulated during optimization
- **FOG** (Final Optimality Gap) - Average gap at end of optimization

### Per-Design Metrics

Per-design metrics are saved to a single JSON file (`design_data.json`) during the extraction step:

**Automatic metrics tracked:**
- `overall_score` - Weighted overall design score
- `iou` - Intersection over Union (topology similarity)
- `pixel_accuracy` - Element-wise accuracy
- `mse` - Mean squared error (density field)
- `constraint_score` - Constraint satisfaction score
- `objective_score` - Objective value match score
- `design_found` - Whether a design was successfully extracted
- `constraint_violations` - Number of violated constraints
- `total_tokens` - Total tokens used
- `latency_ms` - Response latency
- `tool_usage` - Tool call statistics
- Problem-specific metrics (volume fraction, compliance, etc.)

**Analyze per-design metrics:**
```bash
# Generate comprehensive plots (for all models in results)
python benchmarks/evaluations/plots/run_all.py --problem beams2d

# Or filter by prompt style and RAG status
python benchmarks/evaluations/plots/run_all.py --problem beams2d --prompt-style full --rag-status no_rag
```

**Use cases:**
- Identify which problem instances cause failures
- Measure consistency across seeds for individual examples
- Compare per-design performance between models
- Debug systematic failure modes
- Compute confidence intervals for design-level metrics

See [evaluations/README.md](evaluations/README.md#per-design-metrics-analysis) for detailed documentation.

## Weave Integration

If Weave is enabled (`USE_WEAVE=true` in `.env`):
- Prompts are published to Weave datasets
- Evaluations are tracked with full lineage
- Results viewable in Weave dashboard with interactive charts
- Easy comparison across models and problems

Configure Weave in your `.env`:
```bash
USE_WEAVE=true
WEAVE_PROJECT="your-entity/your-project"
```

## Adding New Problem Types

To add a new problem type:

1. **Create problem directory:**
   ```bash
   mkdir -p benchmarks/problems/your_problem/data/{generated,validated,raw}
   ```

2. **Add to problem registry:**
   Edit `shared/problem_registry.py` and add your problem:
   ```python
   "your_problem": ProblemConfig(
       dataset_name="IDEALLab/your_dataset_name",
       objectives=[...],
       conditions=[...],
       score_categories={...},
   )
   ```

3. **Explore the dataset:**
   ```bash
   python -m benchmarks.shared.explore_dataset --problem your_problem
   ```

4. **Create problem scripts:**
   - `generate_prompts.py` - Generate prompts from dataset
   - `validate_prompts.py` - Validate prompt quality

5. **Document the problem:**
   Create `problems/your_problem/README.md` with dataset info and usage

6. **Test the workflow:**
   ```bash
   cd problems/your_problem
   python generate_prompts.py --samples 5
   python validate_prompts.py --samples 5
   cd ../../evaluations
   python evaluate_agent.py --problem your_problem --samples 5
   ```

## Adding Custom Scorers

To create problem-specific scorers:

1. **Add scorer function to problem directory** (e.g., `problems/your_problem/scorers.py`):
   ```python
   @weave.op()
   def score_your_metric(
       output: dict[str, Any],
       target: dict[str, Any],
       metadata: dict[str, Any],
   ) -> dict[str, Any]:
       # Your scoring logic
       # Extract data from output, compare with target
       return {"score": 0.85, "details": "..."}
   ```

2. **Register it** in `scorer_map` in `evaluations/evaluate_agent.py`, and set
   `primary_scorer=` on the problem's `ProblemConfig` in `shared/problem_registry.py`:
   ```python
   # evaluations/evaluate_agent.py
   from benchmarks.problems.your_problem.scorers import score_your_metric

   scorer_map = {
       ...
       "your_metric": score_your_metric,
   }

   # shared/problem_registry.py
   "your_problem": ProblemConfig(
       ...
       primary_scorer="your_metric",
   )
   ```
   The primary scorer takes the place of `score_output_quality` for that problem;
   the task-completion and tool-use scorers still run.

3. **(Optional) Export from problem's `__init__.py`** for easier imports

## Requirements

All benchmarks use the main project dependencies from `pyproject.toml`:
- `weave` - Evaluation tracking and visualization
- `datasets` - HuggingFace dataset access
- `matplotlib` - Visualizations
- `numpy` - Numerical operations
- `langchain` - Agent framework
- `langgraph` - Agent orchestration

## Environment Variables (run levers)

These are read by the harness and the plotting/table scripts but are **not**
deployment settings, so they live here rather than in `.env.example`. Each is
optional; set it inline for a single run rather than in `.env`.

| Variable | Read by | Effect |
|---|---|---|
| `EVAL_MODE` | `evaluate_agent.py`, `src/utils/prompts.py` | Marks the run as an evaluation so the agent gets the benchmark system prompt instead of the interactive one. |
| `EVAL_RESULTS_DIR` | `evaluate_agent.py`, `src/tools/engiopt.py` | Absolute output directory for a single evaluation run. |
| `EVAL_RESULTS_BASE_DIR` | `evaluate_agent.py`, `compute_hpc_metrics.py` | Parent directory that per-run result folders are created under. Useful to keep a grid off the default tree. |
| `TRAINING_CODE_EPOCHS` | `src/tools/training_code_hpc.py` | Caps epochs in generated training scripts. Lower it for smoke tests. |
| `TC_PROBLEM` | `gen_tc_table.py`, `plot_tc_results.py` | Which problem the training-code figures and tables are built for (`beams2d`, `photonics2d`). |
| `TC_ALGORITHM` | `plot_tc_results.py`, `plot_training_code.py` | Which algorithm subtree to read (`cgan_cnn_2d`, `diffusion_2d_cond`). |
| `TC_RESULTS_MODELS` | `plot_training_code.py` | Overrides the models results directory the dev-grid plots read. |
| `CONDA_PYTHON` | `run_full_benchmark.py` | Python interpreter used for spawned subprocesses when the default is not the conda one. |
| `MMORE_LIVE_TESTS` | `tests/integration/test_mmore_live.py` | Set to `true` to run the live MMORE contract test; it skips otherwise. See `make test-mmore-live`. |

Example:

```bash
TC_PROBLEM=photonics2d TC_ALGORITHM=cgan_cnn_2d \
    python benchmarks/evaluations/plots/plot_tc_results.py
```

## Troubleshooting

### "File not found" errors
- Ensure you've run `generate_prompts.py` for the problem type first
- Check that you're in the correct directory

### Import errors
- Activate the conda environment: `conda activate engiai`
- Ensure project root is in `PYTHONPATH` (scripts handle this automatically)

### Weave errors
- Check that `USE_WEAVE=true` in `.env`
- Verify `WEAVE_PROJECT` is set correctly
- Ensure you have the `weave` package installed

### Design extraction failures
- Check that `optimize_design` returns a `design_path`
- Verify the agent passes the optimization parameters (flat, e.g. `volfrac`, or `problem_config`); a call with none sets `config_warning`
- Review debug output for parsing errors

## Notes

### Design Comparison Methodology

The pixel-wise design comparison (via the output quality scorer) measures how similar the agent's design is to the ground truth. Large differences are expected because:

1. **Multiple Local Optima** - Topology optimization has many valid solutions
2. **Sensitivity to Initialization** - Different random seeds produce different designs
3. **Algorithmic Variations** - Different optimizers may converge to different solutions

**Alternative Evaluation Approaches:**
- Compare objective values (compliance) rather than pixel-wise similarity
- Use same random seeds as ground truth for reproducibility
- Evaluate structural quality metrics (connectivity, symmetry)
- Assess constraint satisfaction rather than design similarity

### Parallel Evaluation

- The evaluation runs examples in parallel for speed
- Each example gets a unique `thread_id` to avoid state sharing
- Design extraction from message history ensures no global cache pollution
- Matplotlib uses Agg backend to prevent threading issues

### Debug Output

The evaluation script provides detailed debug output showing:
- Parameter extraction from prompts
- Design parsing from tool messages
- Scorer computations and intermediate values

This is helpful for diagnosing issues and understanding agent behavior.

## Citation

If you use these benchmarks in your research, please cite the EngiAI paper:
<https://arxiv.org/abs/2605.19743>

The arXiv page carries the canonical BibTeX entry, so it is not duplicated here
where it would drift out of sync with the paper's author list and year.
