# Reproducibility data

Per-trial results behind the tables in *EngiAI: Capability-Based Evaluation of
Tool-Connected LLM Agents for Engineering Design*.

Generated from commit `ce4633e4449c`, with `engibench@dbd753b4ddf1` and
`engiopt@7a98ba52107c`.

Included: per-seed metric CSVs, the aggregate `global_metrics.json` /
`hpc_global_metrics.json`, the `run_manifest.jsonl` provenance records, the
per-trial `design_data.json` score records, and under `agent_scripts/` the
training programs the agents wrote. Excluded: the raw design arrays and the
rendered PNGs; see *What is not here* below.

**The paper was revised after review, and the revision's data is in `revision/`.**
Everything outside that directory is the data as submitted. Two scorer errors were
corrected in the revision, so for the workflow benchmark (Tables 6 and 7) the
submitted scores under `workflow_and_hpc/` are superseded by
`revision/workflow_rescored/`. See *The revision* below. Table numbers in this file
are the revised manuscript's.

## Which directory produces which table

| Paper artifact | Directory |
|---|---|
| Table 6 — workflow, Beams2D | `revision/workflow_rescored/<model>/beams2d/<style>/` (as submitted: `workflow_and_hpc/<model>/beams2d/<style>/`) |
| Table 6, Deterministic columns | `revision/baseline_deterministic/beams2d/<style>/` |
| Table 7 — workflow, Photonics2D | `revision/workflow_rescored/<model>/photonics2d/<style>/` (as submitted: `workflow_and_hpc/<model>/photonics2d/<style>/`) |
| Table 12 — supervisor versus single agent | `revision/baseline_single_agent/` |
| Supp. Table 1 — runtime and cost | `revision/time_cost_by_benchmark_model.csv` |
| Supp. Table 2 — workflow statistics | `revision/workflow_rescored/stats_workflow_<problem>/` |
| Table 9 + Supp. Table 3 — HPC orchestration | `workflow_and_hpc/<model>/hpc_train_beams2d/<style>/` |
| Table 10 — training code, Beams2D | `training_code_grid_100ep/<model>/training_code_beams2d/cgan_cnn_2d/<tier>/` |
| Table 11 — training code, Photonics2D | `training_code_grid_100ep/<model>/training_code_photonics2d/cgan_cnn_2d/<tier>/` |
| The program behind any training-code trial | `agent_scripts/` (see below) |

`<style>` for Table 6 is one of `full`, `natural`, `workflow-random`,
`workflow-derived-params`, `workflow-distractor`, `workflow-conditional`,
`workflow-multi-export`. `<tier>` is one of `t2-terse`, `t3-terse`, `t4-terse`,
`t4-func-terse`, `t5-terse`, `t5-func-terse`, `t6v2-terse`.

`generate_latex_table.py` defaults to reading `benchmarks/evaluations/results/models/`,
which is **not** where this data lives. Point it at the directory above, or set
`EVAL_RESULTS_BASE_DIR`.

## The revision — `revision/`

Added for the revised manuscript. Nothing here re-ran a published trial: the
workflow trials were rescored offline from their stored records, and the two
baselines are new runs.

```
revision/
├── workflow_rescored/            the 596 published workflow trials, corrected scorer
│   ├── <model>/<problem>/<style>/no_rag/design_data.json
│   ├── rescore_summary.csv       submitted and corrected means, per model and style
│   └── stats_workflow_<problem>/ bootstrap CIs and pairwise tests on the corrected scores
├── baseline_deterministic/       the workflow prompts executed without an LLM
│   ├── beams2d/<style>/no_rag/design_data.json
│   └── rescore_summary.csv
├── baseline_single_agent/
│   ├── single_agent/<model>/...      one agent with every specialist's tools
│   ├── supervisor_rerun/<model>/...  the supervisor, rerun alongside it
│   ├── single_agent_vs_supervisor_beams2d.csv
│   └── single_agent_vs_supervisor_rag_beams2d.csv
└── time_cost_by_benchmark_model.csv
```

**`workflow_rescored/`** holds the same trials as
`workflow_and_hpc/<model>/{beams2d,photonics2d}/`, scored again by
`benchmarks/evaluations/rescore_workflow.py`, whose docstring describes the two
corrections (the dataset row a design is compared with, and the branch a
`workflow-conditional` trial is judged against). Each record keeps its submitted
value beside the corrected one, as `<metric>_submitted`: `iou`, `pixel_accuracy`,
`mse`, `design_quality_score`, `task_completion_score`, `combined_overall_score`
and `is_watertight`. `dataset_row` is the reference row the corrected scorer used.
Averaging `task_completion_score` and `combined_overall_score` over a cell gives
Tables 6 and 7. The statistics were computed from this directory:

```bash
python -m benchmarks.evaluations.stats.workflow_stats \
  --grid paper_data/revision/workflow_rescored --problem beams2d
```

**`baseline_deterministic/`** is `--agent-config scripted`
(`benchmarks/evaluations/scripted_workflow.py`) on the seven Beams2D styles, 15
trials each, under the corrected scorer. Its `_submitted` columns show what the
submitted scorer gave the same error-free execution, which is how the two errors
were found.

**`baseline_single_agent/`** compares `--agent-config single`
(`benchmarks/evaluations/single_agent.py`) with the supervisor, both run on the same
code with GPT-5-mini (`gpt-5-mini-2025-08-07`) and Gemini-3-Flash. Each has the
seven Beams2D workflow styles (105 trials per model, corrected scorer) and the
retrieval benchmark under `rag_beams2d/rag-eval/{rag,empty_rag,no_rag}/` (12 trials
per model and condition; the retrieval scorer did not change). The two
`single_agent_vs_supervisor_*.csv` files are the per-style and per-condition
summaries behind Table 12; the rows labelled as the paper's repeat the published
supervisor results for comparison.

**`time_cost_by_benchmark_model.csv`** is Supplemental Table 1: per benchmark and
model, the trials, median wall-clock time, tokens, API cost at list prices, GPU
hours and tool-call counts per trial. It was compiled from the per-trial records
and the logged agent traces, which are not in this bundle.

As elsewhere in the bundle, `design_data.json` keeps every scalar and omits the raw
`design` and `optimization_history` arrays. The rescoring itself needs those arrays,
so it cannot be repeated from this bundle alone.

## Read this before recomputing a mean

**`n_seeds` is the number of *scorable* trials, not the number run.** A trial
contributes a `*_seed<N>_metrics.csv` only if its evaluation returned metrics. Where
a checkpoint could not be loaded into the reference class — the T4 interface
incompatibility discussed in the paper — the trial ran but produced no CSV.

`run_manifest.jsonl` records what was *intended*: `intended_trials` and the `seeds`
list, one row per launch. For example, the GPT-5-mini Beams2D `t4-terse` cell has two
manifest rows (seeds 1–5, then 6–10) for ten intended trials, and three metric CSVs.

Cells where scorable trials are fewer than intended:

| Cell | Intended | Scorable |
|---|---|---|
| `not_reported_in_paper/training_code_diffusion_2d_cond/openai_gpt-5-mini/training_code_beams2d/diffusion_2d_cond/t4-terse` | 5 | 2 |
| `superseded_earlier_runs/training_code_5seed/google_genai_gemini-3-flash-preview/training_code_beams2d/cgan_cnn_2d/t4-verbose_pre_rerun_n4` | 5 | 1 |
| `superseded_earlier_runs/training_code_5seed/openai_gpt-5-mini/training_code_beams2d/cgan_cnn_2d/t2-verbose` | 5 | 3 |
| `superseded_earlier_runs/training_code_5seed/openai_gpt-5-mini/training_code_beams2d/cgan_cnn_2d/t4-terse` | 5 | 1 |
| `training_code_grid_100ep/google_genai_gemini-3-flash-preview/training_code_beams2d/cgan_cnn_2d/t5-func-terse` | 10 | 9 |
| `training_code_grid_100ep/openai_gpt-5-mini/training_code_beams2d/cgan_cnn_2d/t4-terse` | 10 | 3 |
| `training_code_grid_100ep/openai_gpt-5-mini/training_code_beams2d/cgan_cnn_2d/t5-terse` | 10 | 7 |
| `training_code_grid_100ep/openai_gpt-5-mini/training_code_photonics2d/cgan_cnn_2d/t4-terse` | 10 | 4 |

Averaging the CSVs in a cell therefore reproduces the published model-quality mean —
which excludes unscorable trials — and **not** a ten-seed mean.

## Directories that are not paper results

- **`superseded_earlier_runs/training_code_5seed/`** — an earlier five-seed
  training-code sweep including `verbose` prompt variants and one directory marked
  `_pre_rerun_n4`. Superseded by `training_code_grid_100ep/`, which is the ten-seed
  `terse` grid the paper reports. Kept for provenance; do not mix the two.
- **`not_reported_in_paper/training_code_diffusion_2d_cond/`** — GPT-5-mini
  training-code authoring with the conditional-diffusion template at T4. The
  training-code benchmark in the paper is cGAN-only, so these numbers appear in no
  table. (Diffusion *does* appear in the paper for HPC orchestration — that data is in
  `workflow_and_hpc/.../hpc-train-natural-diff/`, and is a different experiment.)

## The programs the agents wrote — `agent_scripts/`

In the training-code benchmark the agent *authors* the training program, so the
program is the result. This directory holds those programs and ties each one to the
trial it belongs to.

```
agent_scripts/
├── trial_to_script.csv
├── resolved/<model>/<problem>/<tier>/seed<N>/
│   ├── <script>.py       the program the agent wrote
│   └── <script>.slurm    the exact job that trained it
└── unresolved/<model>__<tier>__<problem>/
```

`trial_to_script.csv` is the index: one row per submission, carrying the trial key
(`problem`, `model_id`, `prompt_style`, `algorithm`, `seed`), that trial's scores
(`training_code_score`, `model_quality_score`, `eval_MMD`, `baseline_mmd`,
`job_completed`), and the paths above. Joining it to a `design_data.json` record on
the trial key gives the program behind any number in Tables 10 and 11.

**Coverage: 194 of the 200 grid trials**, 18 of the 20 cells complete. The
`.slurm` file is what makes the link possible — it is named
`train_<script-stem>_<problem>_seed<N>.slurm` and its body names the W&B project,
which encodes model and tier. Two cells are partial because those `.slurm` files
were not kept: `gpt-5-mini / t3-terse / beams2d` (5 of 10) and
`gemini-3-flash-preview / t5-func-terse / beams2d` (9 of 10). For those, the
programs written during the cell's run window are under `unresolved/` as a
candidate set, with no per-seed assignment claimed. Resolving them needs the
W&B/Weave trace named in that cell's `run_manifest.jsonl`.

**`n_submissions` > 1 means the agent resubmitted** after a failed job;
`submission_index` orders the attempts by write time, so the last one is the
attempt that produced the scored model.

Two environment exports in each `.slurm` held live credentials and now read
`${WANDB_API_KEY:?...}` and `${HF_TOKEN:?...}`; supply your own. Nothing else in
the file was changed.

## What is not here

The raw design arrays (`design` and `optimization_history`, ~82 MB) and the
rendered PNGs (~19 MB) are excluded for size. `design_data.json` keeps every
scalar score, which is what the tables are computed from; the arrays are needed
only to redraw the design figures.
