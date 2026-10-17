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

## Which directory produces which table

| Paper artifact | Directory |
|---|---|
| Table 6 — workflow, Beams2D | `workflow_and_hpc/<model>/beams2d/<style>/` |
| Table 7 — workflow, Photonics2D | `workflow_and_hpc/<model>/photonics2d/<style>/` |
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
