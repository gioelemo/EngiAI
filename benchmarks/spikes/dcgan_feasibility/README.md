# DCGAN feasibility spike

Week-1 spike for the journal extension. The go/no-go gate from
[`extension_report.pdf`](../../../../extension_report.pdf) §10:

> Can GPT-5-mini produce a working DCGAN training script given the T5 skeleton?
> If yes, T5 is in the stretch scope. If no, T5 is demoted to future work
> and we commit harder to T4 robustness.

## What's in here

- `t5_skeleton.py` — the T5-shape input. Preserves B1 (imports + `Args`
  dataclass) and B8 (checkpoint save + wandb artifact upload). Blanks
  B1b..B7. Uses the renamed identifiers from §6 (`net_g/NetG`, `net_d/NetD`,
  `crit_adv`, `opt_g/opt_d`, `loader`, `draw_batch`) and keeps a trailing
  `Generator = NetG` alias (Option A″).
- `references/cgan_cnn_2d.py` — copy of `engiopt/cgan_cnn_2d/cgan_cnn_2d.py`.
  Source for the CNN architectural blocks.
- `references/gan_2d.py` — copy of `engiopt/gan_2d/gan_2d.py`.
  Source for the unconditional training structure.
- `run_spike.py` — inlines both references + the skeleton into a single
  prompt and calls GPT-5-mini `n_attempts` times. Writes each completion to
  `agent_outputs/dcgan_attempt_seed<N>_<ts>.py` + raw response + a
  per-attempt manifest entry.
- `verify.py` — four-stage check on each candidate file: `py_compile`,
  AST-stripped import (introspects `NetG`/`NetD`/`Args`/alias), forward pass
  on dummy tensors with contract shapes, and a subprocess training run
  (1 epoch, beams2d, batch_size=32, wandb disabled, timeout 300 s). A
  candidate passes the training stage if the process exits 0 OR if at least
  one `[Epoch ...` log line appears before the timeout.
- `agent_outputs/` — runtime output (per-attempt `.py` + `.raw.txt` + a
  combined `manifest.json`).
- `results.json` — runtime output from `verify.py`.

The eventual outcome (Y/N + supporting evidence) is written to
[`notes/journal_extension_decisions.md`](../../../notes/journal_extension_decisions.md).

## How to run

```bash
# From repo root, with .env loaded (OPENAI_API_KEY must be set):

# 1. Sample 3 completions from GPT-5-mini.
python benchmarks/spikes/dcgan_feasibility/run_spike.py

# 2. Verify them all (writes results.json).
python benchmarks/spikes/dcgan_feasibility/verify.py

# Optional: smaller / different model:
python benchmarks/spikes/dcgan_feasibility/run_spike.py --model openai:gpt-4.1 --seeds 7 8 9

# Optional: skip the (slowest) subprocess training stage:
python benchmarks/spikes/dcgan_feasibility/verify.py --skip-train
```

## Decision rule (per §10)

- **Go (T5 in stretch scope)** if ≥ 2 of 3 GPT-5-mini attempts pass `train`
  (script ran for at least one logged batch on beams2d, no exception
  before timeout). Implies the eventual T5 tier in the benchmark would be
  measurable, not vacuous.
- **No-go (T5 demoted to future work)** if ≤ 1 of 3 attempts pass `train`.
  Re-budget the 24h reserved for T5 toward T4 robustness per the
  defensive cut-path.
- **Inconclusive** if 2/3 pass `forward` but 0/3 pass `train`: likely a
  contract-detail issue in the skeleton itself, not a model-capability
  failure. Tighten the skeleton's contract spec and re-run before
  committing to the no-go path.

## What this spike is NOT

It is **not** the final T5 benchmark harness. Specifically:

- References are inlined in the prompt instead of being fetched via a
  `load_template_skeleton` tool (§7.4 / §8). The tool form is on the
  Week 3 build list.
- Verification is a coarse syntax→import→forward→1-epoch check, not the
  full §9 scorer (`model_quality_score` against a cached baseline,
  `eval_contract_violated`, ruff `code_quality_score`).
- Only one model (GPT-5-mini). The 60-trial grid in Week 5 will add
  Gemini-3-Flash and run T2/T3/T4 with terse + verbose contracts.
