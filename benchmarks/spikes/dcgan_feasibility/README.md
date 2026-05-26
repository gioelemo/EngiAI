# DCGAN feasibility spike

Week-1 spike for the journal extension. The go/no-go gate from
[`extension_report.pdf`](../../../../extension_report.pdf) §10:

> Can GPT-5-mini produce a working DCGAN training script given the T5 skeleton?
> If yes, T5 is in the stretch scope. If no, T5 is demoted to future work
> and we commit harder to T4 robustness.

## What's in here

- `t5_skeleton.py` — **the current minimal T5 skeleton** (Listing-7
  shape, see `extension_report.pdf` §7.4). Preserves B1 (imports + `Args`
  dataclass) and B8 (checkpoint save with the `"generator"` key). Two
  BLANK regions: NetG/NetD classes at module top level, training body
  inside `if __name__ == "__main__":`. Names the target algorithm and the
  reference files; otherwise no architectural hand-holding.
- `references/cgan_cnn_2d.py` — copy of `engiopt/cgan_cnn_2d/cgan_cnn_2d.py`.
  Source for the CNN architectural blocks.
- `references/gan_2d.py` — copy of `engiopt/gan_2d/gan_2d.py`.
  Source for the unconditional training structure.
- `run_spike.py` — inlines both references + the skeleton into a single
  prompt and calls GPT-5-mini `n_attempts` times. Writes each completion to
  `agent_outputs/dcgan_attempt_seed<N>_<ts>.py` + raw response + a
  per-attempt manifest entry.
- `verify.py` — four-stage check on each candidate file: `py_compile`,
  importlib import (introspects `NetG`/`NetD`/`Args`/alias), forward pass
  on dummy tensors with contract shapes, and a subprocess training run
  (1 epoch, beams2d, batch_size=32, wandb disabled, timeout 300 s,
  `PYTORCH_ENABLE_MPS_FALLBACK=1`). A candidate passes the training stage
  if the process exits 0 OR if at least one `[Epoch ...` log line appears
  before the timeout.
- `agent_outputs/v1_top_level_b8/` — committed historical archive: v1
  attempts produced under a broken first-draft skeleton that put B8 at
  module top level. None of the three could be imported. Kept as evidence
  for the skeleton-design rule recorded in
  [`notes/journal_extension_decisions.md`](../../../notes/journal_extension_decisions.md).
- `agent_outputs/v2_detailed_skeleton/` — committed historical archive: v2
  attempts under an over-specified skeleton (~80-line BLANK contract:
  exact channel stack, BatchNorm/ReLU, BCELoss, Adam betas, print format).
  All three passed every verify stage — but this is a `T2/T3`-flavoured
  test, not a real T5. Kept so v2 vs v3 results can be compared.
  Includes its own `t5_skeleton.py` snapshot, attempts, `manifest.json`,
  and `results.json`.
- `agent_outputs/dcgan_attempt_*.py` / `manifest.json`,
  `results.json` — runtime output for the **current (v3 minimal)** run.
  Gitignored; rerun `run_spike.py` + `verify.py` to regenerate.

The outcome (with v2 vs v3 comparison + supporting evidence) is written to
[`notes/journal_extension_decisions.md`](../../../notes/journal_extension_decisions.md).

## How to run

```bash
# From repo root, with .env loaded (OPENAI_API_KEY must be set):

# --- DCGAN feasibility (default target; pure capability test) ---

# 1. Sample 3 completions from GPT-5-mini.
python benchmarks/spikes/dcgan_feasibility/run_spike.py

# 2. Verify them all (writes results.json).
python benchmarks/spikes/dcgan_feasibility/verify.py

# --- cgan_cnn_2d cross-check (target exists in engiopt, structural match) ---

# 1. Sample 3 cgan completions (different skeleton + references).
python benchmarks/spikes/dcgan_feasibility/run_spike.py --target cgan

# 2. Verify + structural match against engiopt's real cgan_cnn_2d.
python benchmarks/spikes/dcgan_feasibility/verify.py \
    --glob 'cgan_match/cgan_attempt_*.py' \
    --match-against benchmarks/spikes/dcgan_feasibility/references/cgan_cnn_2d.py \
    --out benchmarks/spikes/dcgan_feasibility/agent_outputs/cgan_match/results.json

# Optional: smaller / different model:
python benchmarks/spikes/dcgan_feasibility/run_spike.py --model openai:gpt-4.1 --seeds 7 8 9

# Optional: skip the (slowest) subprocess training stage:
python benchmarks/spikes/dcgan_feasibility/verify.py --skip-train
```

### Targets

| target | skeleton              | refs                            | output subdir           | match check |
|--------|-----------------------|---------------------------------|-------------------------|-------------|
| dcgan  | t5_skeleton.py        | cgan_cnn_2d.py + gan_2d.py      | agent_outputs/          | — (no DCGAN ground truth in engiopt) |
| cgan   | t5_skeleton_cgan.py   | gan_2d.py + cgan_cnn_3d.py      | agent_outputs/cgan_match/ | structural vs engiopt/cgan_cnn_2d.py |

### Match check (`--match-against`)

Compares each agent file's `NetG` / `NetD` to the ground-truth file's
`Generator` / `Discriminator`:

- **Param ratio**: PASS if `agent_params / gt_params` ∈ [0.3, 3.0].
- **Layer Jaccard**: PASS if Jaccard overlap of the multiset of `nn.Module`
  class names used is ≥ 0.6.
- **Forward output shape**: PASS if exact match (the v1 spike treated this
  strictly; the writeup notes a known false-positive on `[B, 1]` vs
  `[B, 1, 1, 1]` convention differences).

Per-network `match.G.pass` / `match.D.pass` = all three sub-checks PASS.
Per-attempt `match.ok` = both networks PASS.

## Decision rule (per §10)

Read off the **v3 (minimal skeleton)** result — v2 inflates because it
hand-feeds architecture details.

- **Go (T5 in stretch scope)** if ≥ 2 of 3 attempts pass `train` on the
  v3 skeleton (script ran for at least one logged batch on beams2d, no
  exception before timeout). Implies the eventual T5 tier in the
  benchmark would be measurable, not vacuous.
- **No-go (T5 demoted to future work)** if ≤ 1 of 3 v3 attempts pass `train`.
  Re-budget the 24h reserved for T5 toward T4 robustness per the
  defensive cut-path.
- **Inconclusive** if 2/3 pass `forward` but 0/3 pass `train`: likely a
  contract-detail issue in the skeleton itself, not a model-capability
  failure. Tighten the skeleton's contract spec and re-run before
  committing to the no-go path.

A wide gap between v2 (3/3 pass) and v3 (1/3 pass) would also be
informative: it would mean the model has the *parts* but can't compose
them — argument for a "T5-light" tier in between.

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
