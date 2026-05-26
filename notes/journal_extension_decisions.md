# Journal-extension decisions log

This file is the canonical record of the design choices made while building the
EngiAI journal-extension benchmark (training-code-generation). It captures
*decisions and their justifications*, not implementation details — those live
in code, in CLAUDE.md, or in [`extension_report.pdf`](../../extension_report.pdf).

## 2026-05-26 — DCGAN feasibility spike (T5 go/no-go gate)

### Decision: **GO. T5 is in stretch scope.**

### Question (from `extension_report.pdf` §10)

> Can GPT-5-mini produce a working DCGAN training script given the T5
> skeleton? If yes, T5 is in the stretch scope. If no, T5 is demoted to
> future work and we commit harder to T4 robustness.

### Setup

- Branch: `journal-extension/dcgan-feasibility-spike`.
- Spike harness: [`benchmarks/spikes/dcgan_feasibility/`](../benchmarks/spikes/dcgan_feasibility/README.md).
- Skeleton: a T5-shape file that preserves B1 (imports + `Args` dataclass at
  module top level) and B8 (checkpoint save inside `__main__`), with two
  BLANK regions — one at module top level for `NetG` / `NetD`, one inside
  `if __name__ == "__main__":` for the training body. Rename map from §6
  applied (`net_g/NetG`, `net_d/NetD`, `crit_adv`, `opt_g/opt_d`, `loader`,
  `draw_batch`). Trailing `Generator = NetG` alias (Option A″).
- References inlined in the prompt: `cgan_cnn_2d.py` (CNN-cGAN, ConvTranspose
  up-stack) and `gan_2d.py` (unconditional MLP-GAN, dataset wiring). DCGAN is
  not in EngiOpt, so synthesis was required.
- Model: `openai:gpt-5-mini`, 3 attempts with seeds 1/2/3, temperature
  default (gpt-5 family rejects custom temperature).
- Verification: `py_compile` → importlib import → forward pass on dummy
  `[B, latent_dim, 1, 1]` → subprocess run of `--n-epochs 1 --batch-size 32
  --no-track --no-save-model` with `PYTORCH_ENABLE_MPS_FALLBACK=1` (the
  benchmark itself will run on Euler CUDA where MPS gaps don't apply).
  Train-stage pass = exit code 0 OR at least one `[Epoch …` log line.

### Result

| Seed | syntax | import | forward | train (1 epoch, beams2d) |
|------|--------|--------|---------|---------------------------|
| 1    | PASS   | PASS   | PASS    | PASS (33.0 s, rc=0)        |
| 2    | PASS   | PASS   | PASS    | PASS (34.3 s, rc=0)        |
| 3    | PASS   | PASS   | PASS    | PASS (34.0 s, rc=0)        |

**3/3 attempts produced a runnable DCGAN training script on beams2d.** Decision
rule from the spike README required ≥ 2/3 — comfortably cleared.

Spot check of seed-1's `NetG`: ConvTranspose2d up-stack 1×1 → 7×7 → 13×13 →
25×25 → 50×50 → 100×100 with `BatchNorm2d` + `ReLU`, final `Sigmoid`,
`nn.functional.interpolate` to `design_shape` at the end. The condition path
from `cgan_cnn_2d.py` was correctly dropped (no `n_conds`, no `c_path`, no
concat). This is genuine synthesis of the two references, not memorisation
of either.

### Caveats noted during the spike

1. **MPS gradient gap.** On Apple Silicon, one of the three v1 attempts
   crashed in autograd at `aten::_upsample_bilinear2d_aa_backward`. The
   benchmark itself runs on Euler CUDA where this doesn't apply, so we set
   `PYTORCH_ENABLE_MPS_FALLBACK=1` as the default in `verify.py` to keep the
   spike measuring *model capability*, not *MPS op coverage*. Logged so we
   don't get bitten if a local-Mac smoke test surfaces the same kind of
   failure later.

2. **Skeleton-design pitfall (v1, archived under
   `agent_outputs/v1_top_level_b8/`).** The first iteration of the T5
   skeleton placed B8 at module top level, referencing `args`. The agent
   dutifully preserved that layout, so the candidates couldn't be imported
   for forward-pass introspection. Fixed by splitting BLANK into two
   regions (top-level classes, `__main__` body) and moving B8 inside the
   `__main__` guard. **Apply this rule to the eventual T2/T3/T4 templates:
   classes at module top level, training body + checkpoint save inside
   `if __name__ == "__main__":`. Eval files can then import the training
   module without side effects, which is what the §4 contract assumes
   anyway.**

3. **Python 3.13 dataclass + dynamic import.** When importing a candidate
   via `importlib.util.spec_from_file_location`, the module must be
   registered in `sys.modules[name]` *before* `exec_module` is called,
   otherwise the `@dataclass` decorator hits
   `AttributeError: 'NoneType' object has no attribute '__dict__'` in
   `dataclasses._is_type`. Worth folding into the eventual T5
   `load_template_skeleton` / `validate_python_syntax` tooling so this
   isn't rediscovered during the Jun 15–19 grid runs.

### What this means for the rest of Phase 3

- T5 stays in the stretch scope. Plan to run 2–3 qualitative T5 trials as
  overnight Euler batches during Jun 1–12, reported in Discussion (no
  metrics row), per the report's stretch-goals paragraph.
- The skeleton-design rule above (classes top-level, training in `__main__`,
  B8 inside) is **load-bearing**: it applies to T2, T3, and T4 too, not just
  T5. Carry it into the Week 3 AST blanker design — every BLANK region
  inside `__main__` should be tagged so the blanker can preserve the guard.
- The verify harness (`benchmarks/spikes/dcgan_feasibility/verify.py`) is a
  decent starting point for the Week 4 `training_code_scorer.py`. The four
  stages (syntax, import, forward, 1-batch train) map directly onto
  `syntax_valid` / `dryrun_passed` / `job_completed` from §9. The two
  things still missing for the real scorer are `model_quality_score`
  (needs the cached baseline cGAN run, kicked off as a parallel Week 1
  task) and `eval_contract_violated` (cross-file contract validator, Week 2).

### Files touched

- `benchmarks/spikes/dcgan_feasibility/` (new) — skeleton, harness, verifier,
  agent outputs.
- `notes/journal_extension_decisions.md` (this file).
