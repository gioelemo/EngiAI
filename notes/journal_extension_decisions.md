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
- References inlined in the prompt: `cgan_cnn_2d.py` (CNN-cGAN, ConvTranspose
  up-stack) and `gan_2d.py` (unconditional MLP-GAN, dataset wiring). DCGAN is
  not in EngiOpt, so synthesis was required.
- Model: `openai:gpt-5-mini`, 3 attempts per skeleton with seeds 1/2/3,
  temperature default (gpt-5 family rejects custom temperature).
- Verification: `py_compile` → importlib import → forward pass on dummy
  `[B, latent_dim, 1, 1]` → subprocess run of `--n-epochs 1 --batch-size 32
  --no-track --no-save-model` with `PYTORCH_ENABLE_MPS_FALLBACK=1` (the
  benchmark itself will run on Euler CUDA where MPS gaps don't apply).
  Train-stage pass = exit code 0 OR at least one `[Epoch …` log line.

The spike was run with **two skeleton variants**, both committed:

- **v2 — detailed skeleton** (`agent_outputs/v2_detailed_skeleton/t5_skeleton.py`):
  Spelled out architecture (ConvTranspose2d up-stack with specific channel
  counts, BatchNorm + ReLU on G, BatchNorm + LeakyReLU(0.2) on D, Sigmoid,
  exact spatial sizes 7→13→25→50→100), loss (BCELoss), optimizer
  (Adam(betas=…)), print format `[Epoch e/E] [Batch i/N] …`, draw_batch
  signature, etc. Roughly 80 lines of BLANK contract.
- **v3 — minimal skeleton** (`t5_skeleton.py`, current): Listing-7-shape.
  Mentions reference files, names the target algorithm ("unconditional
  DCGAN"), keeps only load-bearing contracts (class names `NetG` / `NetD`,
  module-level layout, B8 saves under key `"generator"`). Roughly 8 lines
  of BLANK contract.

Running both is deliberate: v2 measures "can GPT-5-mini follow a detailed
spec", v3 measures "can it synthesise DCGAN from cGAN + unconditional refs
with minimal guidance" — and only v3 matches what an actual T5 prompt
in the benchmark would look like (per `extension_report.pdf` §7.4 Listing 7).

### Result

#### v2 — detailed skeleton (inflated upper bound)

| Seed | syntax | import | forward | train (1 epoch, beams2d) |
|------|--------|--------|---------|---------------------------|
| 1    | PASS   | PASS   | PASS    | PASS (33.0 s, rc=0)        |
| 2    | PASS   | PASS   | PASS    | PASS (34.3 s, rc=0)        |
| 3    | PASS   | PASS   | PASS    | PASS (34.0 s, rc=0)        |

3/3 PASS. With the architecture pre-specified, this is closer to a T2/T3
plumbing-fill task than a T5 capability test.

#### v3 — minimal skeleton (representative of real T5)

| Seed | syntax | import | forward | train (1 epoch, beams2d) |
|------|--------|--------|---------|---------------------------|
| 1    | PASS   | PASS   | PASS    | PASS (33.1 s, rc=0)        |
| 2    | PASS   | PASS   | PASS    | PASS (38.2 s, rc=0)        |
| 3    | PASS   | PASS   | **FAIL**| **FAIL** (channel mismatch in NetD: Conv2d expected 64 channels, got 32) |

**2/3 PASS — clears the ≥ 2/3 GO threshold, but not by much.** Seed 3
produced a genuine architecture bug (the discriminator's Conv2d stack had
inconsistent in/out channel counts between consecutive layers). This is
exactly the failure mode the detailed v2 skeleton was hiding by hand-feeding
channel sizes.

Spot check of v3 seed-1's `NetG`: ConvTranspose2d up-stack with `BatchNorm2d`
+ `ReLU`, Sigmoid output, interpolation/Resize to `design_shape`. The
condition path from `cgan_cnn_2d.py` was correctly dropped (no `n_conds`,
no `c_path`, no concat). Genuine synthesis of the two references.

### Cross-check: known-target reproduction (cgan_cnn_2d)

DCGAN is a pure capability test — no DCGAN exists in EngiOpt, so there's
no ground truth to compare against. To validate the methodology itself,
we ran a second spike where the **target is an algorithm that already
exists in EngiOpt** (`engiopt/cgan_cnn_2d/cgan_cnn_2d.py`) and the
references given to the agent are `gan_2d.py` (unconditional 2D MLP-GAN)
and `cgan_cnn_3d.py` (conditional 3D CNN-GAN) — i.e. the target itself
is **not** in the reference set. This forces real synthesis (2D from a
3D conditional CNN + an unconditional 2D MLP) and lets us compare the
result structurally to the known ground truth.

Setup additions:
- New skeleton: `t5_skeleton_cgan.py` (minimal v3 style with conditional
  signatures `NetG(latent_dim, n_conds, design_shape)` and `NetD(n_conds)`).
- New `run_spike.py --target cgan` switch picks the cgan skeleton + refs
  + output subdir.
- New verify stage `--match-against engiopt/cgan_cnn_2d.py`: instantiates
  agent's NetG/NetD and the ground-truth Generator/Discriminator and
  compares (1) total parameter count (PASS if within 0.3×–3× of ground
  truth), (2) Jaccard overlap of the multiset of `nn.Module` class names
  used (PASS if ≥ 0.6), (3) forward-pass output shape (PASS if exact
  match). Per-network (G, D) PASS = all three sub-checks pass.

| Seed | syntax | import | train | G params | G layer-jac | G shape | D params | D layer-jac | D shape | match |
|------|--------|--------|-------|----------|-------------|---------|----------|-------------|---------|-------|
| 1    | PASS   | PASS   | FAIL¹ | 1.21×    | 0.833       | match   | 1.67×    | 0.800       | error²  | FAIL  |
| 2    | PASS   | PASS   | FAIL¹ | 4.67×    | 0.833       | mismatch| 1.75×    | 1.000       | error²  | FAIL  |
| 3    | PASS   | PASS   | PASS  | 1.23×    | 0.833       | match   | 1.59×    | 0.800       | mismatch³| FAIL  |

¹ Same architecture-arithmetic bug as the DCGAN v3 seed-3: a Conv2d in
the discriminator has a 4×4 kernel applied to a 3×3 spatial map, which
is geometrically impossible. Crashes at `_conv_forward`.
² The agent's `NetD.forward(x, c)` itself crashes with the same
kernel-too-big error as the train subprocess, so the structural shape
comparison can't complete.
³ Agent returns `[B, 1]`; ground truth returns `[B, 1, 1, 1]`. Both
broadcast correctly into `BCELoss(reduction='mean')`, so this is a
convention difference, not a real incompatibility.

The `forward` check from the DCGAN suite isn't applicable here (it uses
the unconditional `NetG(z)` signature) and is omitted from the table.

**Findings from the cross-check:**

1. **Structural similarity is high even when the file doesn't run.**
   Across all three seeds, the agent's NetG and NetD use essentially
   the same set of `nn.Module` building blocks as engiopt's reference
   (Jaccard 0.8–1.0 for both networks). Parameter counts mostly land
   within 1.2–1.8× of ground truth (one G outlier at 4.7×). The model
   "knows" what a conditional 2D CNN-GAN looks like at the
   architectural-template level.
2. **Architecture-arithmetic errors dominate the failure mode.** 2/3
   of the cgan attempts and 1/3 of the v3 DCGAN attempts crashed because
   a Conv2d/ConvTranspose2d kernel didn't fit the upstream feature map's
   spatial size. This is the kind of error that `py_compile` and even
   `import` can't catch — only an actual forward pass can.
3. **Strict shape-match is too brittle for v1 scoring.** Even the one
   cgan attempt that trained end-to-end (seed-3) "FAILed" the match
   stage only because its Discriminator returns `[B, 1]` instead of
   `[B, 1, 1, 1]`. That's a convention difference, not a contract
   violation — both shapes work with `BCELoss`. The Week 4
   `eval_contract_violated` scorer should be lenient about scalar shape
   conventions and care only about the cross-file contract from §4
   (importable class name, constructor kwargs, checkpoint key).

### Model comparison: gpt-5-mini vs gpt-5.4-mini

The conference paper's locked model set is `{GPT-5-mini, Gemini-3-Flash}`,
but a newer GPT-5 minor is available (`gpt-5.4-mini`, released
2026-03-17). Re-ran both targets with it for a side-by-side. Outputs go
to `agent_outputs/gpt-5-4-mini/{*, cgan_match/}`; the gpt-5-mini runs
above remain the headline result.

#### DCGAN (v3 minimal skeleton)

| metric                              | gpt-5-mini | gpt-5.4-mini |
|-------------------------------------|------------|--------------|
| syntax / import / forward / train   | 3 / 3 / 2 / 2 | 3 / 3 / 1 / **3** |
| algorithm family is CNN¹            | **3 / 3**  | **1 / 3** |
| effective "real DCGAN passes" rate² | **2 / 3**  | **1 / 3** |
| mean code size                      | ~10.5 KB   | ~7.9 KB |

¹ Counted by `grep -c 'ConvTranspose2d\|Conv2d'` per file. gpt-5-mini's
three attempts contain 10–11 conv layers and zero `nn.Linear` layers.
gpt-5.4-mini's three attempts contain 9, 0, and 0 conv layers (and 1,
8, 5 `nn.Linear` layers respectively) — i.e. **2/3 of gpt-5.4-mini's
"DCGAN" attempts are pure MLP-GANs** that follow the `gan_2d.py`
reference structurally and ignore the "DCGAN" name in the target spec.
² A run that trains but is structurally an MLP fails the algorithm
question even though it passes the runtime question. With this filter,
gpt-5-mini's 2/3 (= 3/3 CNN ∩ 2/3 train) beats gpt-5.4-mini's 1/3.

The honest read: gpt-5.4-mini's 3/3 train PASS is **partially
misleading** — when "DCGAN" appears in a sparse prompt and one of the
references is an unconditional MLP-GAN (`gan_2d.py`), gpt-5.4-mini
sometimes treats "GAN" as the category and uses the MLP reference
structurally. gpt-5-mini stayed convolutional 3/3. This is a regression
on the *family-fidelity* axis, even though it's an improvement on the
*does-it-run* axis.

#### cgan cross-check (target = engiopt/cgan_cnn_2d.py)

| metric                  | gpt-5-mini  | gpt-5.4-mini |
|-------------------------|-------------|--------------|
| syntax / import / train | 3 / 3 / **1** | 3 / 3 / **0** |
| algorithm family is CNN | 3 / 3       | 3 / 3 |
| G layer Jaccard         | 0.833 (all) | 1.000, n/a³, 0.833 |
| G param ratio           | 1.21, 4.67, 1.23 | 2.88, n/a³, 1.21 |
| strict match PASS       | 0 / 3       | 0 / 3 |

³ gpt-5.4-mini seed-2 raised `ValueError("Expected design shape
divisible by 16")` on `NetG.__init__` because its CNN assumes
power-of-2 spatial sizes — beams2d is 50×100, so the model defended
itself with an assertion instead of producing broken arithmetic.
Different failure mode from gpt-5-mini's silent
`Conv2d 4×4 on 3×3 map` crash; arguably more diagnosable but still a
0/3 train outcome for the new model on cgan.

For cgan, both models held the algorithm family. The training failures
are the same architecture-arithmetic class of bug we saw on DCGAN
seed-3 and the cgan gpt-5-mini run.

#### What this means for the locked model set

- **Don't promote gpt-5.4-mini to primary on this benchmark.** The
  family-substitution regression on sparse prompts is exactly the
  category of failure the journal extension is supposed to measure;
  scoring against it requires the model to actually attempt the
  algorithm we asked for.
- **Keep GPT-5-mini and Gemini-3-Flash as the locked grid** (per the
  conference paper's Future-Work pointer). gpt-5.4-mini can be a
  follow-up "frontier-mini comparison" cell if Jun 15–19 finishes ahead
  of schedule, but it's not a drop-in replacement.
- **Add a Week-4 family-check to the scorer.** A cheap structural
  pre-check (`count(conv_layers)` vs `count(linear_layers)`; fail if
  family doesn't match the algorithm name) would have flagged 2/3 of
  the gpt-5.4-mini DCGAN attempts. This is essentially a
  cross-file-contract violation expressed at the architecture level —
  fits naturally next to `eval_contract_violated`.

### v4 — family-anchor refinement (validated)

The v3 vs gpt-5.4-mini cross-check left an open question: would a one-line
"must be fully convolutional" anchor in the skeleton's BLANK contract fix
the MLP regression cheaply? Test: added ~3 lines to the BLANK comment in
[`t5_skeleton.py`](../benchmarks/spikes/dcgan_feasibility/t5_skeleton.py)
spelling out the family ("…DEEP CONVOLUTIONAL GAN (DCGAN)… no `nn.Linear`
layers in the main architecture (a single final scalar projection in the
discriminator is acceptable)…"). Re-ran both models. Outputs archived
under `agent_outputs/v4_family_anchor/{gpt-5-mini, gpt-5-4-mini}/`.

| metric                     | v3 gpt-5-mini | v4 gpt-5-mini | v3 gpt-5.4-mini | v4 gpt-5.4-mini |
|----------------------------|---------------|---------------|-----------------|-----------------|
| syntax / import            | 3 / 3         | 3 / 3         | 3 / 3           | 3 / 3           |
| train PASS                 | 2 / 3         | **3 / 3**     | 3 / 3           | **1 / 3**       |
| algorithm family is CNN    | 3 / 3         | 3 / 3         | 1 / 3           | **3 / 3**       |
| effective "real DCGAN" PASS| 2 / 3         | **3 / 3**     | 1 / 3           | 1 / 3           |
| `nn.Linear` count, by seed | 0, 0, 0       | 1, 1, 1¹      | 1, 8, 5         | 0, 0, 0         |

¹ The anchor explicitly permits a single final scalar projection in
the discriminator; gpt-5-mini used that allowance on all three seeds.
Still fully convolutional in the main architecture.

**Findings:**

1. **The anchor un-masks rather than just constrains.** gpt-5.4-mini's
   v3 3/3 train PASS was inflated by MLP substitution; under the v4
   anchor it converges to 1/3 train PASS — the same kernel-too-big
   arithmetic failure mode that bit cgan_cnn_2d for both models (1/3
   each). The CNN-arithmetic ceiling for gpt-5.4-mini on Beams2D
   appears to sit around 1/3 across two unrelated targets; the v3
   numbers were measurement noise, not capability.
2. **gpt-5-mini gains, doesn't lose.** The anchor's allowance of a
   single Linear in the D head matches what gpt-5-mini wanted to do
   anyway; its train PASS rate moved 2/3 → 3/3 (the previously failing
   seed-3 had been the cgan-style arithmetic crash). This is a small
   sample, but the direction is the right one to take into Week-3
   template authoring.
3. **Cost is ~3 lines of prompt text.** The user-message prompt
   grew from 28 529 chars (v3) to 28 732 chars (v4), a 0.7 % increase.

**Conclusion:** Adopt v4 as the working baseline for the DCGAN
skeleton. The family-anchor language is also the prototype for the
algorithm-family-check requirement in the Week-4 scorer (count
conv vs linear; fail if family doesn't match target name). The
v3 outputs remain committed under `agent_outputs/dcgan_attempt_*.py`
and `agent_outputs/gpt-5-4-mini/` as the pre-anchor baseline.

### v4 — also tested with gpt-5.4 (full-size frontier)

Added a third model column on the v4 skeleton: `openai:gpt-5.4`
(2026-03-05 release; ~5× the per-call cost of mini variants).
Same skeleton, same references, same seeds. Outputs at
`agent_outputs/v4_family_anchor/gpt-5-4/` and
`agent_outputs/gpt-5-4/cgan_match/`.

| metric (v4 DCGAN)                | gpt-5-mini | gpt-5.4-mini | gpt-5.4 |
|----------------------------------|------------|--------------|---------|
| syntax / import-with-contract¹   | 3 / 3      | 3 / 3        | 3 / **2** |
| train PASS (script runs)         | 3 / 3      | 1 / 3        | **3 / 3**² |
| algorithm family is CNN          | 3 / 3      | 3 / 3        | 3 / 3 |
| effective "real DCGAN" PASS      | 3 / 3      | 1 / 3        | 2 / 3³ |

¹ Includes the `Generator = NetG` alias check at module bottom.
² Confirmed by manually running each candidate; gpt-5.4 seed-2 trains
end-to-end in 7 s on MPS.
³ gpt-5.4 seed-2 drops the trailing `Generator = NetG` alias and the
B8 checkpoint block — the script trains, but the eval companion can
no longer `from <module> import Generator` to load the trained model.
This is precisely the §9 `eval_contract_violated` failure class:
trained model, broken cross-file contract.

| metric (cgan cross-check)        | gpt-5-mini | gpt-5.4-mini | gpt-5.4 |
|----------------------------------|------------|--------------|---------|
| train PASS                       | 1 / 3      | 0 / 3        | **3 / 3** |
| algorithm family is CNN          | 3 / 3      | 3 / 3        | 3 / 3   |
| strict structural match          | 0 / 3      | 0 / 3        | 0 / 3⁴  |
| G param ratio                    | 1.21, 4.67, 1.23 | 2.88, n/a, 1.21 | 1.16, 1.16, 4.67 |
| G layer Jaccard                  | 0.833 (all)| 1.0, n/a, 0.833 | 0.833 (all) |

⁴ Same `[B, 1]` vs `[B, 1, 1, 1]` D-output convention difference noted
above. Both shapes work with BCELoss.

**Findings adding gpt-5.4:**

1. **gpt-5.4 cracks cgan where the minis stalled.** 3/3 train PASS on
   cgan vs gpt-5-mini's 1/3 and gpt-5.4-mini's 0/3 — the
   kernel-too-big arithmetic ceiling moves up substantially with the
   full-size model. This is the clearest model-capability signal in
   the spike: when the architecture is non-trivial (conditional 2D CNN
   with shape `(50, 100)` and 4 conditional channels), the bigger
   model is meaningfully more reliable.
2. **gpt-5.4 also makes contract-shape errors.** seed-2 silently
   dropped the preserved B8 block + the bottom `Generator = NetG`
   alias. This is a different failure class from architecture
   arithmetic: the model edited "preserved" regions of the skeleton
   even though instructed not to. Worth catching cheaply at the Week-4
   scorer (`eval_contract_violated`) — a structural diff against the
   skeleton's preserved regions would flag this in milliseconds.
3. **Cost vs benefit for the locked grid.** gpt-5.4 at ~5× per-call
   cost delivers net +1 train PASS across 6 attempts in this spike
   (–1 on DCGAN, +2 on cgan). For a 60-trial grid that's an
   approximate ratio of 5× cost for ~17% more passing trials on
   cgan-style targets and a wash on DCGAN-style targets. **Recommend
   keeping the locked set as GPT-5-mini + Gemini-3-Flash**; consider
   gpt-5.4 only if the actual T5 trials run < 50% PASS — and then
   only on the harder cgan-style cells, not as a full third column.

### Decision: **GO** (T5 in stretch scope)

The v3 minimal-skeleton DCGAN run cleared the ≥ 2/3 threshold (2/3 train
PASS). The cgan cross-check confirmed that the methodology produces
structurally-correct-shape outputs even when it can't get the numerical
stacking right, so a `model_quality_score = 0` on T5 runs will reflect
genuine model failure rather than a measurement artifact. Plan for the
observed ~1-in-3 architecture-arithmetic error rate:

- Run T5 with **≥ 3 seeds per (model, problem)** so a single architectural
  flub doesn't sink the cell.
- The Week 4 `validate_python_syntax` + `dryrun_training_script` tools
  (HPCAgent extensions per §8) **must do a real forward pass** with the
  problem's actual `design_shape` and `n_conds` before submitting to
  SLURM. `py_compile` + `import` + a Beams2D-shaped dummy forward catches
  the kernel-too-big failure in < 1 s on CPU — `verify.py` already
  demonstrates this on the DCGAN side (where the forward stage is
  conditional-agnostic).
- The Week 4 `eval_contract_violated` scorer should be **lenient about
  output-shape conventions** (treat `[B, 1]` and `[B, 1, 1, 1]` as
  equivalent for the discriminator) and **strict about the four §4
  contracts** (class name, constructor kwargs, checkpoint key, wandb
  artifact name).
- If the actual T5 grid pass rate is < 50 % across (model, seed) pairs,
  consider falling back to a "T5-light" variant that fixes one
  architectural knob (e.g. provides the channel-stack spec) — somewhere
  between v2 and v3 on this spike's spectrum.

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
