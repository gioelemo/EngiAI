# Photonics2D baselines — Photonics2D **v0** (retired)

These are the per-seed reference metric CSVs that graded every Photonics2D
training-code run up to and including the submitted JMD paper. They are kept
here, one directory below where the scorer looks, because they are **no longer
valid references** but are still the provenance of published numbers.

## Why they were retired

They were produced against `engibench.problems.photonics2d.v0`, whose
`conditions` had three fields (`lambda1`, `lambda2`, `blur_radius`), and against
the `IDEALLab/photonics_2d_120_120_v0` dataset. The repo now pins engibench
`dbd753b4` and uses **v1**, which reports six conditions — the same three plus
`num_elems_x`, `num_elems_y` and `num_optimization_steps` — and the
`..._v1` dataset.

So a v1-trained agent model differs from these baselines in both conditioning
width and the design distribution its MMD is measured against.
`model_quality = clip(baseline_mmd / agent_mmd, 0, 1)` divides two numbers that
were not measured against the same reference, which is not a meaningful grade.

## Why they are moved rather than left in place with a warning

`training_code_scorer._baseline_mmd` accepts any readable CSV with a positive
`mmd` for the trial's `(algorithm, seed)`; it has no notion of which problem
version produced it. Left in the parent directory these files would silently
green-light the preflight and grade v1 runs against v0 references. Moved here
they are invisible to the lookup; the parent now holds the regenerated v1 seeds
1-5, and seeds 6-10 are refused at preflight (`no committed baseline`) — see the
regeneration steps in `../README.md`.

Regenerating writes fresh CSVs into the parent directory. This directory can
then be deleted, or kept as the record behind the submitted paper's numbers.
