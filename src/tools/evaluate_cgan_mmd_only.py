"""MMD-only single-seed evaluation for the ``cgan_cnn_2d`` reference model.

A drop-in twin of ``engiopt.cgan_cnn_2d.evaluate_cgan_cnn_2d`` (the per-algorithm
eval script EngiOpt PR #75 deleted) that loads the same wandb generator artifact
and generates the same designs, but scores them with :func:`mmd_only_metrics`
instead of that script's ``engiopt.metrics.metrics`` aggregate (also removed by
PR #75) -- skipping the per-design ``optimize()``/``simulate()`` loop that makes
photonics eval cost ~80 min/seed. The produced CSV
has the identical schema (``iog,cog,fog,mmd,dpp,viol,seed,problem_id,model_id,
n_samples,sigma``) with a real ``mmd``/``dpp``, ``NaN`` for the simulation-derived
``iog``/``cog``/``fog``, and ``NaN`` for ``viol`` -- which upstream declares
*cheap*, so unlike the other three it is withheld for a different reason: scoring
through :func:`mmd_only_metrics` bypasses ``EvaluationContext`` entirely, and
``builtin.viol`` needs one. Reporting it here would mean reimplementing upstream's
constraint count, which is what adopting the registry removed. The registry-backed
paths therefore carry a real ``viol`` and this twin does not; see
``mmd_eval``'s module docstring. The training-code scorer grades ``model_quality``
(which uses only ``mmd``) identically either way.

Like that script, it draws conditions per seed (``sample_conditions(seed=seed)``).
``python -m engiopt.evaluate`` draws them once, from the spec's
``condition_seed`` (1 for beams2d and photonics2d), so the two score the same
conditions only when ``seed`` equals it.

Two entry points, both used only when the harness enables MMD-only eval:
  * :func:`run_mmd_only_eval` -- in-process, called by ``evaluate_model``'s
    canonical branch (avoids the subprocess + its 30-min timeout).
  * the ``python -m src.tools.evaluate_cgan_mmd_only`` CLI -- called by the
    photonics ``generate_baselines.sh`` (same flags as the pre-#75 engiopt eval
    script).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import torch as th

from src.tools.mmd_eval import mmd_only_metrics

# Heavy/networked deps (wandb, engiopt Generator, engibench) are imported lazily
# inside run_mmd_only_eval; mirror the repo convention for deferred imports.
# ruff: noqa: PLC0415, I001


def run_mmd_only_eval(  # noqa: PLR0913
    *,
    problem_id: str,
    seed: int = 1,
    n_samples: int = 50,
    sigma: float = 10.0,
    wandb_project: str = "engiopt",
    wandb_entity: str | None = None,
    output_csv: str = "cgan_cnn_2d_{problem_id}_metrics.csv",
) -> str:
    """Load the retrained cGAN generator, sample designs, score MMD-only, append CSV.

    Mirrors the pre-EngiOpt-PR-#75 ``evaluate_cgan_cnn_2d``'s model-loading +
    sampling verbatim (reusing engiopt's ``Generator``, now in
    ``engiopt.generators.cgan_cnn_2d.cgan_cnn_2d``, + ``sample_conditions``) so the
    ``mmd`` it produces is identical to that script's full-oracle path; only the
    metric computation is swapped. Returns the written CSV path.
    """
    from engibench.utils.all_problems import BUILTIN_PROBLEMS
    import wandb

    from engiopt.generators.cgan_cnn_2d.cgan_cnn_2d import Generator
    from engiopt.dataset_sample_conditions import sample_conditions
    from engiopt.transforms import get_scalar_condition_keys

    problem = BUILTIN_PROBLEMS[problem_id]()
    problem.reset(seed=seed)

    th.manual_seed(seed)
    th.backends.cudnn.deterministic = True

    if th.backends.mps.is_available():
        device = th.device("mps")
    elif th.cuda.is_available():
        device = th.device("cuda")
    else:
        device = th.device("cpu")

    # Harness-owned conditions + held-out reference designs (identical call to the
    # pre-#75 engiopt eval script, so the sampled designs the MMD is computed
    # against match).
    # sampled_conditions is unused here (mmd needs only the designs); the full
    # oracle passes it to problem.optimize(), which we skip.
    conditions_tensor, _, sampled_designs_np, _ = sample_conditions(
        problem=problem, n_samples=n_samples, device=device, seed=seed
    )
    conditions_tensor = conditions_tensor.unsqueeze(-1).unsqueeze(-1)

    # Restore the pytorch generator from wandb (same artifact evaluate_model stages
    # for `python -m engiopt.evaluate`).
    if wandb_entity is not None:
        artifact_path = f"{wandb_entity}/{wandb_project}/{problem_id}_cgan_cnn_2d_generator:seed_{seed}"
    else:
        artifact_path = (
            f"{wandb_project}/{problem_id}_cgan_cnn_2d_generator:seed_{seed}"
        )

    api = wandb.Api()
    artifact = api.artifact(artifact_path, type="model")

    run = artifact.logged_by()
    if run is None or not hasattr(run, "config"):
        raise ValueError(f"Failed to retrieve the run for artifact {artifact_path}")
    artifact_dir = artifact.download()

    ckpt_path = Path(artifact_dir) / "generator.pth"
    ckpt = th.load(ckpt_path, map_location=th.device(device))
    model = Generator(
        latent_dim=run.config["latent_dim"],
        # Only the conditions that are dataset columns reach the model; see
        # engiopt.transforms.get_scalar_condition_keys. photonics2d declares six
        # and feeds three.
        n_conds=len(get_scalar_condition_keys(problem, problem.dataset["train"])),
        design_shape=problem.design_space.shape,
        generator_output_activation=run.config.get(
            "generator_output_activation", "tanh"
        ),
    )
    model.load_state_dict(ckpt["generator"])
    model.eval()
    model.to(device)

    z = th.randn(
        (n_samples, run.config["latent_dim"], 1, 1), device=device, dtype=th.float
    )
    gen_designs = model(z, conditions_tensor)
    gen_designs_np = gen_designs.detach().cpu().numpy()
    gen_designs_np = gen_designs_np.reshape(n_samples, *problem.design_space.shape)
    gen_designs_np = np.clip(gen_designs_np, 1e-3, 1)

    # MMD-only: same mmd()/dpp() as the oracle, no optimize()/simulate() loop.
    metrics_dict: dict[str, object] = dict(
        mmd_only_metrics(problem, gen_designs_np, sampled_designs_np, sigma)
    )
    metrics_dict.update(
        {
            "seed": seed,
            "problem_id": problem_id,
            "model_id": "cgan_cnn_2d",
            "n_samples": n_samples,
            "sigma": sigma,
        }
    )

    out_path = output_csv.format(problem_id=problem_id)
    # Ensure the CSV's parent exists so callers can pass any output path (the grid
    # writes under outputs/eval_.../); the writer owning this keeps callers simple.
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    write_header = not Path(out_path).exists()
    pd.DataFrame([metrics_dict]).to_csv(
        out_path, mode="a", header=write_header, index=False
    )
    return out_path


@dataclasses.dataclass
class Args:
    """Command-line arguments (a subset of the engiopt eval script's, matched)."""

    problem_id: str = "beams2d"
    """Problem identifier."""
    seed: int = 1
    """Random seed to run."""
    wandb_project: str = "engiopt"
    """Wandb project name."""
    wandb_entity: str | None = None
    """Wandb entity name."""
    n_samples: int = 50
    """Number of generated samples per seed."""
    sigma: float = 10.0
    """Kernel bandwidth for MMD and DPP metrics."""
    output_csv: str = "cgan_cnn_2d_{problem_id}_metrics.csv"
    """Output CSV path template; may include {problem_id}."""


if __name__ == "__main__":
    import tyro

    args = tyro.cli(Args)
    path = run_mmd_only_eval(
        problem_id=args.problem_id,
        seed=args.seed,
        n_samples=args.n_samples,
        sigma=args.sigma,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        output_csv=args.output_csv,
    )
    print(f"Seed {args.seed} done (MMD-only); appended to {path}")
