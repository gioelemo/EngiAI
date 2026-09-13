#!/usr/bin/env python
r"""Extract sample designs from agent-authored T6v2 ("novel algorithm") models.

The open-synthesis tier (T6v2) has the LLM agent author its *own* generative
model (typically a conditional VAE) with a top-level ``CONTRACT`` dict. Each
trained trial logs its checkpoint to wandb as a ``model`` artifact aliased
``seed_{N}``. The functional-eval track already knows how to reload such a model
from its own authored class and sample from it; this script reuses that exact
machinery and adds rendering, so we can show the designs a novel algorithm
actually produces (for the paper figure).

Flow:  download checkpoint (wandb)  ->  find the authored class that loads it
(strict state-dict match)  ->  sample designs under real EngiBench conditioning
->  render a panel (optionally beside held-out real designs).

Because each seed is a *separately authored* script and the results dir records
no script path, the authored class is found by AUTO-MATCH: the one script whose
class strict-loads the checkpoint is, by construction, the right one. Pass
``--candidate`` to skip the search if you already know the file.

Examples
--------
Gemini's Beams2D T6v2 winner (seed 3), auto-matching the authored class::

    python scripts/extract_novel_designs.py \
        --problem beams2d --seed 3 \
        --wandb-entity <entity> \
        --wandb-project engiopt-grid-gemini-3-flash-preview-t6v2 \
        --n-samples 12 --with-reference \
        --out outputs/novel_designs/gemini_beams2d_t6v2_seed3

Offline pipeline check (no wandb, random weights) to verify sample+render::

    python scripts/extract_novel_designs.py --problem beams2d --seed 1 \
        --candidate outputs/training_scripts/t6v2/novel_cvae_t6v2_20260723_111358_090_0.py \
        --smoke --out /tmp/smoke
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# The artifact suffixes seen across authored T6v2 CONTRACTs, most-common first.
_SUFFIXES = ("model", "generator", "cvae")
_DEFAULT_SCRIPTS_DIR = REPO / "outputs" / "training_scripts" / "t6v2"


# Named explicitly rather than via __name__: run as a script -- which is how
# these are documented and invoked -- __name__ is "__main__", a sibling of
# "scripts" under root, so the handler configure_cli_logging installs would
# never see these records and every info line would vanish.
logger = logging.getLogger("scripts.extract_novel_designs")


def configure_cli_logging() -> None:
    """Route this package's log records to stderr, and nothing else's.

    A root ``basicConfig`` would also unmute every third-party library that logs
    at INFO -- torch, wandb, huggingface -- turning a previously clean stderr
    stream into noise. Scoping the handler to the ``scripts`` logger and turning
    off propagation reproduces exactly the output these scripts had as prints.

    Called from ``__main__`` only. At import scope it would hijack the logging
    configuration of whatever imported the module -- harvest_trained_scripts
    imports this one, and pytest imports both.
    """
    pkg_logger = logging.getLogger("scripts")
    if pkg_logger.handlers:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    pkg_logger.addHandler(handler)
    pkg_logger.setLevel(logging.INFO)
    pkg_logger.propagate = False


# --------------------------------------------------------------------------- #
# checkpoint retrieval
# --------------------------------------------------------------------------- #
def download_checkpoint(  # noqa: PLR0913
    *,
    entity: str | None,
    project: str,
    problem_id: str,
    algorithm: str,
    seed: int,
    device: Any,
    suffixes: tuple[str, ...] = _SUFFIXES,
) -> tuple[Any, int | None, str]:
    """Download the trained model artifact from wandb, trying known suffixes.

    Returns ``(ckpt_dict, latent_dim, suffix)``. ``latent_dim`` is read from the
    logging run's config (the authoritative value the model was built with); it
    is ``None`` if the run did not record it (then pass ``--latent-dim``).
    """
    import torch as th
    import wandb

    api = wandb.Api()
    last_err: Exception | None = None
    for suffix in suffixes:
        name = f"{problem_id}_{algorithm}_{suffix}"
        ref = f"{entity + '/' if entity else ''}{project}/{name}:seed_{seed}"
        try:
            artifact = api.artifact(ref, type="model")
        except Exception as exc:  # not found under this suffix -> try the next
            last_err = exc
            continue
        run = artifact.logged_by()
        logger.info(f"  found {ref}  (run {getattr(run, 'name', '?')})")
        artifact_dir = Path(artifact.download())
        pths = sorted(artifact_dir.glob("*.pth")) or sorted(artifact_dir.glob("*.pt"))
        if not pths:
            msg = f"artifact {ref} has no .pth/.pt checkpoint file"
            raise SystemExit(msg)
        ckpt = th.load(pths[0], map_location=device)
        latent_dim = None
        if run is not None and hasattr(run, "config"):
            try:
                latent_dim = int(run.config["latent_dim"])
            except (KeyError, TypeError, ValueError):
                latent_dim = None
        return ckpt, latent_dim, suffix
    msg = (
        f"No model artifact for seed {seed} under project {project!r} "
        f"(tried suffixes {suffixes}). Last error: {last_err}"
    )
    raise SystemExit(msg)


def load_local_checkpoint(path: Path, device: Any) -> Any:
    """Load a checkpoint pulled from the cluster (offline-wandb fallback)."""
    import torch as th

    return th.load(path, map_location=device)


# --------------------------------------------------------------------------- #
# authored-class resolution
# --------------------------------------------------------------------------- #
def build_from_candidate(
    candidate: Path, ckpt: Any, latent_dim: int, *, problem_id: str, device: Any
):
    """Import one authored script, build its class, strict-load the checkpoint.

    Returns ``(module, model)`` on success; raises on any mismatch (so the
    auto-matcher can treat a raise as "not this one").
    """
    from benchmarks.shared.algorithm_contracts import resolve_algorithm_contract
    from benchmarks.shared.contract_validator import _import_candidate
    from benchmarks.shared.problem_contracts import PROBLEM_MANIFEST
    from src.tools.functional_eval import _build_and_load

    contract = resolve_algorithm_contract(
        candidate.read_text(), algorithm="cgan_cnn_2d"
    )
    if contract is None:
        msg = f"{candidate.name}: no resolvable CONTRACT"
        raise ValueError(msg)
    module = _import_candidate(candidate)
    model = _build_and_load(
        module,
        contract=contract,
        problem_contract=PROBLEM_MANIFEST[problem_id],
        latent_dim=latent_dim,
        ckpt=ckpt,
        device=device,
    )
    return module, model, contract


def auto_match_candidate(
    scripts_dir: Path, ckpt: Any, latent_dim: int, *, problem_id: str, device: Any
):
    """Find the authored script whose class strict-loads this checkpoint.

    A checkpoint loads cleanly only into the architecture that produced it, so a
    successful strict ``load_state_dict`` uniquely identifies the right authored
    class (identical duplicates are equivalent -- same weights, same samples).
    """
    candidates = sorted(scripts_dir.glob("*.py"))
    logger.info(
        f"auto-matching authored class across {len(candidates)} scripts in {scripts_dir}"
    )
    for candidate in candidates:
        try:
            module, model, contract = build_from_candidate(
                candidate, ckpt, latent_dim, problem_id=problem_id, device=device
            )
        except Exception:  # wrong architecture / no CONTRACT / import error -> skip
            continue
        logger.info(
            f"  matched {candidate.name}  (class {contract.class_names[contract.primary_model_type]})"
        )
        return candidate, module, model, contract
    msg = (
        f"No authored script in {scripts_dir} strict-loads this checkpoint. "
        f"Point --candidate at the right script, or check --scripts-dir."
    )
    raise SystemExit(msg)


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #
def render_panel(
    rows: list[tuple[str, object]],
    out_stem: Path,
    *,
    title: str | None,
    cmap: str,
    ncols: int = 6,
) -> None:
    """Render aligned rows of designs, one row per ``(label, designs)``.

    Every row shows the same ``ncols`` columns under the SAME conditions, so a
    column is directly comparable top-to-bottom (real vs novel vs cGAN, etc.).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    mats = [(label, np.asarray(d, dtype=float)) for label, d in rows]
    ncols = min(ncols, *(m.shape[0] for _, m in mats))
    nrows = len(mats)

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(ncols * 1.4, nrows * 1.4), squeeze=False
    )
    for ax in axes.flat:
        ax.axis("off")
    for r, (label, m) in enumerate(mats):
        for c in range(ncols):
            axes[r][c].imshow(m[c], cmap=cmap, vmin=0, vmax=1, aspect="equal")
        axes[r][0].set_title(label, fontsize=8, loc="left")

    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(
            f"{out_stem}.{ext}", dpi=200, bbox_inches="tight", facecolor="white"
        )
    plt.close(fig)
    logger.info(f"wrote {out_stem}.png and {out_stem}.pdf")


def sample_cgan_baseline(  # noqa: PLR0913
    problem,
    conditions_tensor,
    *,
    problem_id: str,
    seed: int,
    n_samples: int,
    entity: str | None,
    project: str,
    device,
):
    """Sample the reference cGAN baseline under the same conditions (comparison row).

    Loads the canonical engiopt ``cgan_cnn_2d`` generator from the baseline wandb
    project (the same artifact the MMD grading uses) and samples under the RAW
    conditions, so its designs sit under the novel model's cell-by-cell.
    """
    import numpy as np
    import torch as th
    import wandb
    from engiopt.generators.cgan_cnn_2d.cgan_cnn_2d import Generator

    ref = (
        f"{entity + '/' if entity else ''}{project}"
        f"/{problem_id}_cgan_cnn_2d_generator:seed_{seed}"
    )
    logger.info(f"cGAN baseline: {ref}")
    art = wandb.Api().artifact(ref, type="model")
    run = art.logged_by()
    # Provenance guard (mirrors functional_eval._download_checkpoint): the seed
    # alias must point at THIS seed + problem, so the comparison cGAN is the same
    # reference model used for per-seed MMD grading, not a clobbered alias.
    cfg = getattr(run, "config", {}) or {}
    if (
        cfg.get("problem_id", problem_id) != problem_id
        or int(cfg.get("seed", seed)) != seed
    ):
        msg = (
            f"cGAN artifact {ref} logged by a run with problem={cfg.get('problem_id')} "
            f"seed={cfg.get('seed')} (expected {problem_id} seed {seed}) -- alias clobbered."
        )
        raise SystemExit(msg)
    ckpt = th.load(Path(art.download()) / "generator.pth", map_location=device)
    latent_dim = int(cfg["latent_dim"])
    model = Generator(
        latent_dim=latent_dim,
        n_conds=len(problem.conditions_keys),
        design_shape=problem.design_space.shape,
        generator_output_activation=cfg.get("generator_output_activation", "tanh"),
    )
    model.load_state_dict(ckpt["generator"])
    model.eval().to(device)
    z = th.randn((n_samples, latent_dim, 1, 1), device=device, dtype=th.float32)
    c = conditions_tensor.reshape(n_samples, -1, 1, 1)  # cGAN wants (B, n_conds, 1, 1)
    gen = model(z, c).detach().cpu().numpy()
    gen = gen.reshape(n_samples, *tuple(problem.design_space.shape))
    return np.clip(gen, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:  # noqa: PLR0912, PLR0915
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--problem", required=True, choices=["beams2d", "photonics2d"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument(
        "--algorithm", default="cgan_cnn_2d", help="launch algo id (artifact key)"
    )
    p.add_argument("--n-samples", type=int, default=12)
    p.add_argument(
        "--out", type=Path, required=True, help="output path stem (no extension)"
    )
    p.add_argument(
        "--cmap", default="gray_r", help="matplotlib colormap (default gray_r)"
    )
    p.add_argument(
        "--with-reference",
        action="store_true",
        help="add a row of real dataset designs",
    )
    p.add_argument("--ncols", type=int, default=6)
    p.add_argument(
        "--label",
        default="novel algorithm (T6v2)",
        help="row label for the --wandb-project model",
    )
    p.add_argument(
        "--extra-model",
        action="append",
        default=[],
        metavar="LABEL=PROJECT",
        help="add another novel-model row (repeatable), e.g. "
        "'GPT-5-mini=engiopt-grid-gpt-5-mini-t6v2'",
    )
    p.add_argument(
        "--no-title",
        action="store_true",
        help="omit the figure suptitle (for the paper)",
    )
    p.add_argument(
        "--cgan-project",
        default="engiopt-clean-100",
        help="wandb project of the reference cGAN baseline (comparison row)",
    )
    p.add_argument(
        "--no-cgan", action="store_true", help="skip the cGAN baseline comparison row"
    )
    # class resolution
    p.add_argument(
        "--candidate", type=Path, help="authored script to use (skips auto-match)"
    )
    p.add_argument("--scripts-dir", type=Path, default=_DEFAULT_SCRIPTS_DIR)
    p.add_argument(
        "--weave-project",
        default=None,
        help="entity/project of the cell's Weave traces (default: derived from "
        "--wandb-project, engiopt-grid -> engiai-grid); used to fetch the authored "
        "scripts when the local dir lacks them",
    )
    p.add_argument(
        "--no-weave", action="store_true", help="disable the Weave script fallback"
    )
    # checkpoint source
    p.add_argument("--wandb-entity", default=None)
    p.add_argument(
        "--wandb-project", default=None, help="grid cell's TRAINING_CODE_WANDB_PROJECT"
    )
    p.add_argument(
        "--artifact-suffix",
        default=None,
        help="force one suffix (else try model/generator/cvae)",
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        help="local .pth (offline-wandb fallback; needs --latent-dim)",
    )
    p.add_argument(
        "--latent-dim",
        type=int,
        default=None,
        help="override latent dim (local ckpt / --smoke)",
    )
    # debug
    p.add_argument(
        "--smoke",
        action="store_true",
        help="random-init, no download: test sample+render only",
    )
    args = p.parse_args()

    from benchmarks.shared.functional_adapter import route_conditions
    from src.tools.functional_eval import (
        _build_problem,
        _sample_conditions,
        _select_device,
        sample_designs,
    )

    device = _select_device()
    logger.info(f"device: {device}")
    problem = _build_problem(args.problem, args.seed)
    design_shape = tuple(problem.design_space.shape)
    logger.info(f"problem {args.problem}  design_shape {design_shape}")

    # --- conditioning + (optional) real references -------------------------- #
    reference = None
    if args.smoke:
        import torch as th

        n_conds = len(problem.conditions_keys)
        conditions_tensor = th.rand(args.n_samples, n_conds, device=device)
        logger.info(f"[smoke] random conditions {tuple(conditions_tensor.shape)}")
    else:
        conditions_tensor, _sampled_conditions, real_designs = _sample_conditions(
            problem, args.n_samples, device, args.seed
        )
        if args.with_reference:
            reference = real_designs

    # --- resolve + sample the novel model(s) -------------------------------- #
    novel_rows: list[tuple[str, Any]] = []
    if args.smoke:
        if args.candidate is None:
            raise SystemExit("--smoke requires --candidate")
        latent_dim = args.latent_dim or 64
        module, model, contract = _smoke_build(
            args.candidate, latent_dim, problem_id=args.problem, device=device
        )
        routed = route_conditions(conditions_tensor, contract.conditioning_layout)
        novel_rows.append(
            (
                args.label,
                sample_designs(
                    module,
                    model,
                    routed,
                    n_samples=args.n_samples,
                    latent_dim=latent_dim,
                    design_shape=design_shape,
                    device=device,
                ),
            )
        )
    elif args.checkpoint is not None:
        if args.latent_dim is None:
            raise SystemExit("--checkpoint needs --latent-dim (from the run config)")
        ckpt = load_local_checkpoint(args.checkpoint, device)
        module, model, contract = _resolve_model(
            args, ckpt, args.latent_dim, project=args.wandb_project, device=device
        )
        routed = route_conditions(conditions_tensor, contract.conditioning_layout)
        novel_rows.append(
            (
                args.label,
                sample_designs(
                    module,
                    model,
                    routed,
                    n_samples=args.n_samples,
                    latent_dim=args.latent_dim,
                    design_shape=design_shape,
                    device=device,
                ),
            )
        )
    else:
        if not args.wandb_project:
            raise SystemExit("need --wandb-project (or --checkpoint / --smoke)")
        specs = [(args.label, args.wandb_project)]
        for spec in args.extra_model:  # "LABEL=PROJECT" -> an extra novel-model row
            label, _, proj = spec.partition("=")
            if not proj:
                raise SystemExit(f"--extra-model must be 'LABEL=PROJECT', got {spec!r}")
            specs.append((label, proj))
        for label, proj in specs:
            novel_rows.append(
                (
                    label,
                    _novel_row(
                        args,
                        proj,
                        problem_id=args.problem,
                        conditions_tensor=conditions_tensor,
                        design_shape=design_shape,
                        device=device,
                    ),
                )
            )

    for lbl, designs in novel_rows:
        logger.info(
            f"{lbl}: {designs.shape}  range [{designs.min():.3f}, {designs.max():.3f}]"
        )

    # --- assemble rows: real, novel model(s), cGAN baseline ----------------- #
    rows: list[tuple[str, object]] = []
    if reference is not None:
        rows.append(("real (dataset)", reference))
    rows.extend(novel_rows)
    if reference is not None and not args.no_cgan:
        try:
            cgan = sample_cgan_baseline(
                problem,
                conditions_tensor,
                problem_id=args.problem,
                seed=args.seed,
                n_samples=args.n_samples,
                entity=args.wandb_entity,
                project=args.cgan_project,
                device=device,
            )
            rows.append(("cGAN baseline", cgan))
        except Exception as exc:  # baseline missing -> render without it, not fatal
            logger.warning(f"cGAN baseline unavailable ({exc}); rendering without it")

    title = None if args.no_title else f"{args.problem} T6v2 - seed {args.seed}"
    render_panel(rows, args.out, title=title, cmap=args.cmap, ncols=args.ncols)


def fetch_weave_scripts(weave_project: str) -> Path:
    """Download each trial's authored script from the cell's Weave project.

    The grid logs every ``write_training_script`` tool call with the full script
    in its ``code`` input, so the per-cell Weave project holds exactly this cell's
    authored scripts -- the faithful per-trial record the shared local dir lacks.
    """
    import tempfile

    import weave

    logger.info(f"fetching authored scripts from Weave: {weave_project}")
    wc = weave.init(weave_project)
    out = Path(tempfile.mkdtemp(prefix="weave_scripts_"))
    n = 0
    for call in wc.get_calls(limit=2000):
        if "write_training_script" not in str(getattr(call, "op_name", "") or ""):
            continue
        code = (call.inputs or {}).get("code")
        if code:
            (out / f"weave_{n:03d}.py").write_text(str(code))
            n += 1
    logger.info(f"  wrote {n} candidate scripts from Weave to {out}")
    return out


def _weave_project(args, project: str | None) -> str | None:
    """Explicit --weave-project, else derive it from the wandb ``project``.

    Weave traces mirror the wandb project with the ``engiai-grid`` prefix
    (wandb ``engiopt-grid-...`` -> weave ``engiai-grid-...``).
    """
    if args.weave_project:
        return args.weave_project
    if project and args.wandb_entity:
        return f"{args.wandb_entity}/{project.replace('engiopt-grid', 'engiai-grid')}"
    return None


def _resolve_model(args, ckpt, latent_dim: int, *, project, device):
    """Pick the authored class: --candidate, else auto-match over Weave then local.

    The local scripts dir is a partial accumulator that often lacks a given
    trial's exact script, so we try the cell's Weave project first (a faithful
    per-trial record) and fall back to the local dir.
    """
    if args.candidate is not None:
        return build_from_candidate(
            args.candidate, ckpt, latent_dim, problem_id=args.problem, device=device
        )
    sources = []
    weave_project = None if args.no_weave else _weave_project(args, project)
    if weave_project:
        sources.append(("Weave", fetch_weave_scripts(weave_project)))
    sources.append(("local dir", args.scripts_dir))
    last: SystemExit | None = None
    for label, scripts_dir in sources:
        try:
            result = auto_match_candidate(
                scripts_dir, ckpt, latent_dim, problem_id=args.problem, device=device
            )
        except SystemExit as exc:  # no strict-load match in this source
            last = exc
            logger.warning(f"no strict-load match in {label}")
        else:
            logger.info(f"resolved authored class via {label}")
            _candidate, module, model, contract = result
            return module, model, contract
    raise last if last is not None else SystemExit("no candidate source available")


def _novel_row(  # noqa: PLR0913
    args, project: str, *, problem_id, conditions_tensor, design_shape, device
):
    """Download + resolve + sample one novel model's designs (one comparison row)."""
    from benchmarks.shared.functional_adapter import route_conditions
    from src.tools.functional_eval import sample_designs

    suffixes = (args.artifact_suffix,) if args.artifact_suffix else _SUFFIXES
    ckpt, latent_dim, suffix = download_checkpoint(
        entity=args.wandb_entity,
        project=project,
        problem_id=problem_id,
        algorithm=args.algorithm,
        seed=args.seed,
        device=device,
        suffixes=suffixes,
    )
    if latent_dim is None:
        latent_dim = args.latent_dim
        if latent_dim is None:
            raise SystemExit("run config had no latent_dim; pass --latent-dim")
    logger.info(f"[{project}] checkpoint suffix={suffix}  latent_dim={latent_dim}")
    module, model, contract = _resolve_model(
        args, ckpt, latent_dim, project=project, device=device
    )
    routed = route_conditions(conditions_tensor, contract.conditioning_layout)
    return sample_designs(
        module,
        model,
        routed,
        n_samples=args.n_samples,
        latent_dim=latent_dim,
        design_shape=design_shape,
        device=device,
    )


def _smoke_build(candidate: Path, latent_dim: int, *, problem_id: str, device):
    """Build a candidate's class with RANDOM weights (no checkpoint) for a dry run."""
    from benchmarks.shared.algorithm_contracts import resolve_algorithm_contract
    from benchmarks.shared.contract_validator import _import_candidate
    from benchmarks.shared.functional_adapter import build_model_from_contract
    from benchmarks.shared.problem_contracts import PROBLEM_MANIFEST

    contract = resolve_algorithm_contract(
        candidate.read_text(), algorithm="cgan_cnn_2d"
    )
    if contract is None:
        raise SystemExit(f"{candidate.name}: no resolvable CONTRACT")
    module = _import_candidate(candidate)
    cls_name = contract.class_names[contract.primary_model_type]
    model_cls = getattr(module, cls_name)
    model = build_model_from_contract(
        model_cls,
        latent_dim=latent_dim,
        problem=PROBLEM_MANIFEST[problem_id],
        contract=contract,
    )
    model.eval().to(device)
    return module, model, contract


if __name__ == "__main__":
    configure_cli_logging()
    main()
