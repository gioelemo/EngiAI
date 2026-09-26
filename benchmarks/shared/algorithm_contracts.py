"""Algorithm contracts for engiopt training algorithms.

A single source of truth for the cross-file API conventions every engiopt
training algorithm shares (audited against the installed engiopt package):

  * Directory layout: ``engiopt/generators/<algo>/<algo>.py`` (training
    script) + ``engiopt/generators/<algo>/adapter.py`` (its ``Generator``
    subclass, registered in ``BUILTIN_GENERATORS``). Before EngiOpt PR #75 it
    was ``engiopt/<algo>/<algo>.py`` + ``engiopt/<algo>/evaluate_<algo>.py``.
  * ``Args`` dataclass with universal fields ``problem_id``, ``algo``,
    ``track``, ``wandb_project``, ``wandb_entity``, ``seed``, ``save_model``,
    ``n_epochs``, ``batch_size``.
  * CLI: ``python engiopt/generators/<algo>/<algo>.py --problem-id <P> --track
    --save-model --n-epochs <N> --seed <S>``.
  * Checkpoint: ``th.save(<dict>, "<model_type>.pth")``; the adapter declares
    the file names (``checkpoint_files``) and the state_dict key
    (``primary_state_key``).
  * Wandb artifact: ``f"{args.problem_id}_{args.algo}_<model_type>"``,
    logged with alias ``f"seed_{args.seed}"``. Since PR #75 engiopt's own
    scripts publish to HuggingFace and log no artifact; EngiAI's templates
    (``benchmarks/problems/*/templates/``) still do, and the harness resolves
    it -- ``functional_eval`` directly, ``evaluate_model`` by staging it as a
    local package for ``python -m engiopt.evaluate``.

This module captures that contract per-algorithm in :class:`AlgorithmContract`.
Each contract is built by :func:`contract_from_generator` from what engiopt's
adapter declares; ``_FAMILY`` supplies the validator family, and a small
:data:`OVERRIDES` table pins what the declaration can't (e.g.
``diffusion_2d_cond``'s adapter imports ``DiffusionSampler``, but the class it
checkpoints is diffusers' ``UNet2DConditionModel``).

Extensibility
=============
A generator EngiOpt adds to ``BUILTIN_GENERATORS`` is picked up once the
engiopt pin is bumped, but it only enters :data:`ALGORITHM_MANIFEST` with a
``_FAMILY`` row (and a ``family_handlers`` branch for that family); until then
it is logged and skipped, as ``cgan_bezier`` is. The other manual step is the
*pedagogical* one (choosing which structural regions of the new algorithm's
source to blank for each tier), which lives elsewhere.
"""

from __future__ import annotations

import importlib
import inspect
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from benchmarks.shared.agent_contract import (
    CONDITIONING_LAYOUTS,
    AgentContract,
    try_parse_agent_contract,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Family registry
# ---------------------------------------------------------------------------
# The set of architecture families each algorithm contract belongs to. Each
# family gets its own validator/forward-pass handler in ``family_handlers``.
# Listed in order of expected prevalence in engiopt.
FAMILIES: frozenset[str] = frozenset(
    {
        "cgan",  # conditional GANs (Generator + Discriminator, conditional)
        "gan",  # unconditional GANs (Generator + Discriminator, no conditions)
        "diffusion",  # denoising diffusion models (UNet-style)
        "vqgan",  # VQ-GAN family (encoder + codebook + decoder + transformer)
        "vae",  # variational autoencoders
        "pixelcnn",  # autoregressive PixelCNN family
        "surrogate",  # regression surrogates (not generative)
    }
)


# ---------------------------------------------------------------------------
# AlgorithmContract
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AlgorithmContract:
    """The cross-file API contract for one engiopt algorithm.

    These fields fully describe each algorithm in a form
    :mod:`contract_validator` can consume:

    Attributes:
        algo: Algorithm directory name (matches
            ``Args.algo = basename(__file__)`` in every engiopt training
            script).
        family: Architecture family (one of :data:`FAMILIES`). Drives the
            family-specific forward-pass check.
        model_types: Tuple of ``model_type`` strings the algorithm saves --
            for registry contracts, the stems of engiopt's declared
            ``checkpoint_files``: ``("generator",)`` for cGAN/GAN,
            ``("model",)`` for diffusion, ``("vqgan", "transformer")`` for
            VQGAN. Order matters: it is preserved when iterating.
        class_names: Mapping from each ``model_type`` to the Python class name
            in the algorithm's training file. For most algorithms this is the
            ``model_type`` with its first letter capitalised (``generator`` ->
            ``Generator``), but some (e.g. diffusion's ``model`` ->
            ``UNet2DConditionModel``) need an explicit mapping via
            :data:`OVERRIDES`.
        primary_model_type: The ``model_type`` whose wandb artifact is fetched
            by ``evaluate_model`` to compute ``model_quality``. For GAN-family
            algos this is ``"generator"``; for diffusion ``"model"``; for
            VQGAN typically ``"vqgan"``.
        primary_checkpoint_key: The dict key the primary model's
            ``state_dict`` lives under inside the saved ``ckpt`` dict
            (``th.save({<key>: model.state_dict(), ...}, "<file>.pth")``).
            Defaults to ``None`` -- in which case the validator's
            contract-3 check uses ``primary_model_type`` (the common
            case, where the checkpoint's file stem and the state_dict
            key are the same string). Registry contracts always set it,
            from engiopt's declared ``primary_state_key`` -- which is how
            ``cgan_cnn_3d`` gets ``"generator"`` although its checkpoint
            file is ``generator_3d.pth``.

    Use :meth:`artifact_name`, :meth:`checkpoint_filename`, and
    :meth:`effective_primary_checkpoint_key` to derive the canonical
    paths/names rather than hard-coding the format strings.
    """

    algo: str
    family: str
    model_types: tuple[str, ...]
    class_names: Mapping[str, str]
    primary_model_type: str
    primary_checkpoint_key: str | None = None
    # T6 v2: True for an agent-DECLARED contract (built from a candidate's
    # ``CONTRACT`` via :func:`agent_algorithm_contract`), which bypasses the
    # FAMILIES gate below -- the family is the agent's own name, not a registered
    # engiopt family.
    agent_declared: bool = False
    # T6 v2: the exact checkpoint filename the agent's training saved, when it
    # diverges from the default ``<model_type>.pth``.
    checkpoint_filename_override: str | None = None
    # T6 v2: how the eval routes the raw ``(B, n_conds)`` conditions tensor before
    # handing it to the agent's ``sample()`` (one of :data:`CONDITIONING_LAYOUTS`).
    # Defaults to ``"spatial_4d"`` -- the ``(B, n_conds, 1, 1)`` cGAN layout the
    # canonical / v1 path has always used, so registered contracts are unchanged.
    conditioning_layout: str = "spatial_4d"

    def __post_init__(self) -> None:
        if self.conditioning_layout not in CONDITIONING_LAYOUTS:
            msg = (
                f"AlgorithmContract for {self.algo!r}: conditioning_layout "
                f"{self.conditioning_layout!r} is not one of "
                f"{sorted(CONDITIONING_LAYOUTS)}."
            )
            raise ValueError(msg)
        if not self.agent_declared and self.family not in FAMILIES:
            msg = (
                f"AlgorithmContract for {self.algo!r}: family {self.family!r} "
                f"is not in FAMILIES {sorted(FAMILIES)}."
            )
            raise ValueError(msg)
        if not self.model_types:
            msg = f"AlgorithmContract for {self.algo!r}: model_types is empty."
            raise ValueError(msg)
        if set(self.class_names) != set(self.model_types):
            missing = set(self.model_types) - set(self.class_names)
            extra = set(self.class_names) - set(self.model_types)
            msg = (
                f"AlgorithmContract for {self.algo!r}: class_names keys must "
                f"equal model_types. Missing keys: {sorted(missing)}, extra: "
                f"{sorted(extra)}."
            )
            raise ValueError(msg)
        if self.primary_model_type not in self.model_types:
            msg = (
                f"AlgorithmContract for {self.algo!r}: primary_model_type "
                f"{self.primary_model_type!r} is not in model_types "
                f"{self.model_types}."
            )
            raise ValueError(msg)
        # Freeze class_names to a read-only mapping so contracts are
        # genuinely immutable.
        object.__setattr__(
            self, "class_names", MappingProxyType(dict(self.class_names))
        )

    @property
    def effective_primary_checkpoint_key(self) -> str:
        """The dict key the validator's contract-3 check should look for.

        Returns :attr:`primary_checkpoint_key` when set, otherwise
        falls back to :attr:`primary_model_type`. Use this everywhere
        the validator inspects ``ckpt[<key>]`` so a contract built without
        an explicit key (where the file stem and dict key coincide) still
        resolves.
        """
        if self.primary_checkpoint_key is not None:
            return self.primary_checkpoint_key
        return self.primary_model_type

    def artifact_name(self, problem_id: str, model_type: str) -> str:
        """Return the wandb artifact name for ``(problem_id, model_type)``.

        Format: ``{problem_id}_{algo}_{model_type}`` -- the convention EngiAI's
        training templates use in ``wandb.Artifact(f"...")``, as every engiopt
        training script did before EngiOpt PR #75.
        """
        if model_type not in self.model_types:
            msg = (
                f"Unknown model_type {model_type!r} for {self.algo!r}; "
                f"expected one of {self.model_types}."
            )
            raise ValueError(msg)
        return f"{problem_id}_{self.algo}_{model_type}"

    def checkpoint_filename(self, model_type: str) -> str:
        """Return the ``.pth`` filename each ``model_type`` is saved to.

        Format: ``<model_type>.pth`` -- e.g. ``generator.pth``,
        ``discriminator.pth``, ``model.pth``.
        """
        if model_type not in self.model_types:
            msg = (
                f"Unknown model_type {model_type!r} for {self.algo!r}; "
                f"expected one of {self.model_types}."
            )
            raise ValueError(msg)
        if self.checkpoint_filename_override is not None:
            return self.checkpoint_filename_override
        return f"{model_type}.pth"


def agent_algorithm_contract(agent: AgentContract, *, algo: str) -> AlgorithmContract:
    """Build an ad-hoc :class:`AlgorithmContract` from an agent-declared contract.

    T6 v2: the agent declares a single primary model -- ``artifact_suffix`` is the
    ``<type>`` in the ``{problem}_{algo}_<type>`` artifact name, ``model_class`` the
    class to load, ``checkpoint_key`` the state_dict key, ``checkpoint_filename`` the
    file inside the artifact. ``algo`` is the canonical algorithm id the run was
    launched with (still ``cgan_cnn_2d`` for the T6 filename convention), which the
    artifact name is keyed on. ``agent_declared=True`` bypasses the FAMILIES gate so
    the agent's own ``family`` name is accepted.
    """
    suffix = agent.artifact_suffix
    return AlgorithmContract(
        algo=algo,
        family=agent.family,
        model_types=(suffix,),
        class_names={suffix: agent.model_class},
        primary_model_type=suffix,
        primary_checkpoint_key=agent.checkpoint_key,
        agent_declared=True,
        checkpoint_filename_override=agent.checkpoint_filename,
        conditioning_layout=agent.conditioning_layout,
    )


def resolve_algorithm_contract(
    source: str, *, algorithm: str
) -> AlgorithmContract | None:
    """Resolve the contract for a candidate from its SOURCE text.

    A candidate that declares a top-level ``CONTRACT`` (T6 v2) drives an ad-hoc,
    agent-declared contract -- taking precedence over the registry, so a v2 candidate
    named after a canonical algo still uses its own declared interface. Otherwise the
    registered contract for ``algorithm``, or ``None`` when neither exists. Raises
    :class:`~benchmarks.shared.agent_contract.AgentContractError` on a
    present-but-malformed ``CONTRACT``.

    The single resolver shared by the eval path (``functional_eval``) and the validate
    path (``training_code_gen`` / ``contract_validator``), so the two never disagree
    about which interface a candidate declares -- a candidate that validates is
    exercised through exactly the contract it is later scored against.
    """
    agent = try_parse_agent_contract(source)
    if agent is not None:
        return agent_algorithm_contract(agent, algo=algorithm)
    return ALGORITHM_MANIFEST.get(algorithm)


# ---------------------------------------------------------------------------
# Legacy introspection
# ---------------------------------------------------------------------------
# The pre-EngiOpt-PR-#75 source-scraping heuristics. Nothing calls them any more
# -- ALGORITHM_MANIFEST is built by contract_from_generator below -- and the
# evaluate_<algo>.py files they read no longer exist upstream.

# Captures ``wandb.Artifact(f"{args.problem_id}_{args.algo}_<model_type>", ...)``.
# ``\w+`` covers ``generator``, ``discriminator``, ``model``, ``models``,
# ``generator_3d`` (cgan_cnn_3d uses the suffixed form), etc.
_ARTIFACT_RE = re.compile(
    r"""wandb\.Artifact\(\s*
        f["']\{args\.problem_id\}_\{args\.algo\}_(\w+)["']""",
    re.VERBOSE,
)

# Captures CamelCase class names from ``from engiopt.<algo>.<algo> import X, Y``.
# Scoped to a single line (``[^\S\n]`` = whitespace excluding newlines) so the
# capture group doesn't accidentally absorb the start of the next import line.
_EVAL_IMPORT_RE = re.compile(
    r"^[^\S\n]*from[^\S\n]+engiopt\.\w+\.\w+[^\S\n]+import[^\S\n]+([\w,\s]+?)[^\S\n]*$",
    re.MULTILINE,
)

# Captures top-level ``class Name(<bases>):`` definitions where one of the
# bases ends in ``Module`` (covers ``nn.Module`` and aliases).
_TOPLEVEL_MODULE_CLASS_RE = re.compile(
    r"^class\s+([A-Z]\w*)\s*\([^)]*Module\b", re.MULTILINE
)


@dataclass(frozen=True)
class ContractOverride:
    """Per-algorithm overrides for fields engiopt's declaration doesn't settle.

    ``None`` means "keep the value built from engiopt's declaration." Of the
    supplied fields, :func:`contract_from_generator` applies ``class_names``,
    ``primary_model_type`` (together with ``primary_checkpoint_key``) and
    ``conditioning_layout``; ``family`` comes from ``_FAMILY`` and
    ``model_types`` from ``checkpoint_files``, so those two are not read. Keep
    entries minimal.
    """

    family: str | None = None
    model_types: tuple[str, ...] | None = None
    class_names: Mapping[str, str] | None = None
    primary_model_type: str | None = None
    primary_checkpoint_key: str | None = None
    # How the eval routes the raw ``(B, n_conds)`` conditions before the agent's
    # ``sample()``/forward -- one of :data:`CONDITIONING_LAYOUTS`. Needed for
    # algorithms whose model wants a non-cGAN layout (e.g. the diffusion UNet's
    # cross-attention takes ``seq_3d`` = ``(B, 1, n_conds)``); engiopt doesn't
    # declare it. ``None`` keeps the AlgorithmContract default (spatial_4d).
    conditioning_layout: str | None = None
    # Reason this override is needed -- shown in errors and in the manifest
    # report. Helps future maintainers know whether the override is still
    # required or whether engiopt has since cleaned the algorithm up.
    reason: str = ""


# Manual overrides for the (small) set of engiopt algorithms where engiopt's
# declared facts alone produce incomplete or wrong contracts. Keep this dict short.
OVERRIDES: dict[str, ContractOverride] = {
    # The adapter imports `DiffusionSampler` from the training module (no string
    # overlap with model_type `model`). The trained model is
    # ``UNet2DConditionModel`` imported from the ``diffusers`` library, not
    # engiopt's own ``DiffusionSampler`` (which is a noise-schedule utility,
    # not an ``nn.Module``). Deriving the class from the adapter lands on
    # ``DiffusionSampler``, the wrong target -- the checkpoint + state_dict
    # belong to UNet2DConditionModel. Override accordingly.
    "diffusion_2d_cond": ContractOverride(
        family="diffusion",
        class_names={"model": "UNet2DConditionModel"},
        conditioning_layout="seq_3d",
        reason=(
            "trained model is UNet2DConditionModel imported from "
            "diffusers; DiffusionSampler is a noise-schedule utility, "
            "not the model that's checkpointed. seq_3d routes conditions as "
            "(B, 1, n_conds) for the UNet's encoder_hidden_states "
            "cross-attention (the cGAN default spatial_4d would mis-shape it)."
        ),
    ),
    # Model is `Unet1D` imported from the external denoising_diffusion_pytorch
    # library, not a class defined in engiopt's own file. The contract
    # validator's family handler will need to accept imported model classes.
    "diffusion_1d": ContractOverride(
        family="diffusion",
        class_names={"model": "Unet1D"},
        reason="model class 'Unet1D' is imported from denoising_diffusion_pytorch.",
    ),
    # Single bundled checkpoint (``multiview_3d_vaegan.pth``) carrying all 3
    # networks (encoder, generator, discriminator). VAE family handler will
    # need to acknowledge the bundle.
    "cgan_vae": ContractOverride(
        family="vae",
        class_names={"models": "Generator3D"},  # primary model the adapter imports
        primary_checkpoint_key="generator",
        reason=(
            "all 3 nets are bundled into one checkpoint, and inside it the "
            "primary model (Generator3D) is saved under the state_dict key "
            "'generator' -- so the file name and the dict key diverge, the same "
            "pattern as cgan_cnn_3d. The file is named by engiopt "
            "(multiview_3d_vaegan.pth); the old 'models' guess here was simply "
            "wrong, so only the class name and the dict key are pinned now."
        ),
    ),
    # PixelCNN++ class doesn't share a substring with "model" by enough to
    # disambiguate. Set explicitly.
    "pixel_cnn_pp_2d": ContractOverride(
        family="pixelcnn",
        class_names={"model": "PixelCNNpp"},
        reason="class 'PixelCNNpp' doesn't substring-match model_type 'model'.",
    ),
    # Model types suffixed with ``_3d``; ``"generator_3d".capitalize()`` is
    # ``"Generator_3d"`` (not ``"Generator3D"``), so the capitalize heuristic
    # misses. Make the mapping explicit.
    "cgan_cnn_3d": ContractOverride(
        family="cgan",
        class_names={
            "generator_3d": "Generator3D",
            "discriminator_3d": "Discriminator3D",
        },
        primary_model_type="generator_3d",
        # cgan_cnn_3d's training file (``cgan_cnn_3d.py`` ~line 673) saves
        # under ``ckpt_gen["generator"]`` -- without the ``_3d`` suffix --
        # into ``generator_3d.pth`` (and, before EngiOpt PR #75, logged the
        # wandb artifact as ``..._generator_3d``). So the state_dict key
        # inside the ckpt dict diverges from the file stem that drives
        # ``primary_model_type``. Pin it explicitly so contract 3 looks for
        # the right key: an override that sets ``primary_model_type`` also
        # supplies the key (see :func:`contract_from_generator`).
        primary_checkpoint_key="generator",
        reason=(
            "``_3d`` suffix breaks the capitalize-match to ``Generator3D``; "
            'state_dict key is ``"generator"`` while the wandb artifact '
            "suffix is ``_generator_3d``."
        ),
    ),
    # ``cvqgan`` and ``vqgan`` both instantiate the ``VQGAN`` class (the
    # conditional version with a different config). ``discriminator`` is
    # imported from ``engiopt.generators.vqgan.utils`` (not a top-level class
    # in ``vqgan.py``), so introspection couldn't find it. ``vqgan`` substring
    # also multi-matches (``VQGAN`` and ``VQGANTransformer``) -- must be
    # explicit. engiopt's adapter declares only ``vqgan.pth`` and
    # ``transformer.pth``, so the ``cvqgan`` / ``discriminator`` entries
    # currently reach no contract.
    "vqgan": ContractOverride(
        # engiopt declares primary_state_key="transformer": the transformer is
        # what its evaluator loads to generate. Ours means something different --
        # the class a candidate must expose and that the validator CONSTRUCTS for
        # its forward-pass check -- and VQGANTransformer is not constructible from
        # the family's standard kwargs (it takes no `device`). VQGAN is the entry
        # point, so the local meaning is pinned here rather than following the
        # declaration into a TypeError.
        primary_model_type="vqgan",
        primary_checkpoint_key="vqgan",
        family="vqgan",
        class_names={
            "cvqgan": "VQGAN",
            "vqgan": "VQGAN",
            "discriminator": "Discriminator",
            "transformer": "VQGANTransformer",
        },
        reason=(
            "engiopt's primary_state_key is the transformer, which it loads to "
            "generate; ours is the class the validator constructs, and "
            "VQGANTransformer takes no `device`. cvqgan/vqgan share the VQGAN "
            "class; Discriminator is imported from vqgan.utils."
        ),
    ),
}


def _read_text(path: Path) -> str:
    """Best-effort read; empty string if missing or unreadable."""
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def _discover_model_types(training_source: str) -> tuple[str, ...]:
    """Pull ``model_type`` strings out of ``wandb.Artifact(...)`` calls.

    Deduplicates and preserves first-seen order so the result is
    deterministic across runs and reproducible across machines.
    """
    seen: list[str] = []
    for match in _ARTIFACT_RE.finditer(training_source):
        mt = match.group(1)
        if mt not in seen:
            seen.append(mt)
    return tuple(seen)


def _discover_candidate_classes(training_source: str, eval_source: str) -> list[str]:
    """Candidate model class names from BOTH the eval imports and the training
    file's top-level ``class X(nn.Module):`` definitions.

    The (pre-EngiOpt-PR-#75) eval companion's ``from engiopt... import`` line
    was the highest-signal source (it named exactly the classes the eval
    companion needed), but some algos (cgan_bezier, diffusion_1d) didn't
    import their model classes there. The top-level class scan is the fallback.
    """
    candidates: list[str] = []
    for match in _EVAL_IMPORT_RE.finditer(eval_source):
        for raw in match.group(1).split(","):
            name = raw.strip()
            if name and name[0].isupper() and name not in candidates:
                candidates.append(name)
    for match in _TOPLEVEL_MODULE_CLASS_RE.finditer(training_source):
        name = match.group(1)
        if name not in candidates:
            candidates.append(name)
    return candidates


def _match_class_for_model_type(model_type: str, candidates: list[str]) -> str | None:
    """Map ``model_type`` to one of ``candidates`` via two heuristics.

    1. **Capitalised** (first letter upper, rest lower, via ``str.capitalize``):
       ``generator`` -> ``Generator``. Note this is *not* ``str.title``, so
       underscore-suffixed types like ``generator_3d`` produce
       ``Generator_3d`` (not ``Generator_3D``) -- those need OVERRIDES.
    2. **Unique case-insensitive substring**: ``vqgan`` matches ``VQGAN`` and
       ``VQGANTransformer`` -- only accept if there's EXACTLY one such
       candidate (multi-match means we can't choose safely).

    Returns ``None`` if neither resolves -- the caller must fill in via
    :data:`OVERRIDES`.
    """
    capitalised = model_type.capitalize()
    if capitalised in candidates:
        return capitalised
    lower_mt = model_type.lower()
    matches = [c for c in candidates if lower_mt in c.lower()]
    if len(matches) == 1:
        return matches[0]
    return None


def _infer_family(model_types: tuple[str, ...], algo: str) -> str | None:
    """Best-effort family inference from model_types + algo name.

    Returns ``None`` if undeterminable -- the caller must override.
    """
    # GAN/cGAN: both generator and discriminator (with or without the _3d
    # suffix that cgan_cnn_3d uses).
    has_gen = any(
        mt == "generator" or mt.startswith("generator_") for mt in model_types
    )
    has_disc = any(
        mt == "discriminator" or mt.startswith("discriminator_") for mt in model_types
    )
    if has_gen and has_disc:
        return "cgan" if algo.startswith("cgan") else "gan"
    if "vqgan" in model_types or "cvqgan" in model_types:
        return "vqgan"
    if algo.startswith("diffusion") and model_types == ("model",):
        return "diffusion"
    if algo.startswith("pixel"):
        return "pixelcnn"
    if "surrogate" in algo:
        return "surrogate"
    return None


def _pick_primary(model_types: tuple[str, ...]) -> str:
    """Choose the model_type whose artifact ``evaluate_model`` downloads.

    Preference: ``generator`` > ``model`` > ``vqgan`` > first listed.
    """
    for preferred in ("generator", "model", "vqgan"):
        if preferred in model_types:
            return preferred
    # Some algos suffix the type (e.g. ``generator_3d``) -- pick the first
    # one starting with ``generator``.
    for mt in model_types:
        if mt.startswith("generator"):
            return mt
    return model_types[0]


def introspect_engiopt_algorithm(algo_dir: Path) -> AlgorithmContract:
    """Derive an :class:`AlgorithmContract` from an engiopt algorithm directory.

    Reads ``<algo_dir>/<algo>.py`` (the training script) and
    ``<algo_dir>/evaluate_<algo>.py`` (the eval companion). Algorithms whose
    contract can't be fully derived from those two files need a matching
    :data:`OVERRIDES` entry. Legacy: EngiOpt PR #75 deleted the eval
    companions and dropped ``wandb.Artifact`` from the training scripts, so
    on a current engiopt directory this raises; nothing calls it --
    :func:`contract_from_generator` builds the manifest instead.

    Raises:
        ValueError: if no ``wandb.Artifact`` calls are found (the algorithm
            doesn't follow the engiopt convention), if the family can't be
            inferred AND there's no override, or if class_names can't be
            resolved for every model_type.
    """
    algo = algo_dir.name
    training_source = _read_text(algo_dir / f"{algo}.py")
    eval_source = _read_text(algo_dir / f"evaluate_{algo}.py")

    override = OVERRIDES.get(algo)

    # 1. model_types
    model_types = (
        override.model_types
        if override is not None and override.model_types is not None
        else _discover_model_types(training_source)
    )
    if not model_types:
        msg = (
            f"introspect_engiopt_algorithm({algo!r}): no "
            f'`wandb.Artifact(f"{{args.problem_id}}_{{args.algo}}_<TYPE>")` '
            f"calls found in {algo_dir / f'{algo}.py'}. The algorithm doesn't "
            f"follow the engiopt convention; add a complete OVERRIDES entry."
        )
        raise ValueError(msg)

    # 2. class_names: union of introspection + override (override wins per key)
    candidates = _discover_candidate_classes(training_source, eval_source)
    class_names: dict[str, str] = {}
    for mt in model_types:
        matched = _match_class_for_model_type(mt, candidates)
        if matched is not None:
            class_names[mt] = matched
    if override is not None and override.class_names is not None:
        class_names.update(override.class_names)

    missing = [mt for mt in model_types if mt not in class_names]
    if missing:
        msg = (
            f"introspect_engiopt_algorithm({algo!r}): could not resolve "
            f"class_names for model_types {missing}. Candidate classes from "
            f"sources: {candidates}. Add an OVERRIDES entry with class_names."
        )
        raise ValueError(msg)

    # 3. family
    family = (
        override.family
        if override is not None and override.family is not None
        else _infer_family(model_types, algo)
    )
    if family is None:
        msg = (
            f"introspect_engiopt_algorithm({algo!r}): could not infer family "
            f"(model_types={model_types}). Add an OVERRIDES entry with family."
        )
        raise ValueError(msg)

    # 4. primary_model_type
    primary_model_type = (
        override.primary_model_type
        if override is not None and override.primary_model_type is not None
        else _pick_primary(model_types)
    )

    # primary_checkpoint_key has no introspection heuristic -- the dict
    # key inside the ckpt is not reliably derivable from any single
    # regex on the training source. Default to None (which makes the
    # contract's effective_primary_checkpoint_key fall back to
    # primary_model_type) unless OVERRIDES sets it explicitly. The
    # well-behaved algorithms (the common case) need no override; the
    # divergent ones (cgan_cnn_3d) get one.
    primary_checkpoint_key = (
        override.primary_checkpoint_key if override is not None else None
    )

    # Conditioning layout is not introspectable (it depends on how the model
    # consumes conditions); default to the cGAN/spatial layout unless overridden.
    conditioning_layout = (
        override.conditioning_layout
        if override is not None and override.conditioning_layout is not None
        else "spatial_4d"
    )

    return AlgorithmContract(
        algo=algo,
        family=family,
        model_types=model_types,
        class_names=class_names,
        primary_model_type=primary_model_type,
        primary_checkpoint_key=primary_checkpoint_key,
        conditioning_layout=conditioning_layout,
    )


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def _engiopt_generators() -> dict[str, Any]:
    """Every generator engiopt declares, as ``{algo_id: adapter class}``.

    Replaces a filesystem walk that accepted a directory only when it held both
    ``<name>/<name>.py`` and ``<name>/evaluate_<name>.py``. Since EngiOpt PR #75
    the models live under ``engiopt/generators/`` and the eval companions are
    gone, so that walk finds nothing -- and, being a heuristic over someone
    else's source tree, it would have gone on finding nothing quietly.

    ``BUILTIN_GENERATORS`` is upstream's own registry, populated the same way
    ``engibench``'s ``BUILTIN_PROBLEMS`` is. Reading it means a generator added
    upstream shows up here with no change on our side.
    """
    try:
        from engiopt.utils.all_generators import (  # noqa: PLC0415  (heavy import)
            BUILTIN_GENERATORS,
        )
    except ImportError:
        logger.warning(
            "engiopt is not installed; ALGORITHM_MANIFEST will be empty. "
            "Install engiopt to use the algorithm contracts."
        )
        return {}
    return dict(BUILTIN_GENERATORS)


# Architecture family per algorithm. Deliberately a table rather than a
# derivation: `family` exists only to pick a `family_handlers` branch, which is a
# validator concern with no counterpart upstream. engiopt declares `conditional`,
# which is close but not the same thing -- `cgan_vae` is conditional yet belongs
# to the `vae` branch.
#
# `cgan_bezier` is absent on purpose. It is a 14th entry in engiopt's registry
# (it had no evaluate_*.py before, so it was invisible to the old discovery), but
# `family_handlers.get_handler` still has no branch for it and raises
# NotImplementedError. Leaving it out keeps the manifest at the same 13 algorithms
# as before; add a handler and a row here together.
_FAMILY: Mapping[str, str] = MappingProxyType(
    {
        "cgan_1d": "cgan",
        "cgan_2d": "cgan",
        "cgan_cnn_2d": "cgan",
        "cgan_cnn_3d": "cgan",
        "cgan_vae": "vae",
        "diffusion_1d": "diffusion",
        "diffusion_2d_cond": "diffusion",
        "gan_1d": "gan",
        "gan_2d": "gan",
        "gan_bezier": "gan",
        "gan_cnn_2d": "gan",
        "pixel_cnn_pp_2d": "pixelcnn",
        "vqgan": "vqgan",
    }
)


def _engiopt_class_names(adapter: Any) -> dict[str, str]:
    """Map each class the adapter pulls in from its algorithm's training module.

    The adapter imports the network under an alias (``Generator as
    CGANCNN2DNet``), but ``__name__`` still carries the name the training file
    declares -- which is the name the agent's own code has to define, and so the
    one the validator and the prompts must quote. Returned keyed by real class
    name; the caller matches it onto a model type.

    This reads objects, not text. The regex it replaces scanned the deleted eval
    companion for ``from engiopt.<a>.<a> import X``.
    """
    module = importlib.import_module(adapter.__module__)
    training_module = f"engiopt.generators.{adapter.algo_id}.{adapter.algo_id}"
    return {
        obj.__name__: obj.__name__
        for obj in vars(module).values()
        if inspect.isclass(obj) and getattr(obj, "__module__", "") == training_module
    }


def contract_from_generator(adapter: Any) -> AlgorithmContract:
    """Build an :class:`AlgorithmContract` from engiopt's declared facts.

    Every field that used to be inferred is now stated by the model itself:

    ================================  ==========================================
    Contract field                    Declared source
    ================================  ==========================================
    ``algo``                          ``algo_id``
    ``model_types``                   stems of ``checkpoint_files``
    ``primary_checkpoint_key``        ``primary_state_key``
    ``checkpoint_filename_override``  ``checkpoint_files`` when it is not
                                      ``<model_type>.pth``
    ================================  ==========================================

    Two consequences worth knowing. ``model_types`` now lists only what is
    needed to *load* the model, so the discriminator half of a GAN is no longer
    tracked -- it was never fetched by an evaluation, and upstream does not
    declare it. And where our inference disagreed with upstream, upstream wins:
    ``cgan_vae`` saves ``multiview_3d_vaegan.pth`` rather than the guessed
    ``models.pth``, and ``vqgan``'s primary state key is ``transformer``, not
    ``vqgan``.
    """
    files: tuple[str, ...] = tuple(adapter.checkpoint_files)
    if not files:
        msg = f"{adapter.algo_id!r} declares no checkpoint_files."
        raise ValueError(msg)

    model_types = tuple(Path(name).stem for name in files)
    state_key = adapter.primary_state_key
    # Prefer the file whose stem matches the state key (the common case); fall
    # back to the first declared file, which is the one `build` loads.
    primary = state_key if state_key in model_types else model_types[0]
    primary_file = files[model_types.index(primary)]

    algo = adapter.algo_id
    family = _FAMILY.get(algo)
    if family is None:
        msg = (
            f"{algo!r} has no _FAMILY entry, so family_handlers cannot dispatch "
            f"for it. Add a row (and a handler) to support it."
        )
        raise ValueError(msg)

    override = OVERRIDES.get(algo)
    class_names = _class_names_for(model_types, adapter, override)

    # Structural facts come from the model's own declaration, EXCEPT where an
    # override deliberately states otherwise. The two can legitimately disagree
    # about "primary" because they mean different things by it: engiopt's
    # `primary_state_key` says which weights matter for LOADING, while ours says
    # which class a candidate must expose and which the validator constructs for
    # its forward-pass check. vqgan is the case -- upstream's primary is the
    # transformer, but VQGAN is the constructible entry point.
    if override is not None and override.primary_model_type is not None:
        if override.primary_model_type not in model_types:
            msg = (
                f"{algo!r}: override sets primary_model_type "
                f"{override.primary_model_type!r}, which engiopt does not declare "
                f"among {model_types}."
            )
            raise ValueError(msg)
        if override.primary_model_type != primary:
            logger.debug(
                "%s: using the override's primary %r over engiopt's %r.",
                algo,
                override.primary_model_type,
                primary,
            )
        primary = override.primary_model_type
        primary_file = files[model_types.index(primary)]
        state_key = override.primary_checkpoint_key or primary

    return AlgorithmContract(
        algo=algo,
        family=family,
        model_types=model_types,
        class_names=class_names,
        primary_model_type=primary,
        primary_checkpoint_key=state_key,
        checkpoint_filename_override=(
            primary_file if primary_file != f"{primary}.pth" else None
        ),
        conditioning_layout=(
            override.conditioning_layout
            if override is not None and override.conditioning_layout is not None
            else "spatial_4d"
        ),
    )


def _class_names_for(
    model_types: tuple[str, ...],
    adapter: Any,
    override: ContractOverride | None,
) -> dict[str, str]:
    """The class name the agent's candidate must expose, per model type.

    Not taken from engiopt, deliberately. This names a class in *our* template,
    which is not always engiopt's: ``diffusion_2d_cond`` checkpoints a
    ``UNet2DConditionModel`` from ``diffusers``, while the adapter imports
    ``DiffusionSampler`` -- a noise-schedule utility that is not the thing saved.
    Deriving from the adapter would quietly change what every diffusion prompt
    asks the agent to define.

    Order of preference: an explicit override, then the class the adapter imports
    from the algorithm's training module, then the capitalise convention.
    """
    declared = _engiopt_class_names(adapter)
    overridden: Mapping[str, str] = (
        override.class_names if override is not None and override.class_names else {}
    )
    # An override written against the old model-type name still applies when both
    # sides name exactly one model. `cgan_vae` is the case: engiopt declares the
    # checkpoint as `multiview_3d_vaegan.pth` where we called the bundle `models`,
    # but it is the same single network, and the class the agent must expose
    # (`Generator3D`) did not change with the filename.
    if (
        len(model_types) == 1
        and len(overridden) == 1
        and not (set(overridden) & set(model_types))
    ):
        return {model_types[0]: next(iter(overridden.values()))}

    resolved: dict[str, str] = {}
    names = sorted(declared, key=len, reverse=True)
    for model_type in model_types:
        if model_type in overridden:
            resolved[model_type] = overridden[model_type]
            continue
        resolved[model_type] = (
            _match_class(model_type, names) or model_type.capitalize()
        )
    return resolved


def _match_class(model_type: str, names: list[str]) -> str | None:
    """Pair one model type with the class the training module declares for it.

    Containment is tried both ways round. ``vqgan`` names its types after its
    classes (``transformer`` -> ``VQGANTransformer``), while ``gan_bezier`` names
    its checkpoint after the file (``bezier_generator.pth``) for a class simply
    called ``Generator`` -- so neither direction alone is enough. Longest name
    first, so ``transformer`` does not bind to ``VQGAN``.

    A single declared class settles it outright: there is nothing to choose
    between, and the capitalise fallback would invent a name
    (``Bezier_generator``) that no candidate could ever expose.
    """
    if len(names) == 1:
        return names[0]
    lowered = model_type.lower()
    for name in names:
        if lowered in name.lower() or name.lower() in lowered:
            return name
    return None


def _assign_class_names(
    algo: str, model_types: tuple[str, ...], declared: dict[str, str]
) -> dict[str, str]:
    """Pair each model type with the class the training module declares for it.

    One declared class is the unambiguous case. With several (``vqgan`` brings
    ``VQGAN`` and ``VQGANTransformer``), match case-insensitively on the model
    type, longest name first so ``transformer`` does not bind to ``VQGAN``.
    """
    names = sorted(declared, key=len, reverse=True)
    if not names:
        msg = f"{algo!r}: its adapter imports no class from the training module."
        raise ValueError(msg)

    assigned: dict[str, str] = {}
    for model_type in model_types:
        match = next((n for n in names if model_type.lower() in n.lower()), None)
        assigned[model_type] = match or names[-1]
    return assigned


def _build_manifest() -> dict[str, AlgorithmContract]:
    """Build ``{algo: AlgorithmContract}`` from engiopt's generator registry.

    A generator whose contract cannot be built is logged and skipped, so one
    broken model does not take the manifest down with it. The set that succeeds
    is the runtime answer to "which algorithms can the benchmark target?".
    """
    manifest: dict[str, AlgorithmContract] = {}
    for algo, adapter in sorted(_engiopt_generators().items()):
        try:
            manifest[algo] = contract_from_generator(adapter)
        except (ValueError, ImportError, AttributeError) as exc:
            logger.warning("Skipping engiopt generator %r: %s", algo, exc)
    return manifest


# Public manifest. Eagerly built at module import (matches the established
# pattern in problem_registry.PROBLEMS), so any contract-building failure
# surfaces at import time rather than buried inside a downstream call.
ALGORITHM_MANIFEST: dict[str, AlgorithmContract] = _build_manifest()


__all__ = [
    "ALGORITHM_MANIFEST",
    "FAMILIES",
    "OVERRIDES",
    "AlgorithmContract",
    "ContractOverride",
    "introspect_engiopt_algorithm",
]
