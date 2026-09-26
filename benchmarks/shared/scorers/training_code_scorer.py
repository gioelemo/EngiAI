"""Training-code-generation scorer for the ``training_code_*`` benchmarks.

Problem-agnostic: the per-seed baseline and the cgan reference template are
resolved from the run's ``metadata["problem_type"]`` (e.g.
``training_code_photonics2d``), so each problem grades against its OWN reference.

Six binary outcome dimensions, weighted per the
``problem_registry.PROBLEMS[<problem_type>].score_categories`` entry:

  * **model_quality**  (0.55) -- design quality, GRADED in [0, 1] against the
                                per-seed engiopt baseline MMD
                                (``clip(baseline_mmd / agent_mmd, 0, 1)``; 1.0 if
                                the agent's model matches or beats the reference).
                                Gated to 0.0 unless the full job completed
                                (stops a failed run from scoring against a stale
                                canonical artifact), ``evaluate_model`` reported
                                success with >=1 metric, and the sampler is not
                                degenerate. UNSCORABLE (``None``, taking the
                                composite with it) when no per-seed baseline is
                                committed for the run's ``(algorithm, seed)`` or the
                                eval reported no usable MMD -- see
                                ``model_quality_unscorable_reason``. It is not 1.0:
                                that made an uncalibrated model indistinguishable
                                from one matching the reference, at full weight.
  * **code_quality**   (0.15) -- ``validate_training_script``'s STATIC checks
                                passed: the 4 cross-file contracts + family +
                                forward_pass + ``sample`` (the forward check for
                                the functional / T6 tiers; absent -> not counted on
                                the canonical track). Excludes ``local_dryrun``
                                (scored separately as ``dryrun``).
  * **job_completion** (0.10) -- the *full* training run (``submit_slurm_job``
                                with a ``train_...`` SLURM file -- distinct
                                from a ``dryrun_...`` submit) reached a
                                ``monitor_job_until_complete`` result with
                                ``status == "completed"``.
  * **dryrun**         (0.10) -- the 1-epoch LOCAL dry-run inside
                                ``validate_training_script`` actually RAN and
                                passed (``checks.local_dryrun``, not a "skipped"
                                verdict); falls back to a cluster
                                ``dryrun_training_script`` result if present.
  * **syntax**         (0.05) -- ``write_training_script`` or
                                ``validate_training_script`` saw a syntax-clean
                                file.
  * **slurm_accepted** (0.05) -- ``validate_slurm_script``'s ``sbatch
                                --test-only`` accepted the SLURM file.

The composite ``training_code_score`` is the weighted sum (0.0 -- 1.0).

This scorer reads only the message log plus repo-local static data (the cgan
reference template for novelty, the committed per-seed baseline CSVs for
model_quality); no SSH, no network. Complements:

  * ``tool_use_scorer.score_tool_use`` -- sequence / efficiency vs the
    ``_CORE_WORKFLOW``.
  * ``task_completion_scorer.score_task_completion`` -- "was X called" presence.

Follow-ups documented inline: grading against a per-seed baseline *distribution*
(the committed baseline is one canonical engiopt run per seed, n=1 -- fine for a
deterministic reference, but multiple runs would let the grade absorb reference
variance); a constraint-violation (``viol``) gate on model_quality (deferred --
the baseline's own ``viol`` is high, so a hard gate would be unfair); stricter
dryrun-completion correlation by ``job_id``.
"""

from __future__ import annotations

import ast
import contextlib
import csv
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

from langchain_core.messages import ToolMessage

from benchmarks.shared.novelty import code_novelty

logger = logging.getLogger(__name__)

# Root of the per-problem benchmark packages. Both the reference template and the
# per-seed baselines live under ``<problem_type>/`` so a training_code_* problem
# grades against its OWN reference, not beams2d's. ``problem_type`` is the registry
# key / on-disk dir name (e.g. "training_code_photonics2d"), supplied per run via
# metadata["problem_type"] (the harness sets it -- see evaluate_agent).
_PROBLEMS_DIR = Path(__file__).resolve().parents[3] / "benchmarks" / "problems"

# Fallback for direct callers without a problem in metadata (e.g. unit tests); a
# real eval always carries metadata["problem_type"].
_DEFAULT_PROBLEM_TYPE = "training_code_beams2d"


def _is_safe_path_segment(value: str) -> bool:
    """True iff ``value`` is a single, safe path segment.

    Rejects empty, ``.``/``..``, and anything containing a path separator, so
    ``value`` can be interpolated into a filesystem path without escaping the
    intended directory. The one definition of "safe segment" for this module:
    ``_safe_problem_type`` and ``_baseline_mmd`` both gate on it (with their own
    fallbacks) rather than each inventing a separate notion of a safe path.
    """
    return value not in {"", ".", ".."} and Path(value).parts == (value,)


def _safe_problem_type(problem_type: str) -> str:
    """Validate ``problem_type`` is a single, safe path segment.

    ``problem_type`` names an on-disk dir under ``benchmarks/problems/`` and is
    interpolated into paths we ``read_text``. In a real run it is a registry key
    (constrained by the eval CLI ``choices``), but guard against a crafted/buggy
    value with path separators or ``..`` escaping the problems dir: fall back to the
    default with a warning rather than reading an arbitrary file.
    """
    if _is_safe_path_segment(problem_type):
        return problem_type
    logger.warning(
        "Invalid problem_type=%r (not a single path segment); falling back to %s.",
        problem_type,
        _DEFAULT_PROBLEM_TYPE,
    )
    return _DEFAULT_PROBLEM_TYPE


def _cgan_reference_template(problem_type: str) -> Path:
    """The engiopt cgan reference the T6 "open synthesis" tier must NOT reproduce.

    Structural novelty of the final candidate vs this file is a recorded diagnostic
    (``code_novelty``), NOT a gate and NOT in the composite.
    """
    problem_type = _safe_problem_type(problem_type)
    return _PROBLEMS_DIR / problem_type / "templates" / "cgan_cnn_2d" / "cgan_cnn_2d.py"


def _baseline_dir(problem_type: str) -> Path:
    """Per-seed reference-metrics dir for ``problem_type``.

    One CSV per seed (``{algorithm}_seed{seed}_metrics.csv``); model_quality is
    graded against the ``mmd`` column of the row matching THIS run's
    (algorithm, seed).
    """
    problem_type = _safe_problem_type(problem_type)
    return _PROBLEMS_DIR / problem_type / "data" / "baseline"


# Weights mirror problem_registry's score_categories for training_code_beams2d.
# Keep in sync if those change.
_WEIGHTS: dict[str, float] = {
    "model_quality": 0.55,
    "code_quality": 0.15,
    "job_completion": 0.10,
    "dryrun": 0.10,
    "syntax": 0.05,
    "slurm_accepted": 0.05,
}

# Metric keys ``evaluate_model`` reports (``_parse_eval_csv`` reads them from the
# eval CSV); same set the hpc_workflow scorer extracts so the two surfaces report
# comparable numbers.
_EVAL_METRIC_KEYS: tuple[str, ...] = ("IOG", "COG", "FOG", "MMD", "DPP", "viol")

# The validate_training_script sub-checks that define ``code_quality``: the 4
# cross-file contracts + family + forward_pass + sample. Listed EXPLICITLY (not "all
# checks except local_dryrun") so the dimension's meaning is stable -- ``syntax`` is
# its own dimension, ``local_dryrun`` is ``dryrun``, and a future check added to the
# validator won't silently change code_quality's definition.
#
# ``sample`` verifies the model's FORWARD path for the functional / T6 tiers. It is
# only present when the candidate was validated with ``require_sample=True`` (the
# functional track; agent-declared T6 v2 candidates force it on), so it is a no-op for
# a canonical T2/T3 candidate (absent -> not counted). It is load-bearing for T6 v2:
# a novel family has family + forward_pass SKIPPED (no FamilyHandler, force-passed
# ok), so ``sample`` is the ONLY member that actually exercises the forward -- without
# it a v2 candidate with a broken forward would earn code_quality on construction-only
# checks.
_CODE_QUALITY_CHECKS: tuple[str, ...] = (
    "symbol",
    "signature",
    "checkpoint",
    "artifact_name",
    "family",
    "forward_pass",
    "sample",
)


def _parse_dict(content: Any) -> dict | None:
    """Best-effort parse of a tool's serialized result into a dict.

    LangChain typically stringifies a tool's dict return as ``str(dict)`` (single
    quotes, ``True``/``False``/``None``). Some frameworks JSON-dump instead. Try
    Python literal first, then JSON; give up only if both fail.
    """
    if isinstance(content, dict):
        return content
    if not isinstance(content, str):
        content = str(content)
    with contextlib.suppress(SyntaxError, ValueError):
        result = ast.literal_eval(content)
        if isinstance(result, dict):
            return result
    with contextlib.suppress(json.JSONDecodeError, ValueError):
        result = json.loads(content)
        if isinstance(result, dict):
            return result
    return None


def _last_tool_result(messages: list, tool_name: str) -> dict:
    """Return the parsed dict from the last ToolMessage for ``tool_name``.

    Empty dict if no such message is found or its content is unparsable -- so
    callers can chain ``.get(...)`` safely.
    """
    for msg in reversed(messages):
        if getattr(msg, "name", None) != tool_name:
            continue
        parsed = _parse_dict(getattr(msg, "content", ""))
        if parsed is not None:
            return parsed
    return {}


def _iter_tool_results(messages: list, tool_name: str):
    """Yield parsed dicts for every ToolMessage of ``tool_name``, in order."""
    for msg in messages:
        if getattr(msg, "name", None) != tool_name:
            continue
        parsed = _parse_dict(getattr(msg, "content", ""))
        if parsed is not None:
            yield parsed


def _truthy(value: Any) -> bool:
    """``True`` / ``"true"`` / ``"True"`` are True; everything else is False.

    Defensive coercion: tool results sometimes serialize booleans as strings
    (e.g. ``"True"`` from a Python repr inside a JSON envelope).
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() == "true"
    return False


def _syntax_valid(messages: list) -> bool:
    """True iff ``write_training_script`` or ``validate_training_script`` saw a syntax-clean file.

    When ``validate_training_script`` ran the syntax check, its verdict is
    authoritative (validate's parse is stricter than write's quick compile, and
    if they disagree on the same file -- e.g. write logged ok but validate
    later flagged it -- we should believe validate). Only fall back to
    ``write_training_script.syntax_ok`` when validate is absent or didn't
    include a ``syntax`` sub-check.
    """
    validate = _last_tool_result(messages, "validate_training_script")
    checks = validate.get("checks")
    if isinstance(checks, dict):
        syntax_check = checks.get("syntax")
        if isinstance(syntax_check, dict):
            return _truthy(syntax_check.get("ok"))
    write = _last_tool_result(messages, "write_training_script")
    return _truthy(write.get("syntax_ok"))


def _code_quality_passed(messages: list) -> bool:
    """True iff the static structural checks passed: the 4 cross-file contracts
    (symbol, signature, checkpoint, artifact_name) + ``family`` + ``forward_pass`` +
    ``sample`` (present only on the functional / T6 track; see _CODE_QUALITY_CHECKS).

    Scored from the explicit ``_CODE_QUALITY_CHECKS`` set, NOT "every check except
    local_dryrun": ``syntax`` is its own dimension and ``local_dryrun`` is
    ``dryrun``, so a candidate whose contracts/family/forward are sound earns
    code_quality regardless of whether the run then crashed -- and a future check
    added to the validator won't silently change this dimension. Falls back to the
    tool's overall ``success`` only when none of the intended checks are present
    (e.g. validation short-circuited before running them).
    """
    validate = _last_tool_result(messages, "validate_training_script")
    checks = validate.get("checks")
    if isinstance(checks, dict):
        present = [
            checks[name]
            for name in _CODE_QUALITY_CHECKS
            if isinstance(checks.get(name), dict)
        ]
        if present:
            return all(_truthy(c.get("ok")) for c in present)
    return _truthy(validate.get("success"))


def _slurm_accepted(messages: list) -> bool:
    """True iff ``validate_slurm_script``'s ``sbatch --test-only`` accepted."""
    return _truthy(_last_tool_result(messages, "validate_slurm_script").get("success"))


def _dryrun_passed(messages: list) -> bool:
    """True iff the 1-epoch LOCAL dry-run actually RAN and passed.

    The local dry-run lives inside ``validate_training_script``
    (``run_local_dryrun=True``) as ``checks.local_dryrun``: it runs the candidate
    as a subprocess for one epoch against real engibench data. Crucially, that
    check is marked ``ok=True`` with a ``"skipped: ..."`` detail when the dry-run
    did NOT run -- ``run_local_dryrun=False``, or an earlier check already failed
    (the dry-run is the last, most expensive check). Those skips must NOT be
    credited as a passing dry-run, or every failing candidate would floor at +0.10.
    Falls back to a cluster ``dryrun_training_script`` result when there is no local
    dry-run pass/fail verdict to credit -- i.e. ``local_dryrun`` is missing OR
    skipped.
    """
    validate = _last_tool_result(messages, "validate_training_script")
    local = validate.get("checks", {}).get("local_dryrun")
    if isinstance(local, dict) and local:
        detail = str(local.get("detail", ""))
        if not detail.startswith("skipped"):
            return _truthy(local.get("ok"))
    return _truthy(_last_tool_result(messages, "dryrun_training_script").get("success"))


def _full_run_job_ids(messages: list) -> list[str]:
    """Job ids of every *full-run* ``submit_slurm_job`` RESULT (non-dryrun file).

    The submit result echoes the SLURM file it shipped as ``remote_file``
    (``<remote_dir>/<basename>.slurm``), so each result self-classifies -- no
    fragile pairing with its originating tool CALL. A basename starting with
    ``dryrun_`` is the cluster dryrun and is excluded, so its job can never be
    mistaken for the training run; in real traces the dryrun bypasses this @tool
    entirely anyway. A result with no ``remote_file`` (older / non-success shape)
    is treated as a full run, since only full runs reach this @tool. Returns
    *every* full-run job id, so a trace that (re)submits the full job more than
    once contributes all of them -- the older "last submit only" heuristic
    credited False when a second submit's job_id shadowed the monitored one.
    """
    job_ids: list[str] = []
    for result in _iter_tool_results(messages, "submit_slurm_job"):
        remote_file = result.get("remote_file", "")
        if remote_file and Path(remote_file).name.startswith("dryrun_"):
            continue
        jid = result.get("job_id")
        if jid:
            job_ids.append(str(jid))
    return job_ids


def _full_run_submitted(tool_calls_info: list[dict[str, Any]]) -> bool:
    """True iff at least one full-run ``submit_slurm_job`` call exists.

    Independent of whether the job_id could be recovered, so a trace that
    submitted the full run but whose submit result was unparsable still counts
    (the permissive completion fallback then applies). A dryrun-only trace is
    False.
    """
    for tc in tool_calls_info:
        if tc.get("name") != "submit_slurm_job":
            continue
        slurm_file = tc.get("args", {}).get("slurm_file", "")
        if slurm_file and not Path(slurm_file).name.startswith("dryrun_"):
            return True
    return False


def _job_completed(tool_calls_info: list[dict[str, Any]], messages: list) -> bool:
    """True iff a *full* training run was submitted and a monitor saw it COMPLETED.

    Correlates the completed monitor to a full-run job_id so a permissive "any
    monitor completed" can't credit completion off the *dryrun*'s monitor. The
    agent may submit the full run more than once (messy but it happens), so we
    match the monitor against the set of *all* full-run job ids -- not just the
    last submit's -- and fall back to the permissive check only when no full-run
    job_id is recoverable at all.
    """
    if not _full_run_submitted(tool_calls_info):
        return False

    monitors = list(_iter_tool_results(messages, "monitor_job_until_complete"))
    job_ids = set(_full_run_job_ids(messages))
    if job_ids:
        return any(
            m.get("status") == "completed" and str(m.get("job_id")) in job_ids
            for m in monitors
        )
    return any(m.get("status") == "completed" for m in monitors)


def _code_novelty(messages: list, problem_type: str) -> float | None:
    """Structural novelty of the final candidate vs the engiopt cgan reference.

    Best-effort recorded diagnostic (NOT a gate, NOT in the composite): reads the
    candidate from the ``write_training_script`` / ``validate_training_script``
    ``script_path`` on disk (present during a live eval) and the in-repo reference
    template, and returns 1.0 (novel) .. 0.0 (structurally identical). ``None`` if
    either can't be read/parsed (e.g. a Weave replay where the file is gone). Most
    meaningful for the spec-only T6 tier; the fill-blank tiers score near 0.
    """
    # "Final candidate" = the last write_training_script; validate is only a
    # fallback when write's result lacks a path. In the normal
    # write -> validate -> (rewrite) flow both point at the SAME file.
    path = _last_tool_result(messages, "write_training_script").get(
        "script_path"
    ) or _last_tool_result(messages, "validate_training_script").get("script_path")
    if not path:
        return None
    try:
        candidate_src = Path(path).read_text()
        reference_src = _cgan_reference_template(problem_type).read_text()
    except (
        OSError,
        ValueError,
    ):  # missing/unreadable file OR bad encoding (UnicodeDecodeError)
        return None
    return code_novelty(candidate_src, [reference_src])


def _evaluate_model_metrics(messages: list) -> dict[str, float]:
    """Pull metric values out of ``evaluate_model``'s result dict.

    Falls back to scanning all messages for ``KEY: value`` / ``KEY=value``
    patterns (mirrors ``hpc_workflow_scorer``'s fallback) when the result
    dict's ``metrics`` block isn't found or is empty.
    """
    result = _last_tool_result(messages, "evaluate_model")
    metrics_dict = result.get("metrics") or {}
    out: dict[str, float] = {}
    if isinstance(metrics_dict, dict):
        for k in _EVAL_METRIC_KEYS:
            if k in metrics_dict:
                with contextlib.suppress(TypeError, ValueError):
                    out[k] = float(metrics_dict[k])
    if out:
        return out

    num_pat = r"-?[0-9]+\.?[0-9]*(?:[eE][+-]?[0-9]+)?"
    for msg in messages:
        # Restrict the fallback scan to tool results. A prompt that mentioned a
        # metric value as an example (HumanMessage) or an agent monologue
        # quoting one (AIMessage) shouldn't take precedence over real eval
        # output. Tool-result content is still permissive enough -- e.g.
        # download_job_outputs echoing the eval CSV -- to be a useful fallback.
        if not isinstance(msg, ToolMessage):
            continue
        content = getattr(msg, "content", "")
        if not isinstance(content, str):
            continue
        for k in _EVAL_METRIC_KEYS:
            if k in out:
                continue
            for pat in (
                rf"{k}\s*[:=]\s*({num_pat})",
                rf"'{k}'\s*:\s*({num_pat})",
                rf'"{k}"\s*:\s*({num_pat})',
            ):
                m = re.search(pat, content)
                if m:
                    with contextlib.suppress(TypeError, ValueError):
                        out[k] = float(m.group(1))
                    break
    return out


def _eval_integrity(messages: list) -> dict[str, Any]:
    """Return the functional-eval ``integrity`` block from ``evaluate_model``.

    Only the functional track (``eval_mode="functional"``) attaches it; the
    canonical track has none, so this is ``{}`` there (no behaviour change).
    """
    result = _last_tool_result(messages, "evaluate_model")
    integrity = result.get("integrity")
    return integrity if isinstance(integrity, dict) else {}


def _baseline_mmd(problem_type: str, algorithm: Any, seed: Any) -> float | None:
    """Per-seed reference MMD for ``(problem_type, algorithm, seed)``.

    Reads the ``mmd`` column of ``{algorithm}_seed{seed}_metrics.csv`` from the
    problem's ``data/baseline/`` dir -- the engiopt canonical model trained on THIS
    problem at the SAME seed, so a training_code_* problem grades against its OWN
    reference. Grading per-seed is essential: the reference MMD spans ~0.03..0.59
    across the beams2d seeds, so a single pooled threshold would misjudge every
    seed. Returns ``None`` (-> the caller marks the trial UNSCORABLE) when the
    row is absent or unusable: unknown/missing algorithm or seed, a problem with no
    committed baseline, an unreadable file, or a non-positive MMD (division would be
    undefined).
    """
    if algorithm is None or seed is None:
        return None
    try:
        seed_i = int(seed)
    except (TypeError, ValueError):
        return None
    # ``algorithm`` is interpolated into the CSV filename. Like ``problem_type``
    # it is registry/CLI-constrained in real runs, but reject a crafted/buggy
    # value (path separators, ``..``) so it can't escape the baseline dir -> the
    # contract's None (ungraded liveness) rather than reading an arbitrary file.
    if not _is_safe_path_segment(str(algorithm)):
        return None
    path = _baseline_dir(problem_type) / f"{algorithm}_seed{seed_i}_metrics.csv"
    if not path.exists():
        return None
    try:
        with path.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
    except OSError:
        return None
    result: float | None = None
    if rows:
        # rows[-1]: the baseline CSVs are single-row today; taking the last row
        # keeps this correct if a future run appends (the per-seed follow-up).
        with contextlib.suppress(TypeError, ValueError, KeyError):
            mmd = float(rows[-1]["mmd"])
            result = mmd if mmd > 0 else None
    return result


# Public alias. The baseline preflight in evaluate_agent.py deliberately probes
# with THIS function so it cannot disagree with the scorer about what "has a
# committed baseline" means -- including the rejections above (unreadable file,
# unsafe path segment, non-positive MMD). That makes it part of the module's
# contract rather than an internal, so expose it under a public name; the
# underscore spelling stays for the existing in-module callers and tests.
baseline_mmd = _baseline_mmd


_ALLOW_UNGRADED_ENV = "ENGIAI_ALLOW_UNGRADED_QUALITY"


def _allow_ungraded_quality() -> bool:
    """Opt-in escape hatch restoring the pre-#394 ungraded liveness value (1.0).

    Off by default. It exists for smoke runs against a problem/algorithm/seed with
    no committed baseline, which is a legitimate development case -- but one that
    must never reach a published number, hence the explicit opt-in.
    """
    return os.getenv(_ALLOW_UNGRADED_ENV, "").strip().lower() in {"1", "true", "yes"}


def _unscorable(reason: str) -> tuple[float | None, bool, bool, str]:
    """A produced-but-ungradable trial: score undefined, liveness still True."""
    return (1.0 if _allow_ungraded_quality() else None), True, False, reason


def _model_quality(  # noqa: PLR0911
    messages: list,
    eval_metrics: dict[str, float],
    *,
    job_completed: bool,
    baseline_mmd: float | None,
) -> tuple[float | None, bool, bool, str | None]:
    """Graded design-quality score in ``[0, 1]`` (or ``None``) plus its provenance.

    Returns ``(score, produced, graded, unscorable_reason)`` where ``produced`` is
    the integrity gate (a non-degenerate, scorable model was produced by THIS run)
    used by ``resolved_at_n``, ``graded`` says the score was calibrated against the
    baseline, ``unscorable_reason`` names why it could not be when it wasn't, and
    ``score`` is the composite's model_quality dimension -- ``None`` when the trial
    is unscorable. ``graded`` is derived HERE (the single source of truth) so it
    can't drift from the branch that computed the score.

    Integrity floor (score 0.0 -- unchanged gates):
      * THIS run's full job COMPLETED. Scoring-integrity safeguard, not cosmetic:
        ``evaluate_model`` downloads the canonical
        ``{problem_id}_{algo}_<type>:seed_{seed}`` artifact, and if this run's
        training never uploaded one (crashed / timed out) that name resolves to a
        *stale* artifact from an earlier run -- so a failed trial would otherwise
        pocket the full 0.55 off someone else's model.
      * ``evaluate_model`` reported success with >=1 metric.
      * (functional track) the sampler is not ``integrity.degenerate`` -- a
        near-constant AND condition-blind sampler can game MMD with a memorized
        design, so it is denied quality even if the numbers look good. The flag
        is conservative (both signals required) so a healthy conditional model is
        never gated; see ``functional_eval._degenerate``.

    Above the floor the score is CALIBRATED against the per-seed engiopt baseline:
    ``score = clip(baseline_mmd / agent_mmd, 0, 1)`` -- 1.0 when the agent's model
    matches or beats the reference, decaying as its sampled designs drift from the
    data distribution (MMD is a distance, lower is better). Both ``baseline_mmd``
    and the agent's ``eval_MMD`` are surfaced by the scorer so the mapping is
    recomputable under any alternative (answers the composite-weighting critique).

    UNSCORABLE (fails closed): if no baseline is committed for this ``(algorithm,
    seed)``, or the eval produced no usable MMD, quality cannot be graded and the
    score is ``None`` -- not 1.0. Awarding the full 0.55 to an uncalibrated model
    made it indistinguishable from one that matched the reference; awarding 0.0
    would be equally wrong in the other direction, because a missing baseline is a
    *harness* gap, not an agent failure. ``None`` says so, and because scoring is a
    pure function of the recorded messages the trial can be rescored once the
    baseline lands -- no re-run, no retraining.

    ``produced`` stays True in that case: a model WAS built, which is what
    ``resolved_at_n`` measures. Only the graded quality dimension is undefined.

    Set ``ENGIAI_ALLOW_UNGRADED_QUALITY=1`` to restore the old liveness value for
    smoke runs that legitimately have no committed baseline. It defaults off so it
    can never silently reach a published number.
    """
    if not job_completed:
        return 0.0, False, False, None
    result = _last_tool_result(messages, "evaluate_model")
    if not (_truthy(result.get("success")) and bool(eval_metrics)):
        return 0.0, False, False, None
    # Functional track only: deny a degenerate sampler. _eval_integrity is the
    # single source of truth for reading the block (canonical track -> {}).
    if bool(_eval_integrity(messages).get("degenerate")):
        return 0.0, False, False, None

    # A non-degenerate, scorable model exists. Grade it against the baseline, or
    # mark the trial unscorable -- distinguishing the two causes, which call for
    # different follow-ups: a missing baseline is fixed by committing one and
    # rescoring, whereas an eval that succeeded yet reported no usable MMD is an
    # anomaly to investigate.
    agent_mmd = eval_metrics.get("MMD")
    # Ordered so each branch narrows for the divide below: baseline first (the
    # harness gap), then the two eval-side causes.
    if baseline_mmd is None:
        return _unscorable("no_committed_baseline")
    if agent_mmd is None:
        return _unscorable("eval_reported_no_mmd")
    if agent_mmd <= 0:
        return _unscorable("eval_mmd_not_positive")
    return max(0.0, min(1.0, baseline_mmd / agent_mmd)), True, True, None


def score_training_code(
    output: dict[str, Any],
    target: dict[str, Any],  # noqa: ARG001
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Score the training-code workflow's per-step *outcomes*.

    Args:
        output: Agent output with ``tool_calls_info``, ``messages``, ``response``.
        target: Ignored (no ground-truth for this problem).
        metadata: Problem metadata (``example_id``, ``expected_workflow_steps``,
            ...).

    Returns:
        Dict with the composite ``training_code_score`` plus per-dimension
        flags / scores and the extracted ``eval_metrics``.
    """
    tool_calls_info = output.get("tool_calls_info", [])
    messages = output.get("messages", [])
    example_id = metadata.get("example_id", -1)

    syntax_valid = _syntax_valid(messages)
    code_quality_passed = _code_quality_passed(messages)
    slurm_accepted = _slurm_accepted(messages)
    dryrun_passed = _dryrun_passed(messages)
    job_completed = _job_completed(tool_calls_info, messages)
    eval_metrics = _evaluate_model_metrics(messages)
    # Calibrate model_quality against the per-seed engiopt baseline. The PER-SAMPLE
    # seed + algorithm come from metadata["conditions"] (merged in by
    # create_contextual_scorer): the top-level metadata["seed"] is CLOBBERED by the
    # eval-level args.seed in prepare_evaluation_dataset, so conditions is the only
    # unclobbered per-example source. Top-level is a fallback for direct callers.
    _cond = metadata.get("conditions") or {}
    # ``problem_type`` is the registry key / on-disk dir name (e.g.
    # "training_code_photonics2d"); the harness stamps it into metadata per run so a
    # training_code_* problem grades against its OWN baseline + reference template.
    problem_type = str(metadata.get("problem_type") or _DEFAULT_PROBLEM_TYPE)
    baseline_mmd = _baseline_mmd(
        problem_type,
        _cond.get("algorithm", metadata.get("algorithm")),
        _cond.get("seed", metadata.get("seed")),
    )
    # model_quality_passed keeps its liveness meaning (a non-degenerate scorable
    # model was produced) for resolved_at_n; model_quality_score is the graded
    # value in the composite; model_quality_graded flags baseline calibration.
    (
        model_quality_score,
        model_quality_passed,
        model_quality_graded,
        model_quality_unscorable_reason,
    ) = _model_quality(
        messages, eval_metrics, job_completed=job_completed, baseline_mmd=baseline_mmd
    )
    # Functional-track anti-cheat diagnostics (empty dict on the canonical track).
    integrity = _eval_integrity(messages)
    # Structural novelty vs the engiopt cgan reference (diagnostic; most meaningful
    # for T6 open synthesis -- fill-blank tiers score near 0 by design).
    novelty = _code_novelty(messages, problem_type)

    # Self-correction budget metrics (diagnostic; NOT part of the composite, so the
    # weighted training_code_score stays comparable to runs predating the budget).
    # submit_count = TOTAL full-run jobs submitted in the trace (dryrun excluded, same
    # as the job-completion path). resolved_at_n therefore means "produced a scorable
    # model (model_quality) using <= n submits TOTAL" -- not strictly "scorable by the
    # n-th submit": only the FINAL model is evaluated (evaluate_model loads the wandb
    # `:seed_N` alias, which moves to the last upload), so per-submit resolution is not
    # observable. For a well-behaved agent that stops once resolved, the two coincide.
    # NB under enforcement at budget k, submit_count <= k always, so resolved_at_k
    # collapses to model_quality -- the discrimination is in resolved_at_1/2.
    submit_count = len(_full_run_job_ids(messages))
    self_correction_rounds = max(0, submit_count - 1)
    max_submit_jobs = int(metadata.get("max_submit_jobs", 3))
    submitted_within_budget = submit_count <= max_submit_jobs

    def _resolved_within(n: int) -> float:
        return 1.0 if (model_quality_passed and submit_count <= n) else 0.0

    # An unscorable model_quality makes the composite undefined rather than zero:
    # 55% of the weight has no value, so there is no honest number to report. The
    # five other dimensions are still recorded individually below, so the trial
    # stays diagnosable and can be rescored once a baseline is committed.
    composite = (
        None
        if model_quality_score is None
        else (
            _WEIGHTS["model_quality"] * model_quality_score
            + _WEIGHTS["code_quality"] * float(code_quality_passed)
            + _WEIGHTS["job_completion"] * float(job_completed)
            + _WEIGHTS["dryrun"] * float(dryrun_passed)
            + _WEIGHTS["syntax"] * float(syntax_valid)
            + _WEIGHTS["slurm_accepted"] * float(slurm_accepted)
        )
    )

    logger.info(
        "Example %d: training_code_score=%s "
        "(model=%s%s, code=%s, job=%s, dryrun=%s, syntax=%s, slurm=%s)",
        example_id,
        "UNSCORABLE" if composite is None else f"{composite:.3f}",
        "n/a" if model_quality_score is None else f"{model_quality_score:.2f}",
        ""
        if model_quality_graded
        else f" UNSCORABLE:{model_quality_unscorable_reason}"
        if model_quality_score is None
        else " ungraded",
        code_quality_passed,
        job_completed,
        dryrun_passed,
        syntax_valid,
        slurm_accepted,
    )

    return {
        "training_code_score": composite,
        # Per-dimension scores. model_quality is graded in [0, 1] vs the per-seed
        # baseline MMD (see model_quality_graded / baseline_mmd); the rest are 0/1.
        "model_quality_score": model_quality_score,
        "code_quality_score": float(code_quality_passed),
        "job_completion_score": float(job_completed),
        "dryrun_score": float(dryrun_passed),
        "syntax_score": float(syntax_valid),
        "slurm_accepted_score": float(slurm_accepted),
        # Per-dimension booleans (kept alongside the numeric scores for ease of
        # filtering in result tables). model_quality_passed is the liveness gate
        # (a non-degenerate scorable model was produced); model_quality_graded
        # says whether the score was calibrated vs the baseline or fell back to
        # liveness (1.0). baseline_mmd is the per-seed reference used (None if
        # ungraded) -- with eval_MMD it makes the score recomputable.
        "model_quality_passed": model_quality_passed,
        "model_quality_graded": model_quality_graded,
        # Why the trial could not be graded, when it could not be. None on a graded
        # trial and on the 0.0 integrity floors. The two causes need different
        # follow-ups: "no_committed_baseline" is a harness gap, fixed by committing
        # the baseline and rescoring; the eval_* reasons are anomalies to inspect.
        "model_quality_unscorable_reason": model_quality_unscorable_reason,
        "baseline_mmd": baseline_mmd,
        "code_quality_passed": code_quality_passed,
        "job_completed": job_completed,
        "dryrun_passed": dryrun_passed,
        "syntax_valid": syntax_valid,
        "slurm_accepted": slurm_accepted,
        # Extracted eval metrics (for downstream analysis / global aggregation).
        "eval_metrics": eval_metrics,
        "eval_metrics_count": len(eval_metrics),
        **{f"eval_{k}": v for k, v in eval_metrics.items()},
        # Self-correction budget / resolved@k (diagnostic; NOT in the composite).
        # resolved_at_k follows the configured --max-submit-jobs; resolved_at_1/2/3
        # are the fixed curve for the default k=3 grid (stable columns even when k
        # differs -- a run at k>3 still emits only the 1..3 points explicitly).
        "submit_count": submit_count,
        "self_correction_rounds": self_correction_rounds,
        "max_submit_jobs": max_submit_jobs,
        "submitted_within_budget": submitted_within_budget,
        "resolved_at_k": _resolved_within(max_submit_jobs),
        "resolved_at_1": _resolved_within(1),
        "resolved_at_2": _resolved_within(2),
        "resolved_at_3": _resolved_within(3),
        # Functional-track anti-cheat diagnostics (None on the canonical track).
        "sampler_degenerate": bool(integrity.get("degenerate", False)),
        "eval_output_std": integrity.get("output_std"),
        "eval_conditioning_response": integrity.get("conditioning_response"),
        # Structural novelty vs the engiopt cgan reference (None if unavailable).
        "code_novelty": novelty,
        "example_id": example_id,
    }
