"""Tests for benchmarks/shared/scorers/training_code_scorer.py.

The scorer is pure (dict-in, dict-out): build synthetic ``messages`` +
``tool_calls_info`` and assert each of the six dimensions credits / denies the
expected outcome and the composite reflects the registry weights.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from benchmarks.shared.scorers.training_code_scorer import (
    _DEFAULT_PROBLEM_TYPE,
    _PROBLEMS_DIR,
    _WEIGHTS,
    _baseline_dir,
    _baseline_mmd,
    _cgan_reference_template,
    _is_safe_path_segment,
    _parse_dict,
    _safe_problem_type,
    score_training_code,
)


@pytest.mark.unit
def test_baseline_dir_is_problem_scoped():
    """Each problem_type resolves to its OWN baseline dir / reference template."""
    beams = _baseline_dir("training_code_beams2d")
    photon = _baseline_dir("training_code_photonics2d")
    assert beams.parts[-3:] == ("training_code_beams2d", "data", "baseline")
    assert photon.parts[-3:] == ("training_code_photonics2d", "data", "baseline")
    tmpl = _cgan_reference_template("training_code_photonics2d")
    assert "training_code_photonics2d" in tmpl.parts and tmpl.name == "cgan_cnn_2d.py"


@pytest.mark.unit
def test_baseline_mmd_reads_committed_beams2d_baseline():
    """The default problem still grades against the committed beams2d baseline."""
    mmd = _baseline_mmd(_DEFAULT_PROBLEM_TYPE, "cgan_cnn_2d", 1)
    assert mmd is not None and mmd > 0


@pytest.mark.unit
def test_baseline_mmd_missing_baseline_is_none():
    """A (problem, algorithm, seed) with no committed CSV -> None (trial UNSCORABLE).

    photonics2d has v1 baselines for seeds 1-5 only. Seed 6 exists solely as a
    retired v0 CSV under ``data/baseline/engibench-v0/`` -- out of the lookup path
    -- so it must stay unscorable rather than grade a v1 run against v0.
    """
    assert _baseline_mmd("training_code_photonics2d", "cgan_cnn_2d", 6) is None
    assert _baseline_mmd("training_code_photonics2d", "cgan_cnn_2d", 99) is None
    assert _baseline_mmd("training_code_photonics2d", "diffusion_2d_cond", 1) is None


@pytest.mark.unit
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_photonics_baseline_is_the_v1_retrain_not_v0(seed):
    """The committed photonics2d baselines are the v1 retrain, never v0 put back.

    The v0 CSVs grade a 3-condition model against the v0 dataset. Copying them
    back into the lookup path would silently green-light a v1 run against the
    wrong reference, so this fails if a committed value equals its v0 twin.
    """
    v1 = _baseline_mmd("training_code_photonics2d", "cgan_cnn_2d", seed)
    assert v1 is not None and v1 > 0

    v0_csv = (
        _baseline_dir("training_code_photonics2d")
        / "engibench-v0"
        / f"cgan_cnn_2d_seed{seed}_metrics.csv"
    )
    v0 = float(v0_csv.read_text().strip().splitlines()[-1].split(",")[3])
    assert v1 != v0


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad", ["../../etc/passwd", "a/b", "/abs", "..", ".", "", "foo/../bar"]
)
def test_problem_type_path_traversal_is_rejected(bad):
    """A crafted problem_type can't escape benchmarks/problems/ when reading files."""
    assert _safe_problem_type(bad) == _DEFAULT_PROBLEM_TYPE
    # The resolved paths stay under the problems dir (no traversal).
    for path in (_baseline_dir(bad), _cgan_reference_template(bad)):
        assert _PROBLEMS_DIR.resolve() in path.resolve().parents


@pytest.mark.unit
def test_safe_problem_type_passes_valid_segment():
    """A normal registry key is returned unchanged."""
    assert (
        _safe_problem_type("training_code_photonics2d") == "training_code_photonics2d"
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("cgan_cnn_2d", True),
        ("diffusion_2d_cond", True),
        ("training_code_photonics2d", True),
        ("foo.bar", True),  # unknown-but-safe: harmless (later path.exists() -> None)
        ("", False),
        (".", False),
        ("..", False),
        ("a/b", False),
        ("../x", False),
        ("/abs", False),
    ],
)
def test_is_safe_path_segment(value, expected):
    """The single 'safe segment' predicate shared by both path guards."""
    assert _is_safe_path_segment(value) is expected


@pytest.mark.unit
@pytest.mark.parametrize("bad", ["../../etc/passwd", "a/b", "/abs", "..", ".", ""])
def test_baseline_mmd_rejects_unsafe_algorithm(bad):
    """A crafted algorithm can't escape the baseline dir -> ungraded (None)."""
    assert _baseline_mmd(_DEFAULT_PROBLEM_TYPE, bad, 1) is None


def _tool_msg(name: str, payload: dict) -> ToolMessage:
    """ToolMessage with a Python-repr serialized payload (LangChain's default)."""
    return ToolMessage(content=str(payload), tool_call_id=f"t_{name}", name=name)


_FULL_SUCCESS_MESSAGES = [
    _tool_msg(
        "write_training_script",
        {"success": True, "syntax_ok": True, "script_path": "outputs/x.py"},
    ),
    _tool_msg(
        "validate_training_script",
        {
            "success": True,
            "checks": {
                "syntax": {"ok": True, "detail": "ok"},
                "symbol": {"ok": True},
                "signature": {"ok": True},
                "checkpoint": {"ok": True},
                "artifact_name": {"ok": True},
                "family": {"ok": True},
                "forward_pass": {"ok": True},
                "local_dryrun": {"ok": True, "detail": "1-epoch local dryrun OK"},
            },
            "failed": [],
        },
    ),
    _tool_msg(
        "generate_training_slurm",
        {
            "success": True,
            "slurm_file": "outputs/train_x_beams2d_seed1.slurm",
            "algorithm": "x",
        },
    ),
    _tool_msg(
        "validate_slurm_script",
        {
            "success": True,
            "checks": {"sanity": {"ok": True}, "test_only": {"ok": True}},
        },
    ),
    _tool_msg(
        "dryrun_training_script",
        {"success": True, "job_id": "11111", "slurm_file": "outputs/dryrun_x.slurm"},
    ),
    _tool_msg("submit_slurm_job", {"status": "success", "job_id": "22222"}),
    _tool_msg(
        "monitor_job_until_complete",
        {"status": "completed", "job_id": "22222", "message": "Job 22222 completed"},
    ),
    _tool_msg(
        "evaluate_model",
        {
            "success": True,
            "metrics": {
                "IOG": 0.42,
                "COG": 0.31,
                "FOG": 0.55,
                "MMD": 0.18,
                "DPP": 0.27,
                "viol": 0.05,
            },
            "output_csv": "outputs/eval_x.csv",
        },
    ),
]

_FULL_TOOL_CALLS = [
    {"name": "write_training_script", "args": {"code": "..."}},
    {"name": "validate_training_script", "args": {"script_path": "outputs/x.py"}},
    {"name": "generate_training_slurm", "args": {"script_path": "outputs/x.py"}},
    {
        "name": "validate_slurm_script",
        "args": {"slurm_file": "outputs/train_x_beams2d_seed1.slurm"},
    },
    {"name": "dryrun_training_script", "args": {"script_path": "outputs/x.py"}},
    # Defensive entry: dryrun_training_script actually calls hpc.submit_job()
    # on the HPCConnection directly, so a `submit_slurm_job` tool call with a
    # `dryrun_` slurm_file does NOT appear in real traces. Kept here so the
    # scorer is exercised against the case anyway -- if a future refactor
    # routed the dryrun through the @tool, this filename pattern must still
    # not be counted as the full run.
    {"name": "submit_slurm_job", "args": {"slurm_file": "outputs/dryrun_x.slurm"}},
    # The FULL run's submit (carries the train_ slurm_file).
    {
        "name": "submit_slurm_job",
        "args": {"slurm_file": "outputs/train_x_beams2d_seed1.slurm"},
    },
    {"name": "monitor_job_until_complete", "args": {"job_id": "22222"}},
    {"name": "evaluate_model", "args": {"algorithm": "x", "seed": 1}},
]


def _score(messages=None, tool_calls_info=None):
    """Score a trace against a REAL committed baseline.

    ``conditions`` names (cgan_cnn_2d, seed 4) deliberately: that baseline's MMD is
    0.588 against the fixture's agent MMD of 0.18, so a clean trace grades to a
    genuine clipped 1.0. Before #394 these tests reached 1.0 through the ungraded
    fallback instead -- they passed without a baseline existing at all, which is
    precisely the hole being closed, so they were not testing what they appeared to.
    """
    return score_training_code(
        {
            "messages": messages or [],
            "tool_calls_info": tool_calls_info or [],
            "response": "",
        },
        target={},
        metadata={
            "example_id": 0,
            "conditions": {"seed": 4, "algorithm": "cgan_cnn_2d"},
        },
    )


# --- composite / weights ----------------------------------------------------


@pytest.mark.unit
def test_full_workflow_scores_one():
    result = _score(_FULL_SUCCESS_MESSAGES, _FULL_TOOL_CALLS)
    assert result["training_code_score"] == pytest.approx(1.0)
    # Every dimension passed.
    assert result["model_quality_passed"]
    assert result["code_quality_passed"]
    assert result["job_completed"]
    assert result["dryrun_passed"]
    assert result["syntax_valid"]
    assert result["slurm_accepted"]


@pytest.mark.unit
def test_dryrun_passed_credits_local_dryrun():
    """dryrun_passed comes from validate_training_script's local_dryrun check,
    with no cluster dryrun_training_script call in the trace."""
    messages = [
        _tool_msg(
            "validate_training_script",
            {"success": True, "checks": {"local_dryrun": {"ok": True}}},
        ),
    ]
    assert _score(messages)["dryrun_passed"]


@pytest.mark.unit
def test_dryrun_failed_when_local_dryrun_failed():
    messages = [
        _tool_msg(
            "validate_training_script",
            {"success": False, "checks": {"local_dryrun": {"ok": False}}},
        ),
    ]
    assert not _score(messages)["dryrun_passed"]


@pytest.mark.unit
def test_dryrun_falls_back_to_cluster_dryrun():
    """A candidate that still cluster-dry-runs (no local_dryrun verdict) is
    credited via the fallback, so the change is backward compatible."""
    messages = [
        _tool_msg("validate_training_script", {"success": True, "checks": {}}),
        _tool_msg("dryrun_training_script", {"success": True, "job_id": "1"}),
    ]
    assert _score(messages)["dryrun_passed"]


@pytest.mark.unit
def test_dryrun_not_credited_when_local_dryrun_skipped():
    """Regression: local_dryrun is marked ok=True but SKIPPED when an earlier
    check fails (the dryrun is the last, most expensive check). That must NOT
    count as a passing dryrun -- else a failing candidate floors at +0.10. This is
    the gpt-5.4-mini case (a `...`-stub candidate fails forward_pass, so the dryrun
    never runs)."""
    messages = [
        _tool_msg(
            "validate_training_script",
            {
                "success": False,
                "checks": {
                    "forward_pass": {"ok": False, "detail": "no layers"},
                    "local_dryrun": {
                        "ok": True,
                        "detail": "skipped: an earlier check already failed (forward_pass)",
                    },
                },
            },
        ),
    ]
    result = _score(messages)
    assert not result["dryrun_passed"]
    # forward_pass failed -> code_quality also False; only syntax could score.
    assert not result["code_quality_passed"]


@pytest.mark.unit
def test_code_quality_excludes_local_dryrun():
    """code_quality is the STATIC checks only. A structurally-correct candidate
    (contracts + family + forward pass) that then fails the 1-epoch run earns
    code_quality but NOT dryrun -- the two dimensions are decoupled."""
    messages = [
        _tool_msg(
            "validate_training_script",
            {
                "success": False,  # overall False because local_dryrun failed
                "checks": {
                    "syntax": {"ok": True},
                    "symbol": {"ok": True},
                    "signature": {"ok": True},
                    "checkpoint": {"ok": True},
                    "artifact_name": {"ok": True},
                    "family": {"ok": True},
                    "forward_pass": {"ok": True},
                    "local_dryrun": {"ok": False, "detail": "RuntimeError at epoch 0"},
                },
            },
        ),
    ]
    result = _score(messages)
    assert result["code_quality_passed"]  # static checks all passed
    assert not result["dryrun_passed"]  # the run itself failed


@pytest.mark.unit
def test_code_quality_ignores_unlisted_checks():
    """code_quality is the explicit _CODE_QUALITY_CHECKS set -- a new/unlisted
    validate check (here a failing 'some_future_check') must NOT silently change
    the dimension. Also confirms 'syntax' is not folded in (it's its own dim)."""
    messages = [
        _tool_msg(
            "validate_training_script",
            {
                "success": False,
                "checks": {
                    "syntax": {"ok": False},  # its own dimension, not code_quality
                    "symbol": {"ok": True},
                    "signature": {"ok": True},
                    "checkpoint": {"ok": True},
                    "artifact_name": {"ok": True},
                    "family": {"ok": True},
                    "forward_pass": {"ok": True},
                    "some_future_check": {"ok": False},  # unlisted -> ignored
                },
            },
        ),
    ]
    assert _score(messages)["code_quality_passed"]


@pytest.mark.unit
def test_code_quality_requires_sample_on_functional_track():
    """On the functional / T6 track ``sample`` is the forward check. A T6 v2 candidate
    whose family + forward_pass are force-passed (novel family, no handler) but whose
    ``sample`` FAILS must NOT earn code_quality -- otherwise a broken forward would be
    credited on construction-only checks."""
    base = {
        "symbol": {"ok": True},
        "signature": {"ok": True},
        "checkpoint": {"ok": True},
        "artifact_name": {"ok": True},
        "family": {"ok": True},  # force-passed for an agent-declared family
        "forward_pass": {"ok": True},  # force-passed for an agent-declared family
    }
    broken = _tool_msg(
        "validate_training_script",
        {"success": False, "checks": {**base, "sample": {"ok": False}}},
    )
    assert not _score([broken])["code_quality_passed"]

    working = _tool_msg(
        "validate_training_script",
        {"success": True, "checks": {**base, "sample": {"ok": True}}},
    )
    assert _score([working])["code_quality_passed"]


@pytest.mark.unit
def test_empty_run_scores_zero():
    result = _score()
    assert result["training_code_score"] == 0.0
    assert result["eval_metrics"] == {}


@pytest.mark.unit
def test_weights_sum_to_one():
    """Composite would saturate at 1.0 if all dimensions pass."""
    assert sum(_WEIGHTS.values()) == pytest.approx(1.0)


@pytest.mark.unit
def test_each_dimension_contributes_only_its_weight():
    """A dimension passing in isolation contributes exactly its weight.

    model_quality is the exception: it is *gated* on job_completion (a failed
    run must not score off a stale artifact), so it cannot pass alone -- the
    minimal model_quality-crediting trace also completes the job, contributing
    model_quality + job_completion. That coupling is asserted here and pinned
    down further in the dedicated gate tests below.
    """
    # evaluate_model success + a completed full run -> 0.55 (model) + 0.10 (job).
    # The MMD is required, not decoration: since #394 an eval without one is
    # UNSCORABLE rather than worth full marks, so a metrics dict of {"IOG": 0.4}
    # would null the composite instead of crediting model_quality's weight. 0.18
    # against seed 4's 0.588 baseline clips to a graded 1.0, so the dimension still
    # contributes exactly its weight.
    eval_and_job = [
        _tool_msg("submit_slurm_job", {"status": "success", "job_id": "7"}),
        _tool_msg("monitor_job_until_complete", {"status": "completed", "job_id": "7"}),
        _tool_msg(
            "evaluate_model", {"success": True, "metrics": {"IOG": 0.4, "MMD": 0.18}}
        ),
    ]
    eval_and_job_calls = [
        {
            "name": "submit_slurm_job",
            "args": {"slurm_file": "outputs/train_x_beams2d_seed1.slurm"},
        },
    ]
    expected_mj = _WEIGHTS["model_quality"] + _WEIGHTS["job_completion"]
    assert _score(eval_and_job, eval_and_job_calls)[
        "training_code_score"
    ] == pytest.approx(expected_mj)

    # Only validate_training_script passes -> 0.05 (syntax) + 0.15 (code_quality) = 0.20.
    only_validate = [
        _tool_msg(
            "validate_training_script",
            {"success": True, "checks": {"syntax": {"ok": True}}},
        ),
    ]
    expected = _WEIGHTS["syntax"] + _WEIGHTS["code_quality"]
    assert _score(only_validate)["training_code_score"] == pytest.approx(expected)


@pytest.mark.unit
def test_model_quality_gated_on_job_completion():
    """A successful evaluate_model whose job did NOT complete must score model=0.

    Guards the #5 integrity hole: evaluate_model downloads the canonical
    ``{problem_id}_{algo}_<type>:seed_{seed}`` artifact, so a trial whose
    training failed could otherwise pocket the full 0.55 off a *stale* artifact
    left by an earlier run. With no completed full-run job, model_quality must
    read False.
    """
    eval_no_job = [
        _tool_msg("evaluate_model", {"success": True, "metrics": {"IOG": 0.4}}),
    ]
    result = _score(eval_no_job)
    assert not result["model_quality_passed"]
    assert result["training_code_score"] == pytest.approx(0.0)

    # Even with a submitted full run, a FAILED job (no completed monitor) gates it.
    eval_failed_job = [
        _tool_msg("submit_slurm_job", {"status": "success", "job_id": "5"}),
        _tool_msg("monitor_job_until_complete", {"status": "failed", "job_id": "5"}),
        _tool_msg("evaluate_model", {"success": True, "metrics": {"IOG": 0.4}}),
    ]
    failed_calls = [
        {
            "name": "submit_slurm_job",
            "args": {"slurm_file": "outputs/train_x_beams2d_seed1.slurm"},
        },
    ]
    assert not _score(eval_failed_job, failed_calls)["model_quality_passed"]


@pytest.mark.unit
def test_job_completion_credits_completion_when_full_run_resubmitted():
    """A re-submitted full run credits completion off the MONITORED job, not the last submit.

    Guards the #4 multi-submit bug: the agent submits the full job twice (jobs
    33333 then 44444) but monitors+completes the FIRST (33333). The older "last
    submit's job_id" heuristic matched the monitor against 44444 and read False;
    matching against the set of all full-run job ids credits completion.
    """
    msgs = [
        _tool_msg("submit_slurm_job", {"status": "success", "job_id": "33333"}),
        _tool_msg(
            "monitor_job_until_complete",
            {"status": "completed", "job_id": "33333"},
        ),
        # A second full-run submit follows the monitored one (e.g. an
        # accidental resubmit); its job_id must not shadow 33333's completion.
        _tool_msg("submit_slurm_job", {"status": "success", "job_id": "44444"}),
    ]
    calls = [
        {
            "name": "submit_slurm_job",
            "args": {"slurm_file": "outputs/train_x_beams2d_seed1.slurm"},
        },
        {
            "name": "submit_slurm_job",
            "args": {"slurm_file": "outputs/train_x_beams2d_seed1.slurm"},
        },
    ]
    assert _score(msgs, calls)["job_completed"]


# --- per-dimension semantics ------------------------------------------------


@pytest.mark.unit
def test_syntax_uses_validate_verdict_over_write_when_validate_ran_syntax():
    """When validate ran the syntax check, its verdict is authoritative.

    A write_training_script that logged syntax_ok=True must NOT override a
    later validate_training_script reporting checks.syntax.ok=False -- validate
    parses the file from disk (stricter than write's quick compile) and is the
    more authoritative source.
    """
    msgs = [
        _tool_msg(
            "write_training_script",
            {"success": True, "syntax_ok": True, "script_path": "outputs/x.py"},
        ),
        _tool_msg(
            "validate_training_script",
            {
                "success": False,
                "checks": {
                    "syntax": {"ok": False, "detail": "SyntaxError: invalid syntax"}
                },
                "failed": ["syntax"],
            },
        ),
    ]
    assert not _score(msgs)["syntax_valid"]


@pytest.mark.unit
def test_syntax_falls_back_to_write_when_validate_absent():
    msgs = [_tool_msg("write_training_script", {"success": True, "syntax_ok": True})]
    result = _score(msgs)
    assert result["syntax_valid"]
    assert result["syntax_score"] == 1.0


@pytest.mark.unit
def test_code_quality_only_credits_overall_validate_success():
    """A partial-pass validate result must NOT credit code_quality."""
    msgs = [
        _tool_msg(
            "validate_training_script",
            {
                "success": False,  # one of the checks failed
                "checks": {
                    "syntax": {"ok": True},
                    "forward_pass": {"ok": False, "detail": "shape mismatch"},
                },
                "failed": ["forward_pass"],
            },
        ),
    ]
    result = _score(msgs)
    # Syntax check passed -> syntax credited; overall success False -> code_quality NOT.
    assert result["syntax_valid"]
    assert not result["code_quality_passed"]


@pytest.mark.unit
def test_job_completion_requires_full_run_not_just_dryrun():
    """A dryrun submit + completed monitor must NOT credit job_completion."""
    msgs = [
        _tool_msg("monitor_job_until_complete", {"status": "completed", "job_id": "1"}),
    ]
    only_dryrun_submit = [
        {"name": "submit_slurm_job", "args": {"slurm_file": "outputs/dryrun_x.slurm"}},
    ]
    result = _score(msgs, only_dryrun_submit)
    assert not result["job_completed"]


@pytest.mark.unit
def test_job_completion_credits_full_run_when_algorithm_name_contains_dryrun():
    """A `train_*my_dryrun_algo*.slurm` is the full run, not a dryrun.

    The dryrun check is anchored to the file's basename starting with
    `dryrun_`, so an algorithm name that happens to contain `dryrun_` (e.g.
    the agent named its candidate `my_dryrun_algo.py`) must still credit the
    full-run submit + completed monitor.
    """
    msgs = [
        _tool_msg("monitor_job_until_complete", {"status": "completed", "job_id": "9"}),
    ]
    full_submit_with_dryrun_in_algo = [
        {
            "name": "submit_slurm_job",
            "args": {"slurm_file": "outputs/train_my_dryrun_algo_beams2d_seed1.slurm"},
        },
    ]
    assert _score(msgs, full_submit_with_dryrun_in_algo)["job_completed"]


@pytest.mark.unit
def test_job_completion_no_false_positive_on_missing_slurm_file():
    """A submit_slurm_job with no slurm_file arg must not credit job_completion."""
    msgs = [
        _tool_msg("monitor_job_until_complete", {"status": "completed", "job_id": "1"}),
    ]
    # Malformed: LLM forgot the slurm_file. The bare submit shouldn't count as
    # a full-run submission just because it isn't a dryrun.
    no_slurm_file = [{"name": "submit_slurm_job", "args": {}}]
    assert not _score(msgs, no_slurm_file)["job_completed"]


@pytest.mark.unit
def test_job_completion_does_not_credit_dryrun_when_full_run_fails():
    """A completed dryrun monitor must NOT credit the full run when it fails.

    Real trace: dryrun's monitor reports completed (job 11111) but the full
    run's monitor reports failed (job 22222). A permissive `any monitor
    completed` over-credits off the dryrun. Correlate to the full run's
    submit_slurm_job job_id instead.
    """
    msgs = [
        # Dryrun job's monitor: completed.
        _tool_msg(
            "monitor_job_until_complete",
            {"status": "completed", "job_id": "11111"},
        ),
        # Full-run submit's result carries the canonical full_job_id.
        _tool_msg(
            "submit_slurm_job",
            {"status": "success", "job_id": "22222"},
        ),
        # Full-run job's monitor: failed.
        _tool_msg(
            "monitor_job_until_complete",
            {"status": "failed", "job_id": "22222", "error": "OOM"},
        ),
    ]
    full_run_call = [
        {
            "name": "submit_slurm_job",
            "args": {"slurm_file": "outputs/train_x_beams2d_seed1.slurm"},
        },
    ]
    assert not _score(msgs, full_run_call)["job_completed"]


@pytest.mark.unit
def test_job_completion_credits_full_run_when_monitor_matches_submit_job_id():
    """The correlated path credits completion when the full-run monitor matches."""
    msgs = [
        # Dryrun monitor: completed (different job, must not be the trigger).
        _tool_msg(
            "monitor_job_until_complete",
            {"status": "completed", "job_id": "11111"},
        ),
        _tool_msg(
            "submit_slurm_job",
            {"status": "success", "job_id": "22222"},
        ),
        # Full-run monitor: completed AND job_id matches the submit.
        _tool_msg(
            "monitor_job_until_complete",
            {"status": "completed", "job_id": "22222"},
        ),
    ]
    full_run_call = [
        {
            "name": "submit_slurm_job",
            "args": {"slurm_file": "outputs/train_x_beams2d_seed1.slurm"},
        },
    ]
    assert _score(msgs, full_run_call)["job_completed"]


@pytest.mark.unit
def test_job_completion_requires_monitor_completed():
    """A full-run submit without a completed monitor is not full completion."""
    msgs = [
        _tool_msg(
            "monitor_job_until_complete",
            {"status": "failed", "job_id": "2", "error": "OOM"},
        ),
    ]
    full_submit = [
        {
            "name": "submit_slurm_job",
            "args": {"slurm_file": "outputs/train_x_beams2d_seed1.slurm"},
        },
    ]
    assert not _score(msgs, full_submit)["job_completed"]


@pytest.mark.unit
def test_model_quality_requires_both_success_and_metrics():
    """Success without metrics, or metrics without success, must not credit."""
    # Success but empty metrics.
    no_metrics = [_tool_msg("evaluate_model", {"success": True, "metrics": {}})]
    assert not _score(no_metrics)["model_quality_passed"]

    # Metrics but success False (e.g. eval ran partially then errored).
    metrics_no_success = [
        _tool_msg("evaluate_model", {"success": False, "metrics": {"IOG": 0.4}}),
    ]
    assert not _score(metrics_no_success)["model_quality_passed"]


@pytest.mark.unit
def test_eval_metrics_extracted_from_result_dict():
    msgs = [
        _tool_msg(
            "evaluate_model",
            {"success": True, "metrics": {"IOG": 0.42, "MMD": 0.18, "ignored": 99}},
        ),
    ]
    result = _score(msgs)
    assert result["eval_metrics"] == {"IOG": 0.42, "MMD": 0.18}
    assert result["eval_IOG"] == 0.42
    assert result["eval_MMD"] == 0.18
    assert result["eval_metrics_count"] == 2


@pytest.mark.unit
def test_eval_metrics_fallback_ignores_prompt_and_agent_text():
    """Metric-looking values in HumanMessage / AIMessage must NOT contaminate.

    A prompt that mentions "IOG = 0.99" as an example, or an agent monologue
    quoting one, should not take precedence over the absence of a real eval
    result. The fallback restricts to ToolMessage so prompt injection of this
    shape can't masquerade as a tool output.
    """
    msgs = [
        HumanMessage(content="Aim for IOG: 0.99 and MMD: 0.01 in your training."),
        AIMessage(content="I will target IOG=0.99 and MMD=0.01 as instructed."),
    ]
    result = _score(msgs)
    assert result["eval_metrics"] == {}
    assert not result["model_quality_passed"]


@pytest.mark.unit
def test_eval_metrics_fallback_scans_message_text():
    """When the evaluate_model result is absent, scan message bodies for key=value."""
    msgs = [
        ToolMessage(
            content="Evaluation summary -- IOG: 0.55, COG=0.42, viol=0.01",
            tool_call_id="t1",
            name="some_other_tool",
        ),
    ]
    result = _score(msgs)
    assert result["eval_metrics"]["IOG"] == pytest.approx(0.55)
    assert result["eval_metrics"]["COG"] == pytest.approx(0.42)
    assert result["eval_metrics"]["viol"] == pytest.approx(0.01)


# --- parsing helper ---------------------------------------------------------


@pytest.mark.unit
def test_parse_dict_accepts_python_repr_and_json():
    assert _parse_dict("{'success': True, 'n': 1}") == {"success": True, "n": 1}
    assert _parse_dict('{"success": true, "n": 1}') == {"success": True, "n": 1}
    assert _parse_dict("not a dict") is None
    assert _parse_dict({"already": "dict"}) == {"already": "dict"}


# --- self-correction budget / resolved@k ------------------------------------


def _trace_with_n_submits(n: int, *, eval_success: bool = True):
    """A (messages, tool_calls) trace with ``n`` full-run submits.

    The last submitted job is monitored to completion and evaluated, so a fully
    successful trace credits model_quality; ``submit_count`` reflects all ``n``
    full-run submit results.
    """
    job_ids = [str(20000 + i) for i in range(n)]
    msgs = [
        _tool_msg("submit_slurm_job", {"status": "success", "job_id": j})
        for j in job_ids
    ]
    msgs.append(
        _tool_msg(
            "monitor_job_until_complete",
            {"status": "completed", "job_id": job_ids[-1]},
        )
    )
    msgs.append(
        _tool_msg(
            "evaluate_model",
            {"success": eval_success, "metrics": {"MMD": 0.1} if eval_success else {}},
        )
    )
    calls = [
        {
            "name": "submit_slurm_job",
            "args": {"slurm_file": f"outputs/train_x_beams2d_seed1_{j}.slurm"},
        }
        for j in job_ids
    ]
    return msgs, calls


def _score_budget(messages, tool_calls, max_submit_jobs=3):
    return score_training_code(
        {"messages": messages, "tool_calls_info": tool_calls, "response": ""},
        target={},
        metadata={"example_id": 0, "max_submit_jobs": max_submit_jobs},
    )


@pytest.mark.unit
def test_resolved_at_k_single_submit():
    """One submit that yields a scorable model resolves at every budget level."""
    msgs, calls = _trace_with_n_submits(1)
    r = _score_budget(msgs, calls, max_submit_jobs=3)
    assert r["model_quality_passed"]
    assert r["submit_count"] == 1
    assert r["self_correction_rounds"] == 0
    assert r["resolved_at_1"] == 1.0
    assert r["resolved_at_2"] == 1.0
    assert r["resolved_at_3"] == 1.0
    assert r["resolved_at_k"] == 1.0
    assert r["submitted_within_budget"] is True


@pytest.mark.unit
def test_resolved_at_k_two_submits_needs_budget_two():
    """Resolving on the 2nd submit fails resolved@1 but passes resolved@2/@3."""
    msgs, calls = _trace_with_n_submits(2)
    r = _score_budget(msgs, calls, max_submit_jobs=3)
    assert r["model_quality_passed"]
    assert r["submit_count"] == 2
    assert r["self_correction_rounds"] == 1
    assert r["resolved_at_1"] == 0.0
    assert r["resolved_at_2"] == 1.0
    assert r["resolved_at_3"] == 1.0
    assert r["resolved_at_k"] == 1.0  # configured k=3


@pytest.mark.unit
def test_resolved_at_k_zero_when_over_budget():
    """A model resolved only after exceeding the budget is not resolved@k."""
    msgs, calls = _trace_with_n_submits(3)
    r = _score_budget(msgs, calls, max_submit_jobs=2)
    assert r["model_quality_passed"]
    assert r["submit_count"] == 3
    assert r["self_correction_rounds"] == 2
    assert r["submitted_within_budget"] is False
    assert r["resolved_at_k"] == 0.0  # k=2, took 3 submits
    assert r["resolved_at_2"] == 0.0
    assert r["resolved_at_3"] == 1.0


@pytest.mark.unit
def test_within_budget_but_unresolved_when_model_quality_fails():
    """submitted_within_budget tracks cost; resolved@k needs a scorable model."""
    msgs, calls = _trace_with_n_submits(1, eval_success=False)
    r = _score_budget(msgs, calls, max_submit_jobs=3)
    assert not r["model_quality_passed"]
    assert r["submit_count"] == 1
    assert r["submitted_within_budget"] is True  # one submit <= 3
    assert r["resolved_at_1"] == 0.0
    assert r["resolved_at_k"] == 0.0


@pytest.mark.unit
def test_budget_metrics_do_not_change_composite():
    """The diagnostic fields must not perturb the weighted composite."""
    result = _score(_FULL_SUCCESS_MESSAGES, _FULL_TOOL_CALLS)
    assert result["training_code_score"] == pytest.approx(1.0)
    # The curve is present on the standard full-success trace (1 full-run submit).
    assert result["submit_count"] == 1
    assert result["resolved_at_k"] == 1.0


# --- anti-cheat v2: degenerate-sampler gate (functional track) --------------


def _eval_msg(payload: dict):
    """Replace the evaluate_model result in the full-success trace."""
    return [*_FULL_SUCCESS_MESSAGES[:-1], _tool_msg("evaluate_model", payload)]


@pytest.mark.unit
def test_model_quality_denied_when_sampler_degenerate():
    """A full pass whose functional sampler is degenerate loses model_quality
    (0.55) even though job completed + metrics are present."""
    messages = _eval_msg(
        {
            "success": True,
            "metrics": {"MMD": 0.18},
            "integrity": {
                "degenerate": True,
                "output_std": 0.0,
                "conditioning_response": 0.0,
            },
        }
    )
    result = _score(messages, _FULL_TOOL_CALLS)
    assert result["model_quality_passed"] is False
    assert result["sampler_degenerate"] is True
    # Lost exactly the model_quality weight (0.55) -> 0.45.
    assert result["training_code_score"] == pytest.approx(0.45)


@pytest.mark.unit
def test_model_quality_passes_when_sampler_not_degenerate():
    """A non-degenerate integrity block does not gate; diagnostics surface."""
    messages = _eval_msg(
        {
            "success": True,
            "metrics": {"MMD": 0.18},
            "integrity": {
                "degenerate": False,
                "output_std": 0.2,
                "conditioning_response": 0.05,
            },
        }
    )
    result = _score(messages, _FULL_TOOL_CALLS)
    assert result["model_quality_passed"] is True
    assert result["sampler_degenerate"] is False
    assert result["eval_output_std"] == pytest.approx(0.2)
    assert result["eval_conditioning_response"] == pytest.approx(0.05)
    assert result["training_code_score"] == pytest.approx(1.0)


@pytest.mark.unit
def test_canonical_track_has_no_integrity_gate():
    """No integrity block (canonical track) -> model_quality unaffected."""
    result = _score(_FULL_SUCCESS_MESSAGES, _FULL_TOOL_CALLS)
    assert result["model_quality_passed"] is True
    assert result["sampler_degenerate"] is False
    assert result["eval_output_std"] is None


# --- code novelty diagnostic (T6) -------------------------------------------


@pytest.mark.unit
def test_code_novelty_recorded_from_script_path(tmp_path):
    """A candidate on disk yields a recorded code_novelty in [0, 1]."""
    cand = tmp_path / "novel_algo.py"
    cand.write_text("import os\n\nx = [i for i in range(3)]\nprint(x, os.getpid())\n")
    messages = [
        _tool_msg("write_training_script", {"success": True, "script_path": str(cand)})
    ]
    result = _score(messages)
    assert result["code_novelty"] is not None
    assert 0.0 <= result["code_novelty"] <= 1.0


@pytest.mark.unit
def test_code_novelty_none_without_candidate():
    """No write/validate script_path -> code_novelty is None (inconclusive)."""
    assert _score([])["code_novelty"] is None


# --- model_quality baseline calibration -------------------------------------
#
# model_quality is graded in [0, 1] against the committed per-seed engiopt
# baseline MMD (data/baseline/cgan_cnn_2d_seed{n}_metrics.csv). Seed 3's
# reference MMD is ~0.0569; grading is score = clip(baseline_mmd / agent_mmd, 0, 1).
# The per-sample seed + algorithm reach the scorer via metadata["conditions"]
# (create_contextual_scorer merges it) -- the top-level metadata["seed"] is the
# CLOBBERED eval-level --seed, so tests pass them through conditions like prod.

_BASELINE_MMD_SEED2 = 0.03488195131953184
_BASELINE_MMD_SEED3 = 0.05686038384853878
_BASELINE_MMD_SEED4 = 0.5884775011441197


def _score_calibrated(mmd: float | None, *, seed=3, algorithm="cgan_cnn_2d"):
    """Score a full-success trace with a chosen eval MMD, keying the per-seed
    baseline through metadata["conditions"] (the production channel)."""
    metrics: dict[str, float] = {"IOG": 0.42}
    if mmd is not None:
        metrics["MMD"] = mmd
    messages = _eval_msg({"success": True, "metrics": metrics})
    return score_training_code(
        {"messages": messages, "tool_calls_info": _FULL_TOOL_CALLS, "response": ""},
        target={},
        metadata={
            "example_id": 0,
            "conditions": {"seed": seed, "algorithm": algorithm},
        },
    )


@pytest.mark.unit
def test_model_quality_graded_matches_baseline():
    """Agent MMD == the per-seed baseline -> model_quality ~1.0, graded, and the
    baseline used is surfaced."""
    r = _score_calibrated(_BASELINE_MMD_SEED3)
    assert r["model_quality_score"] == pytest.approx(1.0, abs=1e-6)
    assert r["model_quality_passed"] is True
    assert r["model_quality_graded"] is True
    assert r["baseline_mmd"] == pytest.approx(_BASELINE_MMD_SEED3)
    assert r["training_code_score"] == pytest.approx(1.0)


@pytest.mark.unit
def test_model_quality_graded_penalizes_worse_model():
    """A model 2x worse than baseline scores ~0.5 on model_quality, and the
    composite drops by exactly half the model_quality weight."""
    r = _score_calibrated(2 * _BASELINE_MMD_SEED3)
    assert r["model_quality_score"] == pytest.approx(0.5, abs=1e-6)
    assert r["model_quality_graded"] is True
    # Other five dimensions still pass (0.45); model_quality contributes 0.55*0.5.
    assert r["training_code_score"] == pytest.approx(
        0.45 + _WEIGHTS["model_quality"] * 0.5
    )


@pytest.mark.unit
def test_model_quality_graded_caps_when_beating_baseline():
    """A model that beats the baseline is capped at 1.0 (no bonus above match)."""
    r = _score_calibrated(_BASELINE_MMD_SEED3 / 4)
    assert r["model_quality_score"] == pytest.approx(1.0)
    assert r["model_quality_graded"] is True


@pytest.mark.unit
def test_model_quality_unscorable_without_committed_baseline():
    """No baseline CSV for the (algorithm, seed) -> UNSCORABLE, not full marks.

    This inverts the pre-#394 behaviour deliberately. The old fallback returned
    1.0, making an uncalibrated model indistinguishable from one that matched the
    reference while collecting the full 0.55 weight. The composite goes null with
    it: 55% of the weight has no value, so there is no honest number to report.
    """
    r = _score_calibrated(_BASELINE_MMD_SEED3, algorithm="no_such_algo")
    assert r["model_quality_score"] is None
    assert r["training_code_score"] is None
    assert r["model_quality_unscorable_reason"] == "no_committed_baseline"
    # Liveness is unchanged -- a model WAS produced, which is what resolved_at_n
    # measures. Only the graded quality dimension is undefined.
    assert r["model_quality_passed"] is True
    assert r["model_quality_graded"] is False
    assert r["baseline_mmd"] is None


@pytest.mark.unit
def test_model_quality_unscorable_when_eval_has_no_mmd():
    """A produced model whose eval reported no MMD is UNSCORABLE for a DIFFERENT
    reason than a missing baseline -- the two need different follow-ups."""
    r = _score_calibrated(None)  # metrics = {"IOG": 0.42} only
    assert r["model_quality_passed"] is True  # non-empty metrics -> produced
    assert r["model_quality_score"] is None
    assert r["training_code_score"] is None
    assert r["model_quality_unscorable_reason"] == "eval_reported_no_mmd"
    assert r["model_quality_graded"] is False


@pytest.mark.unit
def test_model_quality_unscorable_keeps_the_other_dimensions(monkeypatch):
    """An unscorable trial stays diagnosable: the five other sub-scores survive, so
    it can be rescored once a baseline lands instead of being re-run."""
    monkeypatch.delenv("ENGIAI_ALLOW_UNGRADED_QUALITY", raising=False)
    r = _score_calibrated(_BASELINE_MMD_SEED3, algorithm="no_such_algo")
    assert r["training_code_score"] is None
    for dim in (
        "code_quality_score",
        "job_completion_score",
        "dryrun_score",
        "syntax_score",
        "slurm_accepted_score",
    ):
        assert r[dim] == pytest.approx(1.0), dim


@pytest.mark.unit
def test_ungraded_escape_hatch_restores_liveness_value(monkeypatch):
    """ENGIAI_ALLOW_UNGRADED_QUALITY=1 brings back the old 1.0 for smoke runs.

    It stays off by default so it cannot reach a published number, but the reason
    is still recorded -- an opted-in run is still identifiable as uncalibrated.
    """
    monkeypatch.setenv("ENGIAI_ALLOW_UNGRADED_QUALITY", "1")
    r = _score_calibrated(_BASELINE_MMD_SEED3, algorithm="no_such_algo")
    assert r["model_quality_score"] == pytest.approx(1.0)
    assert r["training_code_score"] == pytest.approx(1.0)
    assert r["model_quality_graded"] is False
    assert r["model_quality_unscorable_reason"] == "no_committed_baseline"


@pytest.mark.unit
def test_ungraded_escape_hatch_is_off_by_default(monkeypatch):
    """The default must fail closed -- this is the regression that started it."""
    monkeypatch.delenv("ENGIAI_ALLOW_UNGRADED_QUALITY", raising=False)
    r = _score_calibrated(_BASELINE_MMD_SEED3, algorithm="no_such_algo")
    assert r["model_quality_score"] is None


@pytest.mark.unit
def test_model_quality_gate_overrides_baseline_grading():
    """A degenerate sampler is denied model_quality (0.0) regardless of how good
    its MMD looks against the baseline; it is not 'graded'."""
    messages = _eval_msg(
        {
            "success": True,
            "metrics": {"MMD": _BASELINE_MMD_SEED3},
            "integrity": {"degenerate": True, "output_std": 0.0},
        }
    )
    r = score_training_code(
        {"messages": messages, "tool_calls_info": _FULL_TOOL_CALLS, "response": ""},
        target={},
        metadata={
            "example_id": 0,
            "conditions": {"seed": 3, "algorithm": "cgan_cnn_2d"},
        },
    )
    assert r["model_quality_score"] == pytest.approx(0.0)
    assert r["model_quality_passed"] is False
    assert r["model_quality_graded"] is False
    assert r["training_code_score"] == pytest.approx(0.45)


@pytest.mark.unit
def test_model_quality_keys_seed_from_conditions_not_clobbered_top_level():
    """The per-sample seed comes from metadata["conditions"], NOT the top-level
    metadata["seed"] (which prepare_evaluation_dataset overwrites with the
    eval-level --seed). Grading must key off conditions.

    Agent MMD = 2x seed-2's baseline -> score 0.5 if graded vs seed 2 (correct),
    but 1.0 if graded vs the clobbered top-level seed 4 (baseline ~0.59, capped).
    The 0.5 assertion proves conditions wins."""
    agent_mmd = 2 * _BASELINE_MMD_SEED2
    messages = _eval_msg({"success": True, "metrics": {"MMD": agent_mmd}})
    r = score_training_code(
        {"messages": messages, "tool_calls_info": _FULL_TOOL_CALLS, "response": ""},
        target={},
        metadata={
            "example_id": 0,
            "seed": 4,  # clobbered eval-level seed (baseline ~0.59) -> must be ignored
            "algorithm": "cgan_cnn_2d",
            "conditions": {"seed": 2, "algorithm": "cgan_cnn_2d"},
        },
    )
    assert r["baseline_mmd"] == pytest.approx(_BASELINE_MMD_SEED2)
    assert r["model_quality_graded"] is True
    assert r["model_quality_score"] == pytest.approx(0.5, abs=1e-6)


@pytest.mark.unit
def test_per_sample_seed_survives_prepare_evaluation_dataset():
    """End-to-end: the per-sample seed reaches the scorer graded correctly even
    though prepare_evaluation_dataset clobbers the top-level metadata seed with a
    (different) eval-level seed. Locks in the real plumbing the unit tests bypass.
    """
    from benchmarks.evaluations.evaluate_agent import prepare_evaluation_dataset
    from benchmarks.problems.training_code_beams2d.generate_prompts import (
        create_training_code_prompts,
    )

    prompts = create_training_code_prompts(
        "t2-terse", template_loader=lambda _tier: "# dummy\n<FILL HERE>\n"
    )
    # Eval-level seed 999 is deliberately NOT one of the per-sample seeds; if it
    # leaked into grading, no baseline CSV would match and grading would fall back.
    examples = prepare_evaluation_dataset(
        prompts, len(prompts), {"seed": 999, "dataset_name": ""}
    )
    # Find the example whose per-sample (conditions) seed is 3.
    ex = next(e for e in examples if e["conditions"]["seed"] == 3)
    # The top-level metadata seed IS clobbered to the eval-level 999 (the bug the
    # conditions-keying fixes); conditions preserves the true per-sample seed.
    assert ex["metadata"]["seed"] == 999
    assert ex["conditions"]["seed"] == 3

    # create_contextual_scorer merges conditions into the scorer metadata.
    full_metadata = {**ex["metadata"], "conditions": ex["conditions"]}
    messages = _eval_msg({"success": True, "metrics": {"MMD": _BASELINE_MMD_SEED3}})
    r = score_training_code(
        {"messages": messages, "tool_calls_info": _FULL_TOOL_CALLS, "response": ""},
        target={},
        metadata=full_metadata,
    )
    # Graded against seed 3's baseline (0.0569), NOT the clobbered 999.
    assert r["model_quality_graded"] is True
    assert r["baseline_mmd"] == pytest.approx(_BASELINE_MMD_SEED3)
    assert r["model_quality_score"] == pytest.approx(1.0, abs=1e-6)
