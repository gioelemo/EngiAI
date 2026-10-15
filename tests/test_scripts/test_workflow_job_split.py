"""Guards that no `slow`-marked test falls into the gap between the two jobs.

Note the filename: `tests/conftest.py` auto-marks any test whose **nodeid**
contains "slow" as `pytest.mark.slow`, and the nodeid includes the path. Calling
this file `test_slow_tests_workflow.py` therefore marked all of its own tests
slow and excluded them from the PR gate -- the very failure mode it exists to
prevent. Keep "slow" out of the name here and in the test names.

That gap is the whole reason `slow-tests.yml` exists. `test.yml` runs
`-m "not slow"` and `e2e.yml` runs `-m e2e`, so for months the slow tests that
were neither ran nowhere -- silently, because a test that is never executed
reports nothing.

`slow-tests.yml` splits them: a `quick` job on every PR, and an `expensive` job
on a schedule for the two tests that take 565s of the 587s total. The split is
expressed as `--deselect` flags in one job and explicit node ids in the other,
which is exactly the kind of duplication that drifts -- deselect a third test
from `quick` without adding it to `expensive`, and it stops running anywhere,
reproducing the original bug with no visible symptom.

So: everything `quick` deselects must either run in `expensive`, or be one of
the documented exclusions.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

_WORKFLOW = (
    Path(__file__).resolve().parents[2] / ".github" / "workflows" / "slow-tests.yml"
)

# Cannot run on a Linux runner at all: reproduces the committed MMD baselines
# bit-exactly, which only holds on MPS, and needs a live W&B session.
_CANNOT_RUN_IN_CI = {"tests/test_benchmarks/test_baseline_reproduction.py"}


def _jobs() -> dict:
    data = yaml.safe_load(_WORKFLOW.read_text())
    return data["jobs"]


def _run_step(job: dict) -> str:
    return "\n".join(
        step["run"]
        for step in job["steps"]
        if "run" in step and "pytest" in step["run"]
    )


def _deselected(script: str) -> set[str]:
    return set(re.findall(r'--deselect\s+"?([^"\s\\]+)"?', script))


def _selected_nodeids(script: str) -> set[str]:
    """Explicit node ids passed as positional arguments."""
    return set(re.findall(r'"(tests/[^"]+::[^"]+)"', script))


@pytest.mark.unit
def test_quick_job_deselections_still_run_somewhere() -> None:
    """Anything dropped from the PR job must run in the scheduled one."""
    jobs = _jobs()
    dropped = _deselected(_run_step(jobs["quick"]))
    still_run = _selected_nodeids(_run_step(jobs["expensive"]))

    orphaned = {
        item
        for item in dropped
        if item not in _CANNOT_RUN_IN_CI
        and not any(item in nodeid or nodeid in item for nodeid in still_run)
    }
    assert not orphaned, (
        "deselected from the quick job but not run by the expensive job, so these "
        f"now run in no workflow at all: {sorted(orphaned)}"
    )


@pytest.mark.unit
def test_expensive_job_is_not_on_pull_requests() -> None:
    """The expensive job must stay off PRs, or every PR pays ~10 minutes."""
    condition = _jobs()["expensive"]["if"]
    assert "schedule" in condition
    assert "workflow_dispatch" in condition
    assert "pull_request" not in condition


@pytest.mark.unit
def test_workflow_does_not_disable_mmore() -> None:
    """SKIP_MMORE must stay unset: it un-registers the RAG tools.

    ``RAGAgent`` builds no RAG tools when ``SKIP_MMORE`` is true, so the nine
    ``test_rag_agent`` cases asserting tool presence fail with
    ``KeyError: 'list_documents'``. The e2e workflow does set it, for the
    opposite reason, which makes this an easy thing to copy across by mistake.
    """
    data = yaml.safe_load(_WORKFLOW.read_text())
    envs = [data.get("env") or {}]
    for job in data["jobs"].values():
        envs.append(job.get("env") or {})
        envs.extend(step.get("env") or {} for step in job["steps"])

    setting_it = [env for env in envs if "SKIP_MMORE" in env]
    assert not setting_it, f"SKIP_MMORE is set in slow-tests.yml: {setting_it}"
