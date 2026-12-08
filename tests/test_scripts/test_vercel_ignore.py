"""docs/vercel-ignore.sh decides which Vercel deployments build the docs.

Vercel runs it as the Ignored Build Step: exit 0 skips the deployment, exit 1
builds it. Each test builds a small repository standing in for GitHub and a
shallow clone standing in for Vercel's checkout, then runs the script in the
clone as Vercel would.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "docs" / "vercel-ignore.sh"
BUILD, SKIP = 1, 0

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(
        shutil.which("git") is None or shutil.which("bash") is None,
        reason="needs git and bash",
    ),
]

_GIT_ENV = {
    "GIT_AUTHOR_NAME": "test",
    "GIT_AUTHOR_EMAIL": "test@example.org",
    "GIT_COMMITTER_NAME": "test",
    "GIT_COMMITTER_EMAIL": "test@example.org",
    "GIT_CONFIG_NOSYSTEM": "1",
}


def _git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, **_GIT_ENV},
    )
    return result.stdout.strip()


def _commit(repo: Path, path: str, text: str) -> str:
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    _git(repo, "add", path)
    _git(repo, "commit", "-q", "-m", f"change {path}")
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def origin(tmp_path: Path) -> Path:
    """The GitHub repository: main with a docs page and a test."""
    repo = tmp_path / "origin"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    # GitHub serves any reachable commit by its SHA; a local repository must be told to.
    _git(repo, "config", "uploadpack.allowReachableSHA1InWant", "true")
    _commit(repo, "docs/index.md", "docs\n")
    _commit(repo, "tests/test_x.py", "x = 1\n")
    return repo


def _vercel_checkout(origin: Path, branch: str, tmp_path: Path) -> Path:
    """A depth-1 clone of the branch, like Vercel's."""
    checkout = tmp_path / f"checkout-{branch}"
    subprocess.run(
        [
            "git",
            "clone",
            "-q",
            "--depth",
            "1",
            "--branch",
            branch,
            origin.as_uri(),
            str(checkout),
        ],
        check=True,
        capture_output=True,
        env={**os.environ, **_GIT_ENV},
    )
    return checkout


def _run(
    checkout: Path, repo_url: str, **vercel_env: str
) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("VERCEL_")}
    env.update(_GIT_ENV)
    env.update(vercel_env)
    env["DOCS_IGNORE_REPO_URL"] = repo_url
    # The exit code is the result under test, so a non-zero one must not raise.
    return subprocess.run(
        ["bash", str(SCRIPT)],
        check=False,
        cwd=checkout,
        env=env,
        capture_output=True,
        text=True,
    )


def _branch(origin: Path, name: str) -> None:
    _git(origin, "checkout", "-q", "-b", name, "main")


def test_production_always_builds(origin: Path, tmp_path: Path) -> None:
    checkout = _vercel_checkout(origin, "main", tmp_path)

    result = _run(checkout, origin.as_uri(), VERCEL_ENV="production")

    assert result.returncode == BUILD, result.stdout


def test_a_new_pull_request_touching_only_tests_skips(
    origin: Path, tmp_path: Path
) -> None:
    _branch(origin, "deps")
    _commit(origin, "tests/test_x.py", "x = 2\n")
    _commit(origin, "uv.lock", "lock\n")
    checkout = _vercel_checkout(origin, "deps", tmp_path)

    result = _run(checkout, origin.as_uri(), VERCEL_ENV="preview")

    assert result.returncode == SKIP, result.stdout


def test_a_new_pull_request_touching_a_docs_input_builds(
    origin: Path, tmp_path: Path
) -> None:
    _branch(origin, "feature")
    _commit(origin, "src/module.py", "def f():\n    return 1\n")
    checkout = _vercel_checkout(origin, "feature", tmp_path)

    result = _run(checkout, origin.as_uri(), VERCEL_ENV="preview")

    assert result.returncode == BUILD, result.stdout


def test_a_later_push_counts_every_commit_since_the_last_deployment(
    origin: Path, tmp_path: Path
) -> None:
    """Only tests changed in the newest commit, but docs changed after the last deployment."""
    _branch(origin, "feature")
    deployed = _git(origin, "rev-parse", "HEAD")
    _commit(origin, "docs/index.md", "more docs\n")
    _commit(origin, "tests/test_x.py", "x = 3\n")
    checkout = _vercel_checkout(origin, "feature", tmp_path)

    result = _run(
        checkout,
        origin.as_uri(),
        VERCEL_ENV="preview",
        VERCEL_GIT_PREVIOUS_SHA=deployed,
    )

    assert result.returncode == BUILD, result.stdout


def test_a_later_push_touching_only_tests_skips(origin: Path, tmp_path: Path) -> None:
    """The deployed commit is not in the depth-1 clone, so the script fetches it."""
    _branch(origin, "feature")
    deployed = _commit(origin, "docs/index.md", "more docs\n")
    _commit(origin, "tests/test_x.py", "x = 3\n")
    checkout = _vercel_checkout(origin, "feature", tmp_path)

    result = _run(
        checkout,
        origin.as_uri(),
        VERCEL_ENV="preview",
        VERCEL_GIT_PREVIOUS_SHA=deployed,
    )

    assert result.returncode == SKIP, result.stdout


def test_it_builds_when_it_cannot_decide(origin: Path, tmp_path: Path) -> None:
    _branch(origin, "deps")
    _commit(origin, "tests/test_x.py", "x = 2\n")
    checkout = _vercel_checkout(origin, "deps", tmp_path)

    result = _run(
        checkout,
        (tmp_path / "unreachable").as_uri(),
        VERCEL_ENV="preview",
        VERCEL_GIT_PREVIOUS_SHA="0" * 40,
    )

    assert result.returncode == BUILD, result.stdout


def test_vercel_runs_the_script() -> None:
    config = json.loads((REPO_ROOT / "vercel.json").read_text())

    assert config["ignoreCommand"] == "bash docs/vercel-ignore.sh"


def test_the_inputs_cover_what_the_docs_build_reads() -> None:
    """conf.py puts the root and services/ on sys.path; the pages show assets/ images."""
    script = SCRIPT.read_text()
    line = next(x for x in script.splitlines() if x.startswith("DOCS_INPUTS=("))
    inputs = set(line[len("DOCS_INPUTS=(") : -1].split())

    assert {"docs", "assets", "src", "services", "benchmarks", "config.py"} <= inputs
    assert {"vercel.json", ".vercelignore"} <= inputs
    assert all((REPO_ROOT / path).exists() for path in inputs)
