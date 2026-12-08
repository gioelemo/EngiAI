"""Every install of the project's dependencies goes through ``uv.lock``.

Before the lock, each install resolved ``pyproject.toml``'s ranges on its own:
a Docker image built a day after a CI run already differed from it in seven
packages, and a Mac whose packages pip never upgraded differed in 181, numpy,
scipy and diffusers among them. CI, the chatbot image and ``make install`` now
install the versions ``uv.lock`` pins. These tests keep it that way: an install
that goes back to resolving the ranges itself still works, so nothing else
would notice.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
import yaml
from packaging.specifiers import SpecifierSet

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
ACTION = REPO_ROOT / ".github" / "actions" / "install-locked" / "action.yml"
INSTALL_ACTION = "./.github/actions/install-locked"

# Every job that installs the project's dependencies.
INSTALLING_JOBS = [
    ("test.yml", "linux-test"),
    ("e2e.yml", "e2e"),
    ("slow-tests.yml", "quick"),
    ("slow-tests.yml", "expensive"),
]


def _jobs(workflow: str) -> dict:
    return yaml.safe_load((WORKFLOWS / workflow).read_text())["jobs"]


@pytest.mark.unit
@pytest.mark.parametrize(("workflow", "job"), INSTALLING_JOBS)
def test_ci_jobs_install_through_the_locked_action(workflow: str, job: str) -> None:
    steps = _jobs(workflow)[job]["steps"]

    assert any(step.get("uses") == INSTALL_ACTION for step in steps), (
        f"{workflow}:{job} no longer installs through {INSTALL_ACTION}"
    )


@pytest.mark.unit
def test_no_workflow_installs_the_project_from_its_ranges() -> None:
    """``pip install -e .[all]`` and the like resolve pyproject.toml, not the lock."""
    unlocked = re.compile(r"pip install[^\n]*(?:-e \.|\"?\.\[)")
    offenders = [
        path.name
        for path in sorted(WORKFLOWS.glob("*.y*ml"))
        if unlocked.search(path.read_text())
    ]

    assert not offenders, f"these install from pyproject.toml's ranges: {offenders}"


@pytest.mark.unit
def test_ci_refuses_a_stale_lock() -> None:
    assert "uv export --locked" in ACTION.read_text()


@pytest.mark.unit
def test_the_image_and_make_install_use_the_lock() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text()
    makefile = (REPO_ROOT / "Makefile").read_text()

    assert re.search(r"^COPY pyproject\.toml uv\.lock \./$", dockerfile, re.MULTILINE)
    assert "uv export --frozen" in dockerfile
    assert "uv export --locked" in makefile
    assert re.search(r"^install:.*\n\t\$\(call install-locked,", makefile, re.MULTILINE)


@pytest.mark.unit
def test_ci_and_the_image_run_one_uv_within_the_required_version() -> None:
    """A newer uv may write the lock differently, so the two installs must agree."""
    action = re.findall(r"uv==(\d+\.\d+\.\d+)", ACTION.read_text())
    image = re.findall(
        r"ghcr\.io/astral-sh/uv:(\d+\.\d+\.\d+)", (REPO_ROOT / "Dockerfile").read_text()
    )
    required = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["tool"]["uv"][
        "required-version"
    ]

    assert len(set(action)) == 1, f"the install action pins uv {action}"
    assert image == action, f"the Dockerfile copies uv {image}, CI installs {action}"
    assert action[0] in SpecifierSet(required), (
        f"uv {action[0]} does not satisfy [tool.uv] required-version {required!r}"
    )


@pytest.mark.unit
def test_a_release_updates_the_lock_with_the_uv_ci_runs() -> None:
    """The release commit carries uv.lock with the version it stamps.

    uv.lock records the project's own version and CI installs with --locked, so
    a release that bumps pyproject.toml alone fails every later job, as v2.21.5
    did. The PSR action's container has no uv, so build_command installs one; a
    different uv may write the lock differently, so it must be CI's.
    """
    psr = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["tool"][
        "semantic_release"
    ]
    build = psr["build_command"]
    action = re.findall(r"uv==(\d+\.\d+\.\d+)", ACTION.read_text())

    assert re.findall(r"uv==(\d+\.\d+\.\d+)", build) == action[:1]
    assert 'uv lock --upgrade-package "$PACKAGE_NAME"' in build
    assert "git add uv.lock" in build


@pytest.mark.unit
def test_the_lock_records_the_projects_version() -> None:
    """Fails locally on the mismatch that otherwise surfaces only in CI's --locked."""
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text())
    entry = next(p for p in lock["package"] if p["name"] == project["name"])

    assert entry["version"] == project["version"]


# The uv Dependabot's update jobs ran, from their log on 2026-11-25. They refuse
# every update when [tool.uv] required-version excludes it.
DEPENDABOT_UV = "0.13.7"


@pytest.mark.unit
def test_dependabots_uv_meets_the_required_version() -> None:
    """With the floor at 0.13.10, Dependabot updated nothing, and said so only in Actions."""
    required = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["tool"]["uv"][
        "required-version"
    ]

    assert DEPENDABOT_UV in SpecifierSet(required), (
        f"Dependabot runs uv {DEPENDABOT_UV}, which required-version {required!r} "
        "refuses: every Dependabot update would fail with tool_version_not_supported"
    )


@pytest.mark.unit
def test_dependabot_updates_the_lock() -> None:
    """Its "pip" ecosystem bumps pyproject.toml alone, which CI then refuses."""
    updates = yaml.safe_load((REPO_ROOT / ".github" / "dependabot.yml").read_text())[
        "updates"
    ]
    root = [u["package-ecosystem"] for u in updates if u["directory"] == "/"]

    assert "uv" in root
    assert "pip" not in root


@pytest.mark.unit
def test_the_lock_is_committed_for_the_supported_environments() -> None:
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text())
    environments = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["tool"][
        "uv"
    ]["environments"]

    def platforms(markers: list[str]) -> set[str]:
        return {p for m in markers for p in re.findall(r"sys_platform == '(\w+)'", m)}

    assert lock["package"], "uv.lock lists no packages"
    # uv drops the half of each marker that requires-python already implies,
    # so compare what they cover rather than their text.
    assert platforms(lock["supported-markers"]) == platforms(environments)
    assert all("< '3.14'" in m for m in lock["supported-markers"])


@pytest.mark.unit
def test_the_docs_build_ignores_the_projects_uv_settings() -> None:
    """[tool.uv] required-version refuses an older uv outright, as Vercel's is.

    The docs install docs/requirements.txt, not the lock, so the build runs uv
    without the project's settings; without that, every uv command in it fails.
    """
    script = (REPO_ROOT / "docs" / "build-vercel.sh").read_text()

    assert re.search(r"^export UV_NO_CONFIG=1$", script, re.MULTILINE)


@pytest.mark.unit
def test_the_docs_build_uses_the_projects_python() -> None:
    """The docs venv is pinned to requires-python's lower bound.

    Unpinned, uv picked the newest Python on Vercel's image (3.15), where a
    docs dependency had no wheel and its source build failed, so every
    deployment did.
    """
    script = (REPO_ROOT / "docs" / "build-vercel.sh").read_text()
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    lower = re.search(r">=\s*(\d+\.\d+)", pyproject["project"]["requires-python"])

    pinned = re.search(r'^PYTHON_VERSION="(\d+\.\d+)"$', script, re.MULTILINE)
    assert lower and pinned, "requires-python or PYTHON_VERSION not found"
    assert pinned.group(1) == lower.group(1)
    assert 'uv venv --python "$PYTHON_VERSION" "$VENV"' in script
