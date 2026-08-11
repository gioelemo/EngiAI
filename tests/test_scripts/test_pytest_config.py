"""Guards that pytest's marker/config strictness is actually *enforced*.

``--strict-markers`` and ``--strict-config`` are silently inert when passed via
``addopts`` on pytest 9: the flags set ``config.option.strict_markers``, but the
collection-time check reads ``config.getini("strict_markers")``, which stays unset.
The suite then runs green with a typo'd marker, and the only signal is a
``PytestUnknownMarkWarning`` buried in the warnings summary.

Typed on the command line the same flags *do* error, which is what makes the
``addopts`` form so easy to trust by mistake.

The two forms are mutually exclusive across the 8/9 boundary -- on pytest 8 the ini
keys are unknown options and only ``addopts`` enforces; on pytest 9 it is the exact
reverse -- so the ``test`` extra pins ``pytest>=9.0``.

**These assert behaviour, not declaration.** Asserting ``getini("strict_markers") is
True`` would reproduce the very bug being fixed one layer up: the whole premise here
is that a setting can read as configured and still not be enforced. So each test
spawns a child pytest over a throwaway file, pointed at *this repo's* pyproject.toml
via ``-c``, and asserts what actually happens. If a future pytest moves the mechanism
again, these fail instead of staying green while markers go unvalidated.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_PYPROJECT = _ROOT / "pyproject.toml"


def _run_child_pytest(
    tmp_path: Path, body: str, *extra_args: str
) -> subprocess.CompletedProcess[str]:
    """Run a child pytest over ``body`` using this repo's pyproject as its config.

    ``-c`` makes the child read the real ``[tool.pytest.ini_options]`` block, so the
    settings under test are the project's own rather than a synthetic fixture's. The
    probe file lives outside the repo, so the project ``conftest.py`` is not loaded
    and cannot influence the result.
    """
    probe = tmp_path / "test_probe.py"
    probe.write_text(body, encoding="utf-8")
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(_PYPROJECT),
            "--rootdir",
            str(_ROOT),
            "-p",
            "no:cacheprovider",
            *extra_args,
            str(probe),
            "-q",
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        # A non-zero exit is the expected outcome in two of the three tests.
        check=False,
    )


def _output(result: subprocess.CompletedProcess[str]) -> str:
    """Both streams: pytest reports marker errors on stdout, config errors on stderr."""
    return result.stdout + result.stderr


_UNREGISTERED = """
import pytest

@pytest.mark.definitely_not_a_registered_marker
def test_probe():
    pass
"""

_REGISTERED = """
import pytest

@pytest.mark.unit
def test_probe():
    pass
"""


@pytest.mark.unit
def test_unregistered_marker_fails_collection(tmp_path):
    """The point of strict_markers: a typo must stop the run, not warn."""
    result = _run_child_pytest(tmp_path, _UNREGISTERED)
    assert result.returncode != 0, (
        "an unregistered marker was accepted -- marker strictness is not in "
        f"effect.\noutput:\n{_output(result)}"
    )
    assert "not found in `markers`" in _output(result), (
        f"failed, but not for the marker reason.\noutput:\n{_output(result)}"
    )


@pytest.mark.unit
def test_registered_marker_still_passes(tmp_path):
    """Positive control: strictness must not reject the markers we do register."""
    result = _run_child_pytest(tmp_path, _REGISTERED)
    assert result.returncode == 0, (
        f"a registered marker was rejected.\noutput:\n{_output(result)}"
    )


@pytest.mark.unit
def test_unknown_ini_option_is_an_error(tmp_path):
    """The point of strict_config: a misspelled ini key must not be shrugged off."""
    result = _run_child_pytest(tmp_path, _REGISTERED, "-o", "zzz_bogus_ini_option=1")
    assert result.returncode != 0, (
        "an unknown ini option was accepted -- strict_config is not in effect.\n"
        f"output:\n{_output(result)}"
    )
    assert "Unknown config option" in _output(result), (
        f"failed, but not for the config reason.\noutput:\n{_output(result)}"
    )


@pytest.mark.unit
def test_every_marker_the_suite_applies_is_registered(pytestconfig):
    """The markers auto-applied by ``conftest`` must appear in the registry.

    ``pytest_collection_modifyitems`` adds markers programmatically, after the
    point where ``strict_markers`` validates decorators -- so those additions are
    *not* covered by the tests above and need checking here.
    """
    registered = {
        line.split(":", 1)[0].strip() for line in pytestconfig.getini("markers")
    }
    assert {"unit", "integration", "slow", "e2e"} <= registered
