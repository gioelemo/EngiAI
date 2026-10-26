"""The validation patterns the Settings page and the tools share.

Checked here with Python's ``re``; the browser runs the same strings as
JavaScript, which ``tests/e2e`` covers. The defaults matter most: a field that
is ``required`` and whose own default fails its rule could never be saved.
"""

from __future__ import annotations

import re

import pytest

from src.utils.input_rules import (
    HOSTNAME_PATTERN,
    QUOTED_PATH_PATTERN,
    UNQUOTED_PATH_PATTERN,
    USERNAME_PATTERN,
    WANDB_NAME_PATTERN,
)


def _ok(pattern: str, value: str) -> bool:
    return re.search(pattern, value) is not None


@pytest.mark.unit
@pytest.mark.parametrize(
    "value", ["euler.ethz.ch", "login-1.cluster.example.com", "localhost", "a"]
)
def test_hostnames_accepted(value: str) -> None:
    assert _ok(HOSTNAME_PATTERN, value)


@pytest.mark.unit
@pytest.mark.parametrize(
    "value",
    ["bad host", "-leading.dash", "trailing.dot.", "host;rm -rf", "user@host", ""],
)
def test_hostnames_refused(value: str) -> None:
    assert not _ok(HOSTNAME_PATTERN, value)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("value", "ok"),
    [("gmolinari", True), ("first_last-2", True), ("a b", False), ("x;y", False)],
)
def test_usernames(value: str, ok: bool) -> None:
    assert _ok(USERNAME_PATTERN, value) is ok


@pytest.mark.unit
@pytest.mark.parametrize(
    ("value", "ok"),
    [
        ("engiopt", True),  # the project default
        ("gioelemo-ethz", True),
        ("engiopt-clean-100", True),
        ("team.name_2", True),
        ("my project", False),
        ('evil"; rm -rf /', False),
    ],
)
def test_wandb_names(value: str, ok: bool) -> None:
    assert _ok(WANDB_NAME_PATTERN, value) is ok


@pytest.mark.unit
@pytest.mark.parametrize(
    ("value", "ok"),
    [
        ("~/venvs/engiai", True),  # the venv default
        ("$HOME/EngiOpt", True),  # the EngiOpt default
        ("${SCRATCH}/envs/engiai", True),
        ("/cluster/home/gmolinari/EngiOpt", True),
        ("venvs/engiai", False),  # relative: depends on where the job starts
        ("~/my venv", False),  # unquoted, so the space splits the command
        ("~/venv; rm -rf ~", False),
    ],
)
def test_unquoted_paths(value: str, ok: bool) -> None:
    """Paths the script uses bare: `source {venv}/bin/activate`, `cd {project}`."""
    assert _ok(UNQUOTED_PATH_PATTERN, value) is ok


@pytest.mark.unit
@pytest.mark.parametrize(
    ("value", "ok"),
    [
        ("$SCRATCH/logs", True),  # the logs default
        ("$SCRATCH/models", True),  # the HF cache default
        ("$SCRATCH/datasets", True),  # the HF datasets default
        ("$HOME/logs", True),
        ("/cluster/scratch/gmolinari/my logs", True),  # quoted: spaces are fine
        ("~/logs", False),  # inside quotes ~ is not expanded
        ("logs", False),
        ('$SCRATCH/logs"; rm -rf ~', False),
    ],
)
def test_quoted_paths(value: str, ok: bool) -> None:
    """Paths the script wraps in quotes: `mkdir -p "{logs_dir}"` and the HF exports."""
    assert _ok(QUOTED_PATH_PATTERN, value) is ok
