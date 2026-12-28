"""The compose wrapper must not hide a papers folder set in ``.env``.

Compose gives a shell variable priority over ``.env``. The wrapper used to
export ``PAPERS_SOURCE_DIR=./papers`` whenever the shell had none, so a path
set only in ``.env``, as the docs tell users to, never reached the mount.

Each test runs a copy of the wrapper in a temporary folder, with a stand-in
``docker`` that reports the value Compose would receive from the shell.
"""

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

WRAPPER = Path(__file__).resolve().parents[2] / "docker-compose-wrapper.sh"

FAKE_DOCKER = """#!/bin/bash
if [ -n "${PAPERS_SOURCE_DIR+set}" ]; then
    echo "shell value: [$PAPERS_SOURCE_DIR]"
else
    echo "shell value: none"
fi
"""


def run_wrapper(tmp_path, env_file=None, shell_value=None):
    """Run the wrapper in ``tmp_path`` and return its output."""
    project = tmp_path / "project"
    project.mkdir()
    shutil.copy(WRAPPER, project / WRAPPER.name)
    if env_file is not None:
        (project / ".env").write_text(env_file)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text(FAKE_DOCKER)
    docker.chmod(docker.stat().st_mode | stat.S_IEXEC)

    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(tmp_path / "home"),
    }
    if shell_value is not None:
        env["PAPERS_SOURCE_DIR"] = shell_value
    result = subprocess.run(
        ["bash", str(project / WRAPPER.name), "up", "-d"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return result.stdout


@pytest.fixture
def papers(tmp_path):
    folder = tmp_path / "my papers"
    folder.mkdir()
    return folder


@pytest.mark.unit
@pytest.mark.parametrize(
    "line",
    [
        "PAPERS_SOURCE_DIR={path}",
        'PAPERS_SOURCE_DIR="{path}"',
        "PAPERS_SOURCE_DIR='{path}'",
        "export PAPERS_SOURCE_DIR={path}",
        "PAPERS_SOURCE_DIR={path}   # the lab's share",
        "PAPERS_SOURCE_DIR=/somewhere/else\nPAPERS_SOURCE_DIR={path}",
    ],
    ids=["plain", "double-quoted", "single-quoted", "export", "comment", "last-wins"],
)
def test_a_folder_set_in_the_env_file_is_left_to_compose(tmp_path, papers, line):
    env_file = "OTHER=1\n" + line.format(path=papers) + "\nMORE=2\n"

    out = run_wrapper(tmp_path, env_file=env_file)

    assert "shell value: none" in out
    assert f"Using papers directory: {papers}" in out
    assert "WARNING" not in out


@pytest.mark.unit
def test_a_missing_folder_in_the_env_file_falls_back_with_a_warning(tmp_path):
    missing = tmp_path / "not-mounted"

    out = run_wrapper(tmp_path, env_file=f"PAPERS_SOURCE_DIR={missing}\n")

    assert f"PAPERS_SOURCE_DIR is set to '{missing}' but path does not exist" in out
    assert "shell value: [./papers]" in out
    assert "Using papers directory: ./papers" in out


@pytest.mark.unit
def test_the_shell_value_wins_over_the_env_file(tmp_path, papers):
    other = tmp_path / "other"
    other.mkdir()

    out = run_wrapper(
        tmp_path, env_file=f"PAPERS_SOURCE_DIR={other}\n", shell_value=str(papers)
    )

    assert f"shell value: [{papers}]" in out
    assert f"Using papers directory: {papers}" in out


@pytest.mark.unit
def test_a_missing_shell_folder_falls_back_with_a_warning(tmp_path):
    out = run_wrapper(tmp_path, shell_value=str(tmp_path / "not-mounted"))

    assert "WARNING" in out
    assert "shell value: [./papers]" in out


@pytest.mark.unit
@pytest.mark.parametrize("env_file", [None, "OTHER=1\n", "# PAPERS_SOURCE_DIR=/x\n"])
def test_with_no_folder_set_compose_uses_its_default(tmp_path, env_file):
    out = run_wrapper(tmp_path, env_file=env_file)

    assert "shell value: none" in out
    assert "Using papers directory: ./papers" in out
    assert "WARNING" not in out


@pytest.mark.unit
def test_a_home_relative_folder_is_found(tmp_path):
    (tmp_path / "home" / "Papers").mkdir(parents=True)

    out = run_wrapper(tmp_path, env_file="PAPERS_SOURCE_DIR=~/Papers\n")

    assert "shell value: none" in out
    assert "WARNING" not in out


@pytest.mark.unit
def test_the_mmore_files_are_still_created(tmp_path):
    run_wrapper(tmp_path)

    mmore = tmp_path / "project" / "data" / "mmore"
    assert (mmore / "index" / "mmore.db").is_file()
    assert (mmore / "index-eval" / "mmore.db").is_file()
    assert (mmore / "cache").is_dir()
