"""Tests for scripts/portability_probe.py.

The probe classifies an authored training script as transferring (clean 1-epoch
run on the target problem) or crashing (hardcoded shapes / missing symbols /
timeout). These use tiny synthetic scripts so the classification logic is pinned
without torch/engibench.
"""

from __future__ import annotations

import pytest

from scripts.portability_probe import (
    ProbeResult,
    _classify,
    _concise_error,
    probe_script,
)

_ARGPARSE = (
    "import argparse\n"
    "p = argparse.ArgumentParser()\n"
    "p.add_argument('--problem-id')\n"
    "p.add_argument('--n-epochs', type=int)\n"
    "p.add_argument('--seed', type=int)\n"
    "a = p.parse_args()\n"
)


def _write(tmp_path, name: str, body: str):
    path = tmp_path / name
    path.write_text(_ARGPARSE + body)
    return path


@pytest.mark.unit
def test_probe_classifies_transfer(tmp_path):
    """A script that parses the injected args and exits 0 -> transfers."""
    script = _write(tmp_path, "ok.py", "print(f'trained on {a.problem_id}')\n")
    r = probe_script(script, problem_id="photonics2d", timeout_s=30)
    assert isinstance(r, ProbeResult)
    assert r.transfers is True
    assert r.category == "transfers"
    assert r.error == ""


@pytest.mark.unit
def test_probe_classifies_hardcoded_shape_crash(tmp_path):
    """A shape-mismatch crash -> hardcoded-shape (the portability failure)."""
    script = _write(
        tmp_path,
        "bad.py",
        "raise RuntimeError('mat1 and mat2 shapes cannot be multiplied "
        "(28800x1 and 9216x256)')\n",
    )
    r = probe_script(script, problem_id="photonics2d", timeout_s=30)
    assert r.transfers is False
    assert r.category == "hardcoded-shape"
    assert "9216" in r.error


@pytest.mark.unit
def test_probe_classifies_broken_script(tmp_path):
    """A NameError (never ran even on beams) -> broken-script, not a portability
    failure."""
    script = _write(
        tmp_path, "broken.py", "print(torch.zeros(3))\n"
    )  # torch unimported
    r = probe_script(script, problem_id="photonics2d", timeout_s=30)
    assert r.transfers is False
    assert r.category == "broken-script"


@pytest.mark.unit
def test_probe_classifies_timeout(tmp_path):
    """A script that never finishes -> not transferring (timeout)."""
    script = _write(tmp_path, "slow.py", "import time\ntime.sleep(10)\n")
    r = probe_script(script, problem_id="photonics2d", timeout_s=1)
    assert r.transfers is False
    assert r.category == "timeout"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ("RuntimeError: mat1 and mat2 shapes cannot be multiplied", "hardcoded-shape"),
        ("RuntimeError: size mismatch, m1 [..], m2 [..]", "hardcoded-shape"),
        ("NameError: name 'torch' is not defined", "broken-script"),
        ("SyntaxError: unterminated string literal", "broken-script"),
        ("timeout >180s", "timeout"),
        ("KeyError: 'foo'", "other-crash"),
    ],
)
def test_classify_buckets(error, expected):
    assert _classify(False, error) == expected


@pytest.mark.unit
def test_concise_error_prefers_the_exception_line():
    stderr = (
        "Traceback (most recent call last):\n"
        '  File "x.py", line 5, in <module>\n'
        "ValueError: n_conds mismatch: expected 3 got 4\n"
    )
    assert (
        _concise_error(stderr, "") == "ValueError: n_conds mismatch: expected 3 got 4"
    )
