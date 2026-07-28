"""Tests for scripts/portability_probe.py.

The probe control-runs each script on its source problem, then on the target, and
buckets the outcome (transfers / hardcoded-shape / ignores-problem-id /
broken-script / other-crash / timeout). These use tiny synthetic scripts -- which
accept the same flags the probe injects and branch on ``args.problem_id`` -- so the
classification logic is pinned without torch/engibench, plus golden tests for the
renderers (the actual paper output).
"""

from __future__ import annotations

import pytest

from scripts.portability_probe import (
    ProbeResult,
    _concise_error,
    _render_csv,
    _render_markdown,
    _shape_or_other,
    _tally,
    probe_script,
)

# A stub that accepts every flag the probe injects and exposes ``args`` so a body
# can branch on ``args.problem_id`` (which also makes _PROBLEM_ID_USE match).
_ARGPARSE = (
    "import argparse\n"
    "p = argparse.ArgumentParser()\n"
    "p.add_argument('--problem-id')\n"
    "p.add_argument('--n-epochs', type=int)\n"
    "p.add_argument('--seed', type=int)\n"
    "p.add_argument('--batch-size', type=int)\n"
    "p.add_argument('--sample-interval', type=int)\n"
    "p.add_argument('--n-cpu', type=int)\n"
    "p.add_argument('--track', action='store_true')\n"
    "p.add_argument('--save-model', action='store_true')\n"
    "args = p.parse_args()\n"
)


def _write(tmp_path, name: str, body: str):
    path = tmp_path / name
    path.write_text(_ARGPARSE + body)
    return path


def _probe(script):
    return probe_script(
        script, source_problem="beams2d", target_problem="photonics2d", timeout_s=30
    )


@pytest.mark.unit
def test_transfers_runs_on_both_and_uses_problem_id(tmp_path):
    script = _write(tmp_path, "ok.py", "print(f'ran {args.problem_id}')\n")
    r = _probe(script)
    assert isinstance(r, ProbeResult)
    assert r.category == "transfers"
    assert r.transfers is True
    assert r.source_ok and r.target_ok and r.uses_problem_id


@pytest.mark.unit
def test_ignores_problem_id_when_body_never_reads_it(tmp_path):
    """Runs cleanly but never references args.problem_id -> not a real transfer."""
    script = _write(tmp_path, "hardcoded.py", "print('trained beams no matter what')\n")
    r = _probe(script)
    assert r.category == "ignores-problem-id"
    assert r.target_ok is True
    assert r.uses_problem_id is False


@pytest.mark.unit
def test_hardcoded_shape_runs_on_source_crashes_on_target(tmp_path):
    """Clean on beams, shape-crash on photonics -> the portability failure."""
    body = (
        "if args.problem_id == 'photonics2d':\n"
        "    raise RuntimeError('mat1 and mat2 shapes cannot be multiplied "
        "(32x28800 and 9216x32)')\n"
        "print('ok')\n"
    )
    r = _probe(_write(tmp_path, "shape.py", body))
    assert r.category == "hardcoded-shape"
    assert r.source_ok is True and r.target_ok is False
    assert "9216" in r.error


@pytest.mark.unit
def test_broken_script_fails_even_on_source(tmp_path):
    """A NameError on both problems -> broken authoring, not a portability signal."""
    r = _probe(_write(tmp_path, "broken.py", "print(torch.zeros(3))\n"))
    assert r.category == "broken-script"
    assert r.source_ok is False


@pytest.mark.unit
def test_other_crash_when_target_error_is_not_a_shape(tmp_path):
    body = (
        "if args.problem_id == 'photonics2d':\n"
        "    raise KeyError('lambda3')\n"
        "print('ok')\n"
    )
    r = _probe(_write(tmp_path, "other.py", body))
    assert r.category == "other-crash"
    assert r.source_ok is True


@pytest.mark.unit
def test_exercise_flags_rejected_falls_back_to_core(tmp_path):
    """A script whose Args lack --sample-interval etc. is retried with core flags,
    not counted as a crash."""
    minimal = (
        "import argparse\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--problem-id')\n"
        "p.add_argument('--n-epochs', type=int)\n"
        "p.add_argument('--seed', type=int)\n"
        "args = p.parse_args()\n"
        "print(f'ran {args.problem_id}')\n"
    )
    path = tmp_path / "minimal.py"
    path.write_text(minimal)
    r = _probe(path)
    assert r.category == "transfers"
    assert r.source_ok and r.target_ok


@pytest.mark.unit
def test_timeout_on_control(tmp_path):
    script = _write(tmp_path, "slow.py", "import time\ntime.sleep(10)\n")
    r = probe_script(
        script, source_problem="beams2d", target_problem="photonics2d", timeout_s=1
    )
    assert r.category == "timeout"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ("RuntimeError: mat1 and mat2 shapes cannot be multiplied", "hardcoded-shape"),
        ("RuntimeError: size mismatch, m1 [..], m2 [..]", "hardcoded-shape"),
        ("KeyError: 'foo'", "other-crash"),
    ],
)
def test_shape_or_other(error, expected):
    assert _shape_or_other(error) == expected


@pytest.mark.unit
def test_concise_error_prefers_stderr_over_stdout():
    """A stdout progress line with 'error:' must not beat the real traceback."""
    stdout = "epoch 1 val_error: 0.31\n"
    stderr = "Traceback ...\nValueError: n_conds mismatch: expected 3 got 4\n"
    assert _concise_error(stderr, stdout).startswith("ValueError: n_conds")


# --- renderers (the actual paper output) ------------------------------------

_SAMPLE = [
    ProbeResult(
        "a.py", "transfers", 6.0, source_ok=True, target_ok=True, uses_problem_id=True
    ),
    ProbeResult(
        "b.py",
        "hardcoded-shape",
        5.0,
        source_ok=True,
        uses_problem_id=True,
        error="RuntimeError: mat1 shapes cannot be multiplied",
    ),
    ProbeResult("c.py", "broken-script", 0.1, error="SyntaxError: bad"),
]


@pytest.mark.unit
def test_tally_counts_categories():
    assert _tally(_SAMPLE) == {
        "transfers": 1,
        "hardcoded-shape": 1,
        "broken-script": 1,
    }


@pytest.mark.unit
def test_render_markdown_headline_and_rows():
    md = _render_markdown(_SAMPLE, "beams2d", "photonics2d")
    assert "**1/3 models transfer unchanged.**" in md
    assert "1 hardcoded-shape" in md and "1 broken-script" in md
    assert "beams2d-authored -> photonics2d" in md
    assert "`a.py`" in md and "✅ transfers" in md and "❌ hardcoded-shape" in md


@pytest.mark.unit
def test_render_csv_quotes_embedded_quotes():
    """A crash reason with a quote must not corrupt the row (csv.QUOTE_ALL)."""
    rows = [
        ProbeResult("x.py", "other-crash", 1.0, source_ok=True, error='KeyError: "foo"')
    ]
    import csv
    import io

    parsed = list(csv.DictReader(io.StringIO(_render_csv(rows))))
    assert len(parsed) == 1
    assert parsed[0]["name"] == "x.py"
    assert parsed[0]["error"] == 'KeyError: "foo"'
    assert parsed[0]["category"] == "other-crash"
