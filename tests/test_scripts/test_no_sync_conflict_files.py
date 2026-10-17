"""Guards that no sync-conflict duplicate is tracked.

This checkout lives under ``~/Desktop``, which macOS may sync, and duplicates
named ``<base> 2.<ext>`` appear in it. They showed up inside ``paper_data/``
twice while that bundle was being assembled -- 369, then another 198 -- and the
first batch reached a commit before anyone noticed. Each was byte-identical to
its base file, so nothing was lost by deleting them, but a published bundle with
198 duplicate programs in it misrepresents what the agents wrote.

A ``.gitignore`` rule stops ``git add`` from picking them up; this is the second
line of defence, for a ``git add -f`` or a rule that gets edited later. The same
pattern once produced a ``.git/refs/heads/main 2`` with a null SHA, which broke
every ``git fetch`` until it was removed, so the duplicates are not confined to
the worktree.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]

# "foo 2.py", "foo 3.tar.gz" -- a space, a small integer, then an extension.
_CONFLICT = re.compile(r" [23]\.[A-Za-z0-9.]+$")


@pytest.mark.unit
def test_no_tracked_sync_conflict_duplicates() -> None:
    tracked = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\0")
    offenders = [f for f in tracked if f and _CONFLICT.search(f)]
    assert not offenders, "sync-conflict duplicates are tracked:\n" + "\n".join(
        f"  {f}" for f in offenders
    )


@pytest.mark.unit
def test_the_pattern_matches_what_macos_actually_produces() -> None:
    assert _CONFLICT.search("outputs/cgan_candidate_20260714_130704_300_1 2.py")
    assert _CONFLICT.search("refs/heads/main 2.pack")
    # ...and leaves ordinary names alone, including ones ending in a digit.
    assert _CONFLICT.search("benchmarks/problems/beams2d/generate_prompts.py") is None
    assert _CONFLICT.search("templates/cgan_cnn_2d/cgan_cnn_2d.py") is None
