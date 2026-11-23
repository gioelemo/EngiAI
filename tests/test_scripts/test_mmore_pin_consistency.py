"""Guards that the MMORE upstream pin moves in lockstep across all six places.

Upstream publishes ``sha-<commit>-cpu`` and ``sha-<commit>-gpu`` as separate
tags, and this repo pins them independently: the CPU base in
``docker-compose.yml``, the GPU base in ``docker-compose.gpu.yml``, and both
again as ``MMORE_IMAGE`` / ``MMORE_IMAGE_GPU`` defaults in ``.env.example``.
The CPU base is a default twice more, in the Dockerfile's ``ARG`` (used by a
plain ``docker build``) and in ``make mmore-image-info``, which a bump runs to
check the digest. Six edit points, one bump.

Miss one and the failure is silent. The CPU service moves to the new upstream
build while the GPU service stays on the old one, or vice versa; both start
cleanly, both serve requests, and nothing at run time reports that the two RAG
paths are running different code. ``services/mmore/README.md`` already warns
that its step 5 is "easy to forget" -- this is the same hazard with twice the
surface, so it gets a test instead of a warning.

Also asserts no location uses an ``edge-*`` tag. Those move on every upstream
push to main, so a pin that resolves differently tomorrow is not a pin --
a rule ``docker-compose.yml`` and ``.env.example`` both state in prose.

Deliberately parses the files as text rather than importing a compose library
or rendering with ``docker compose config``: the point is to check what a human
edits, and the test has to run in CI where Docker is not available.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]

_IMAGE_RE = re.compile(r"ghcr\.io/epflight/mmore:(?P<tag>[A-Za-z0-9._-]+)")

# (label, file, the line that carries the pin, expected -cpu/-gpu suffix)
_PINS = [
    (
        "docker-compose.yml MMORE_BASE_IMAGE",
        "docker-compose.yml",
        "MMORE_BASE_IMAGE",
        "cpu",
    ),
    (
        "docker-compose.gpu.yml MMORE_BASE_IMAGE",
        "docker-compose.gpu.yml",
        "MMORE_BASE_IMAGE",
        "gpu",
    ),
    (".env.example MMORE_IMAGE", ".env.example", "MMORE_IMAGE=", "cpu"),
    (".env.example MMORE_IMAGE_GPU", ".env.example", "MMORE_IMAGE_GPU=", "gpu"),
    (
        "services/mmore/Dockerfile ARG MMORE_BASE_IMAGE",
        "services/mmore/Dockerfile",
        "ARG MMORE_BASE_IMAGE=",
        "cpu",
    ),
    ("Makefile mmore-image-info", "Makefile", "MMORE_IMAGE:-", "cpu"),
]


def _extract(filename: str, needle: str) -> str:
    """Return the mmore image tag on the first non-comment line containing ``needle``."""
    path = _ROOT / filename
    assert path.is_file(), (
        f"{filename} is missing; the MMORE pin procedure assumes it exists"
    )

    for raw in path.read_text().splitlines():
        line = raw.strip()
        if line.startswith("#") or needle not in line:
            continue
        match = _IMAGE_RE.search(line)
        if match:
            return match.group("tag")

    raise AssertionError(
        f"no ghcr.io/epflight/mmore pin found on a line containing {needle!r} in {filename}. "
        "If the variable was renamed, update _PINS here too -- otherwise this guard "
        "silently stops covering that file."
    )


@pytest.mark.unit
def test_all_pins_share_one_sha() -> None:
    """A bump must move every pin, or the CPU and GPU paths diverge silently."""
    found = {label: _extract(f, needle) for label, f, needle, _ in _PINS}
    shas = {label: tag.rsplit("-", 1)[0] for label, tag in found.items()}

    assert len(set(shas.values())) == 1, (
        "MMORE pins disagree; a bump missed at least one of the edit points:\n"
        + "\n".join(f"  {label}: {tag}" for label, tag in found.items())
        + "\nSee 'Bumping the pin' in services/mmore/README.md."
    )


@pytest.mark.unit
@pytest.mark.parametrize(("label", "filename", "needle", "variant"), _PINS)
def test_pin_uses_the_expected_variant(
    label: str, filename: str, needle: str, variant: str
) -> None:
    """The CPU locations must pin -cpu and the GPU location -gpu, not the reverse."""
    tag = _extract(filename, needle)
    assert tag.endswith(f"-{variant}"), (
        f"{label} pins {tag!r}, which is not a -{variant} tag. "
        "Pointing the GPU service at a CPU base (or vice versa) still starts and "
        "still serves requests -- it just silently loses the GPU."
    )


@pytest.mark.unit
@pytest.mark.parametrize(("label", "filename", "needle", "_variant"), _PINS)
def test_pin_is_not_a_moving_tag(
    label: str, filename: str, needle: str, _variant: str
) -> None:
    """`edge-*` tags move on every upstream push to main, so they are not pins.

    ``_variant`` is unused here -- this check is variant-agnostic -- but the
    parametrize set is shared with the test above, so it has to be accepted.
    """
    tag = _extract(filename, needle)
    assert not tag.startswith("edge-"), (
        f"{label} pins the moving tag {tag!r}. Pin a sha-* tag and record the digest "
        "in services/mmore/README.md."
    )
