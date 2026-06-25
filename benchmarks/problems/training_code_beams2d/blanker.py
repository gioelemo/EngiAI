"""Single-source region blanker for the training-code-generation benchmark.

One region-tagged training file drives every difficulty tier
(extension_report.pdf sections 2-3, kickoff-plan improvement: "single-source
AST blanker"). The tagged file marks structural regions with paired
``# REGION <id>`` / ``# END <id>`` comments. Given a set of region IDs to
blank, :func:`blank` replaces each marked span with a ``# BLANK <id>`` marker
(carrying a tier/verbosity-specific contract) plus a ``<fill here>``
placeholder, preserving indentation, and strips the marker comments from the
regions that stay intact.

Why this design
---------------
Authoring four hand-written blanked files (T2/T3/T4/T5) drifts: a rename in one
that isn't mirrored in the others silently breaks a tier. Driving all tiers
from one tagged source means a tier is "pick a region set", and the contract
validator's cross-file invariants only have to hold for a single artifact.

AST-aware
---------
The blanker parses the source with :mod:`ast` to guarantee two things before
emitting anything:

  1. the whole tagged source is valid Python (markers are comments, so they
     never affect parsing -- a parse failure means the source-of-truth itself
     is broken), and
  2. every region's content parses as a standalone statement sequence once
     dedented -- a best-effort guard against a marker splitting a statement
     in half. (It catches the common cases; a fragment that happens to parse
     on its own, e.g. a trailing-comma tuple, can still slip through, so the
     filled result is also checked by ``contract_validator.py``.)

The emitted blanked file is intentionally *not* valid Python -- it contains
``<fill here>`` placeholders. That's the point: the agent fills them.

Contracts
---------
Contracts are passed in by the caller (``generate_prompts.py``) rather than
baked into the source, because the same region carries a terse contract in one
prompt style and a verbose one in another. The source-of-truth is
verbosity-agnostic.
"""

from __future__ import annotations

import ast
import re
import textwrap
from dataclasses import dataclass

_REGION_RE = re.compile(r"^(?P<indent>[ \t]*)#\s*REGION\s+(?P<id>\S+)\s*$")
_END_RE = re.compile(r"^[ \t]*#\s*END\s+(?P<id>\S+)\s*$")

_RULE_WIDTH = 56
_DEFAULT_FILL = "<fill here>"


class BlankerError(ValueError):
    """Raised when the tagged source or the requested region set is invalid."""


@dataclass(frozen=True)
class RegionSpan:
    """Line span of one ``# REGION <id>`` / ``# END <id>`` pair.

    ``start`` and ``end`` are 0-based indices into the source's line list and
    point at the marker comment lines themselves. The region's *content* is the
    lines strictly between them: ``lines[start + 1 : end]``.
    """

    region_id: str
    indent: str
    start: int
    end: int


def parse_regions(source: str) -> dict[str, RegionSpan]:
    """Return ``{region_id: RegionSpan}`` for every marker pair in ``source``.

    Regions must be flat (no nesting), balanced (every REGION has a matching
    END), uniquely named, and properly ordered (an END matches the currently
    open REGION). Violations raise :class:`BlankerError`.
    """
    lines = source.splitlines()
    spans: dict[str, RegionSpan] = {}
    open_region: tuple[str, str, int] | None = None

    for idx, line in enumerate(lines):
        region_match = _REGION_RE.match(line)
        if region_match:
            rid = region_match.group("id")
            if open_region is not None:
                raise BlankerError(
                    f"nested REGION '{rid}' inside still-open '{open_region[0]}' "
                    f"(line {idx + 1}); regions must be flat"
                )
            if rid in spans:
                raise BlankerError(f"duplicate REGION id '{rid}' (line {idx + 1})")
            open_region = (rid, region_match.group("indent"), idx)
            continue

        end_match = _END_RE.match(line)
        if end_match:
            rid = end_match.group("id")
            if open_region is None:
                raise BlankerError(f"END '{rid}' (line {idx + 1}) with no open REGION")
            open_id, open_indent, open_start = open_region
            if rid != open_id:
                raise BlankerError(
                    f"END '{rid}' (line {idx + 1}) does not match open REGION "
                    f"'{open_id}'"
                )
            spans[rid] = RegionSpan(rid, open_indent, open_start, idx)
            open_region = None

    if open_region is not None:
        raise BlankerError(f"unclosed REGION '{open_region[0]}'")
    return spans


def available_regions(source: str) -> set[str]:
    """Return the set of region IDs declared in ``source``."""
    return set(parse_regions(source))


def _validate_source(source: str, spans: dict[str, RegionSpan]) -> None:
    """AST checks: the source parses, and each region wraps whole statements."""
    try:
        ast.parse(source)
    except SyntaxError as e:
        raise BlankerError(f"tagged source is not valid Python: {e}") from e

    lines = source.splitlines()
    for span in spans.values():
        content = "\n".join(lines[span.start + 1 : span.end])
        if not content.strip():
            continue  # an empty region is allowed (degenerate, blank-to-nothing)
        # Parse the region inside a dummy function scope. Many regions are
        # method bodies that contain `return` (e.g. a forward pass), which is
        # illegal at module scope -- wrapping makes those valid while a marker
        # that genuinely splits a statement (e.g. a dangling `1 +`) still fails
        # to parse. A function body is a superset of the statements a region
        # can legitimately hold (the source never uses `import *`).
        probe = "def _region_probe():\n" + textwrap.indent(
            textwrap.dedent(content), "    "
        )
        try:
            ast.parse(probe)
        except SyntaxError as e:
            raise BlankerError(
                f"region '{span.region_id}' does not wrap a complete statement "
                f"sequence (a marker likely splits a statement): {e}"
            ) from e


def _blank_block(span: RegionSpan, contract: str | None, fill_marker: str) -> list[str]:
    """Render the replacement lines for a blanked region, at its indentation."""
    indent = span.indent
    rule = f"{indent}# {'=' * _RULE_WIDTH}"
    block = [rule, f"{indent}# BLANK {span.region_id}"]
    if contract:
        block.extend(
            f"{indent}# {raw}" if raw else f"{indent}#" for raw in contract.splitlines()
        )
    block.append(rule)
    block.append(f"{indent}{fill_marker}")
    return block


def blank(
    source: str,
    regions_to_blank: set[str] | frozenset[str],
    contracts: dict[str, str] | None = None,
    *,
    fill_marker: str = _DEFAULT_FILL,
    strip_regions: set[str] | frozenset[str] = frozenset(),
) -> str:
    """Blank the given regions in ``source`` and return the resulting text.

    - Regions in ``regions_to_blank`` are replaced by a ``# BLANK <id>`` marker
      block (with the region's ``contracts[id]`` text, if provided) + a
      ``fill_marker`` line, at the region's indentation.
    - Regions in ``strip_regions`` are removed ENTIRELY (their content and their
      ``# REGION`` / ``# END`` markers), as if they were never in the source.
      Used for regions that exist in the source-of-truth only for *some* tiers
      (e.g. the functional ``B9.sample`` adapter): the tiers that don't author
      the sampler strip it so their blanked template is byte-identical to a
      source without the region at all.
    - Regions left intact (neither blanked nor stripped) have their
      ``# REGION`` / ``# END`` marker comments stripped, keeping their code.
    - Lines outside any region are emitted verbatim.

    Raises :class:`BlankerError` if the source is invalid Python, a region's
    content isn't statement-aligned, ``regions_to_blank``/``strip_regions`` names
    a region that doesn't exist, or the two sets overlap (a region can't be both
    blanked and stripped).
    """
    contracts = contracts or {}
    spans = parse_regions(source)
    _validate_source(source, spans)

    blank_set = set(regions_to_blank)
    strip_set = set(strip_regions)
    unknown = (blank_set | strip_set) - set(spans)
    if unknown:
        raise BlankerError(
            f"unknown region(s): {sorted(unknown)}; available: {sorted(spans)}"
        )
    overlap = blank_set & strip_set
    if overlap:
        raise BlankerError(
            f"region(s) {sorted(overlap)} are in both regions_to_blank and "
            "strip_regions; a region can be blanked or stripped, not both"
        )

    start_map = {span.start: span for span in spans.values()}
    lines = source.splitlines()

    out: list[str] = []
    i = 0
    while i < len(lines):
        span = start_map.get(i)
        if span is None:
            out.append(lines[i])
            i += 1
            continue
        if span.region_id in strip_set:
            pass  # remove the region entirely (content + markers)
        elif span.region_id in blank_set:
            out.extend(_blank_block(span, contracts.get(span.region_id), fill_marker))
        else:
            # Keep the region's code, drop its REGION/END marker comments.
            out.extend(lines[span.start + 1 : span.end])
        i = span.end + 1

    blanked = "\n".join(out)
    if source.endswith("\n"):
        blanked += "\n"
    return blanked
