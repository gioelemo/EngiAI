"""A part's STL and STEP files: a cache, rebuilt from the stored spec when missing.

The database holds the truth (each version's spec); files only save a rebuild.
They live in ``outputs/cad/<part id>/``, named by the geometry they hold, so
versions with the same geometry share them (an undo builds nothing) and a
builder that would now build differently (``BUILDER_VERSION``) writes new
ones. The folder is nested on purpose: the chat looks for STL paths named in
answer text directly in ``outputs/``, and a part's files must not be shown by
that viewer as well as by the part card.

Files are written to a temporary name and moved into place, so a viewer that
reads one while it is being written never sees half a mesh.
"""

from __future__ import annotations

import logging
import re
import shutil
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from src.cad.designs import DesignSource

logger = logging.getLogger(__name__)

CAD_DIR = Path("outputs") / "cad"
_PART_ID = re.compile(r"^[0-9a-f]{32}$")


def part_dir(part_id: str, root: Path | None = None) -> Path:
    """The part's folder. ValueError for anything but a part id, which names a folder."""
    if not _PART_ID.match(part_id):
        msg = f"not a part id: {part_id!r}"
        raise ValueError(msg)
    return (root or CAD_DIR) / part_id


def geometry_key(spec: dict[str, Any]) -> str:
    """The key the files of this spec's geometry go under, with the builder as it is now."""
    from src.cad.builder import cad_geometry_key  # noqa: PLC0415
    from src.cad.spec import load_spec, resolve  # noqa: PLC0415

    return cad_geometry_key(resolve(load_spec(spec)))


def ensure_stl(
    part_id: str,
    spec: dict[str, Any],
    root: Path | None = None,
    solid: Any = None,
    designs: DesignSource | None = None,
) -> Path:
    """The preview mesh of ``spec``, built only if it is not on disk already.

    ``solid`` is the spec's solid when the caller has just built it, which saves
    building it again; ``designs`` are what a rebuild of a part made from an
    optimized design needs (the part store).
    """
    from src.cad.builder import build_part, write_stl  # noqa: PLC0415

    return _ensure(
        part_id,
        spec,
        ".stl",
        lambda path: write_stl(
            solid if solid is not None else build_part(spec, designs).solid, path
        ),
        root,
    )


def ensure_step(
    part_id: str,
    spec: dict[str, Any],
    root: Path | None = None,
    designs: DesignSource | None = None,
) -> Path:
    """The STEP of ``spec``, read back before it is kept, built only if it is missing."""
    from src.cad.builder import build_part, write_step  # noqa: PLC0415

    return _ensure(
        part_id,
        spec,
        ".step",
        lambda path: write_step(
            build_part(spec, designs).solid, path, str(spec["name"])
        ),
        root,
    )


def _ensure(
    part_id: str,
    spec: dict[str, Any],
    suffix: str,
    write: Callable[[Path], Any],
    root: Path | None,
) -> Path:
    folder = part_dir(part_id, root)
    path = folder / f"{geometry_key(spec)[:16]}{suffix}"
    if path.exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / f".{path.stem}.{uuid.uuid4().hex}{suffix}"
    try:
        write(partial)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def remove_part_files(part_ids: Iterable[str], root: Path | None = None) -> None:
    """Delete the parts' folders. Never raises: the rows they belong to are gone already."""
    for part_id in part_ids:
        try:
            shutil.rmtree(part_dir(part_id, root), ignore_errors=True)
        except ValueError:
            logger.warning("Not removing files for %r, which is not a part id", part_id)
