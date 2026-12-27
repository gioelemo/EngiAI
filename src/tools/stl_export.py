"""
STL export utilities for beam design arrays.

Converts topology designs (numpy arrays) into watertight STL meshes with
xeltofab: 2D designs through its extruder, 3D designs through its
marching-cubes pipeline. Suitable for 3D printing or CAD.
"""

import functools
import logging
import math
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from langchain_core.tools import tool

from src.tools.engibench import _build_versioned_path

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import trimesh

# ``trimesh`` (~0.45 s: scipy.spatial + scipy.optimize + networkx), ``xeltofab``
# (skimage) and ``scipy.ndimage`` are imported lazily. This module is on the
# startup path of every agent (``src.tools.__init__`` re-exports
# ``convert_design_to_stl``), but none of these are needed until an STL is
# actually exported.
#
# Their presence is still checked here, at import, because convert_design_to_stl
# wraps its whole body in `except Exception -> {"success": False}`. Without this
# guard a missing hard dependency would not crash: it would be reported as an
# ordinary tool failure, and the benchmark scorer reads that same `success` flag
# as the agent's score. A misconfigured environment would then produce a full
# run of success_rate=0.0 that looks exactly like genuine agent failure.
# find_spec does not execute the module, so all three checks together cost well
# under a millisecond.
#
# One honest caveat: the scipy check probes the top-level package while the
# deferred import is scipy.ndimage. Probing the submodule would import scipy and
# defeat the purpose, so a scipy present but missing ndimage would still reach
# the silent path. That is far less likely than the package being absent, which
# is why this guard makes the failure mode unlikely rather than impossible.
for _required in ("xeltofab", "trimesh", "scipy"):
    if find_spec(_required) is None:  # pragma: no cover - install-time guard
        _msg = (
            f"{_required} is required by src.tools.stl_export but is not "
            "installed. It is declared in pyproject.toml; this module imports it "
            "lazily, so the failure would otherwise surface as a silent tool "
            "error rather than a broken install."
        )
        raise ImportError(_msg)


def __getattr__(name: str) -> Any:
    """Lazily resolve the ``trimesh`` re-export (PEP 562).

    This serves *attribute access on the module object* only, i.e.
    ``src.tools.stl_export.trimesh`` from outside the module.
    It is not consulted for a bare ``trimesh`` name used inside this file: PEP
    562 hooks module attribute lookup, not global name resolution.

    So code added below must import trimesh inside its own function. Writing a
    bare ``trimesh.load_mesh(...)`` here would raise NameError, and the broad
    ``except Exception`` in convert_design_to_stl would report that as an
    ordinary tool failure -- which the benchmark scorer records as the agent's
    score. Same trap the find_spec guard above exists to close.
    """
    if name == "trimesh":
        import trimesh as _trimesh  # noqa: PLC0415

        return _trimesh
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def extrude_2d(  # noqa: PLR0913
    field: np.ndarray,
    thickness: float,
    *,
    field_type: Literal["density"] = "density",
    level: float | None = None,
    min_component_area: int = 0,
    smooth_sigma: float = 0.0,
    fill_holes: bool = False,
) -> "trimesh.Trimesh":
    """:func:`xeltofab.extrude_2d`, with the part over whole pixels, row 0 on top.

    The outline is :func:`outline_2d`'s, extruded by ``thickness``. Imported
    here rather than at module level so that importing this module does not
    import xeltofab/skimage, and a module attribute so the tests can patch it.
    """
    from xeltofab import extrude  # noqa: PLC0415

    if field.ndim != 2:  # noqa: PLR2004
        msg = f"field must be 2D, got shape {field.shape}"
        raise ValueError(msg)
    if thickness <= 0:
        msg = f"thickness must be positive, got {thickness}"
        raise ValueError(msg)
    polygons = outline_2d(
        field,
        field_type=field_type,
        level=level,
        min_component_area=min_component_area,
        smooth_sigma=smooth_sigma,
        fill_holes=fill_holes,
    )
    return extrude._build_prism_mesh(polygons, thickness=thickness)


def outline_2d(  # noqa: PLR0913
    field: np.ndarray,
    *,
    field_type: Literal["density"] = "density",
    level: float | None = None,
    min_component_area: int = 0,
    smooth_sigma: float = 0.0,
    fill_holes: bool = False,
) -> Any:
    """A 2D design's solid region as a shapely MultiPolygon, in pixel units.

    The outline every 2D export starts from: the STL's prism mesh, and the
    parametric CAD part's solid (``src/cad/designs.py``), so the CAD part and
    the printed part are the same shape.

    xeltofab clips its outline to the pixel centres, so a solid 100x50 design
    came out 99x49, every border member half a pixel thinner, and upside down:
    image row 0, the loaded edge of a beams2d design, at y=0. This runs
    xeltofab's own steps, so smoothing, fill_holes and min_component_area act
    exactly as they did, but traces the outline against void beyond the grid
    and clips it to the whole grid. A wall at the border then sits where an
    interior wall would: image pixel (r, c) spans [c, c+1] x [H-r-1, H-r] at
    level 0.5. Which side of the outline is solid it works out itself too
    (``_enclosed_region``).

    Those steps are private to xeltofab, which is safe only while pyproject pins
    it exactly.
    """
    from xeltofab import extrude  # noqa: PLC0415

    # xeltofab's own argument checks, so its errors read as they always have.
    if field.ndim != 2:  # noqa: PLR2004
        msg = f"field must be 2D, got shape {field.shape}"
        raise ValueError(msg)
    if smooth_sigma < 0:
        msg = f"smooth_sigma must be non-negative, got {smooth_sigma}"
        raise ValueError(msg)
    if min_component_area < 0:
        msg = f"min_component_area must be non-negative, got {min_component_area}"
        raise ValueError(msg)

    field = np.flipud(field)
    binary = extrude._build_binary(
        field,
        field_type=field_type,
        level=level,
        smooth_sigma=smooth_sigma,
        fill_holes=fill_holes,
        min_component_area=min_component_area,
    )
    signed = extrude._build_signed_field(
        field, binary, field_type=field_type, level=level, smooth_sigma=smooth_sigma
    )
    # xeltofab pads with min(field) - 1, which puts a border wall a third of a
    # pixel out at level 0.5; a density-0 pixel reads -level, as inside the grid.
    void = -(0.5 if level is None else level)
    padded = np.pad(signed, 1, constant_values=void)
    # Back from this pad (-1), then from pixel centres onto pixel edges (+0.5).
    contours = [contour - 0.5 for contour in extrude._trace_contours(padded)]
    height, width = binary.shape
    return _enclosed_region(contours, height=height + 1, width=width + 1)


def _enclosed_region(contours: list[np.ndarray], *, height: int, width: int) -> Any:
    """The region the traced contours enclose, clipped to the grid.

    This replaces xeltofab's ``_polygonize``, which pairs each hole with the
    smallest shell containing one point of it. That point can fall in an island
    inside the hole, which then gets the hole while the void around it is
    filled; and on a checkerboard, whose rings touch at saddle points, it can
    be a shell the hole only touches, where the union raises a GEOSException.
    Traced rings never cross, so the solid is where an odd number of them
    enclose a point, whichever ring is a hole of which. Everywhere else the two
    give the same shape.
    """
    from shapely.geometry import MultiPolygon, Polygon, box  # noqa: PLC0415
    from shapely.validation import make_valid  # noqa: PLC0415
    from xeltofab import extrude  # noqa: PLC0415

    traced = [contour for contour in contours if len(contour) >= 4]  # noqa: PLR2004
    rings = [make_valid(Polygon(contour)) for contour in traced]
    if not rings:
        msg = "no valid shell polygons after contour tracing"
        raise ValueError(msg)
    # shapely's symmetric_difference_all is deprecated as wrong; pairwise is not.
    region = functools.reduce(lambda a, b: a.symmetric_difference(b), rings)
    snapped = region.buffer(0).intersection(box(0, 0, width - 1, height - 1))
    polygons = extrude._collect_polygons(snapped)
    if not polygons:
        msg = "snapped geometry empty — no extrudable region"
        raise ValueError(msg)
    return MultiPolygon([extrude._orient_polygon(polygon) for polygon in polygons])


# Threshold for considering a cell as non-zero in the connectivity report.
CELL_THRESHOLD = 0.5

# A 3D design is interpolated up until its longest axis has about this many
# cells before it is meshed. At its native 16^3, a beams3d design meshes as
# visible voxel steps.
TARGET_3D_RESOLUTION = 64


def _check_design_connectivity(
    data: np.ndarray, threshold: float = CELL_THRESHOLD
) -> tuple[bool, int]:
    """Check if design forms a single connected component.

    Uses full connectivity (diagonals count: 8 neighbours in 2D, 26 in 3D),
    which is appropriate for 3D printing since diagonal cells share an edge.

    Args:
        data: Design array (will be thresholded at `threshold`)
        threshold: Cutoff for binarizing the design. Defaults to CELL_THRESHOLD.
            Callers should pass the same cutoff used downstream (e.g. xeltofab's
            `level`) so the connectivity report and the actual extruded geometry
            describe the same binary segmentation.

    Returns:
        Tuple of (is_connected, num_components)
    """
    from scipy.ndimage import label  # noqa: PLC0415

    binary = (data >= threshold).astype(int)
    structure = np.ones((3,) * data.ndim)
    _, num_components = label(binary, structure=structure)
    return num_components == 1, int(num_components)


def _get_versioned_filename(base_path: Path) -> Path:
    """
    Generate a unique filename by adding version number if file exists.

    Args:
        base_path: The desired file path

    Returns:
        A unique file path with version number if needed (e.g., file_v1.stl, file_v2.stl)
    """
    if not base_path.exists():
        return base_path

    # File exists, create versioned name
    stem = base_path.stem
    suffix = base_path.suffix
    parent = base_path.parent

    # Check if the stem already has a version
    version = 1
    if "_v" in stem:
        parts = stem.rsplit("_v", 1)
        if len(parts) == 2 and parts[1].isdigit():  # noqa: PLR2004
            stem = parts[0]
            version = int(parts[1])

    # Find next available version
    while True:
        versioned_path = parent / f"{stem}_v{version}{suffix}"
        if not versioned_path.exists():
            return versioned_path
        version += 1


def _mirror_beam_along_y(data: np.ndarray) -> np.ndarray:
    """
    Mirror a half-beam design along the Y-axis to create a full symmetric beam.

    The function takes the half beam and mirrors it to create a complete beam.
    This is useful when optimization is done on half the beam due to symmetry.

    Args:
        data: 2D numpy array representing half of the beam design

    Returns:
        2D numpy array with the beam mirrored along Y-axis
    """
    # Flip the array along the first axis (rows/Y-axis)
    mirrored = np.flip(data, axis=1)

    # Concatenate original and mirrored parts
    # Stack vertically to extend along Y-axis
    full_beam = np.hstack([mirrored, data])

    return full_beam


def _mesh_3d(
    data: np.ndarray,
    *,
    threshold: float,
    smooth_sigma: float,
    fill_holes: bool,
    min_component_area: int,
) -> "trimesh.Trimesh":
    """Mesh a 3D density field indexed ``[y, x, z]``, one unit per voxel.

    The mesh is watertight and wound outward. xeltofab's repair, remesh and
    decimation steps are left off: each depends on an optional library, so
    with them the same design would mesh differently from one install to the
    next.
    """
    import trimesh  # noqa: PLC0415
    from scipy.ndimage import label, zoom  # noqa: PLC0415
    from xeltofab import PipelineParams, PipelineState, process  # noqa: PLC0415

    if min_component_area > 0:
        labels, _ = label(data >= threshold, structure=np.ones((3, 3, 3)))
        sizes = np.bincount(labels.ravel())
        small = np.flatnonzero(sizes < min_component_area)
        data = np.where(np.isin(labels, small[small > 0]), 0.0, data)

    # grid_mode keeps each voxel's extent exact: upsampled cell i is centred at
    # voxel coordinate (i + 0.5) / factor.
    factor = max(1, math.ceil(TARGET_3D_RESOLUTION / max(data.shape)))
    field = zoom(
        data.astype(np.float64), factor, order=1, grid_mode=True, mode="nearest"
    )
    # Marching cubes leaves the surface open wherever solid meets the edge of
    # the grid, so pad with void.
    field = np.pad(field, 1)

    params = PipelineParams(
        threshold=threshold,
        smooth_sigma=smooth_sigma,
        morph_radius=1 if fill_holes else 0,
        repair=False,
        remesh=False,
        decimate=False,
    )
    state = process(PipelineState(field=field, params=params))

    # Padded cell index -> voxel coordinate, with voxel 0 spanning [0, 1].
    vertices = (np.asarray(state.best_vertices) - 0.5) / factor
    tmesh = trimesh.Trimesh(
        vertices[:, [1, 0, 2]], state.faces
    )  # [y, x, z] -> [x, y, z]
    if tmesh.volume < 0:
        tmesh.invert()
    return tmesh


def _export_path(requested: str | None, problem_type: str, suffix: str) -> Path:
    """Where an export is written: in outputs/, timestamped, with ``suffix``.

    Only the parent and suffix of ``requested`` count; `_build_versioned_path`
    names every export ``{problem_type}_design_exported_<timestamp>``.
    """
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    if requested is None:
        base_path = output_dir / f"{problem_type}_design{suffix}"
    else:
        requested_path = Path(requested)
        if requested_path.parent.name != "outputs":
            base_path = output_dir / requested_path.name
        else:
            base_path = requested_path

    if base_path.suffix != suffix:
        base_path = base_path.with_suffix(suffix)

    return _build_versioned_path(base_path, problem_type, "_exported")


def _prepare_field(data: np.ndarray, problem_type: str, mirror_y: bool) -> np.ndarray:
    """The field an export meshes: beams2d rounded to 0/1, then mirrored if asked."""
    # Discrete problems get rounded so the field is strictly 0/1.
    # Continuous problems are passed through; xeltofab's level=threshold handles the cutoff.
    if problem_type.lower() == "beams2d":
        data = np.round(data)

    if mirror_y:
        if problem_type.lower() == "beams2d":
            data = _mirror_beam_along_y(data)
        else:
            # Axis 1 is x in both a 2D [y, x] and a 3D [y, x, z] design.
            data = np.concatenate([data, np.flip(data, axis=1)], axis=1)
    return data


def _build_mesh(  # noqa: PLR0913
    data: np.ndarray,
    *,
    threshold: float,
    scale_xy: float,
    scale_z: float,
    smooth_sigma: float,
    fill_holes: bool,
    min_component_area: int,
) -> "trimesh.Trimesh":
    """Mesh a field from `_prepare_field`, in output units.

    The one place a design becomes geometry, so every export built on it
    describes the same part as the STL.
    """
    if data.ndim == 3:  # noqa: PLR2004
        tmesh = _mesh_3d(
            data,
            threshold=threshold,
            smooth_sigma=smooth_sigma,
            fill_holes=fill_holes,
            min_component_area=min_component_area,
        )
        if scale_xy != 1.0:
            tmesh.apply_scale(scale_xy)
        return tmesh

    tmesh = extrude_2d(
        data.astype(np.float32),
        thickness=scale_z,
        field_type="density",
        level=threshold,
        smooth_sigma=smooth_sigma,
        fill_holes=fill_holes,
        min_component_area=min_component_area,
    )

    # xeltofab generates a mesh in pixel-space XY units (1 unit per pixel).
    # The legacy backend multiplied each pixel by scale_xy — preserve that dimensional behavior.
    if scale_xy != 1.0:
        tmesh.apply_scale([scale_xy, scale_xy, 1.0])
    return tmesh


@tool
def convert_design_to_stl(  # noqa: PLR0913
    npy_file_path: str,
    stl_file_path: str | None = None,
    scale_xy: float = 1.0,
    scale_z: float = 10.0,
    mirror_y: bool = False,
    problem_type: Literal[
        "beams2d", "photonics2d", "thermoelastic2d", "beams3d", "thermoelastic3d"
    ] = "beams2d",
    threshold: float = 0.5,
    smooth_sigma: float = 0.0,
    fill_holes: bool = False,
    min_component_area: int = 0,
) -> dict[str, Any]:
    """
    Convert a topology optimization design (.npy file) to a 3D STL file for 3D printing or CAD.

    2D designs are extruded with xeltofab's marching-cubes extruder (`extrude_2d`), which
    builds a watertight-by-construction mesh from the density field.

    For discrete designs (beams2d): values are rounded to binary (0 or 1) before extrusion.
    For continuous designs (thermoelastic2d): the density field is passed directly to xeltofab
    with `level=threshold` as the iso-surface cutoff.

    3D designs (beams3d, thermoelastic3d) are not extruded: their density field is meshed directly, after
    interpolating it to a finer grid so the surface is smooth rather than stepped. One voxel
    becomes `scale_xy` units along every axis, and `scale_z` does not apply.

    All STL files are automatically saved to the 'outputs/' directory with timestamp-based naming
    (e.g., beams2d_design_exported_20260206_143052_123_0.stl), ensuring unique filenames in
    parallel execution.

    Args:
        npy_file_path: Path to the input .npy file containing the design array
        stl_file_path: Optional custom base name for the STL file (will be saved in outputs/)
            Default: {problem_type}_design.stl with _exported suffix and timestamp
        scale_xy: Scaling factor applied to X and Y dimensions after extrusion (default: 1.0);
            for a 3D design, the edge length of one voxel along every axis
        scale_z: Extrusion height along Z (default: 10.0); maps to xeltofab `thickness`.
            2D designs only
        mirror_y: If True, mirror the design along Y-axis to create full symmetric structure
            from half-structure simulation (default: False)
        problem_type: Selects how the density field is interpreted, and names the
            output file. "beams2d" (default) rounds to binary before extrusion and
            mirrors as a half-beam; the continuous problems ("photonics2d",
            "thermoelastic2d", "beams3d", "thermoelastic3d") pass the field
            through and mirror by reflection. Constrained to these values so a model cannot invent another
            and silently take the continuous branch for a discrete design.
        threshold: Density iso-level for solid vs void (default: 0.5); maps to xeltofab `level`
        smooth_sigma: Pre-threshold Gaussian smoothing sigma (default: 0.0 = no smoothing)
        fill_holes: Whether to apply morphological opening+closing to eliminate single-pixel
            pinholes before extrusion (default: False)
        min_component_area: Removes connected components smaller than this pixel count
            (voxel count, for a 3D design) before meshing (default: 0 = keep all)

    Returns:
        dict with conversion results:
        - success: bool
        - stl_path: str (where STL file was saved)
        - npy_path: str (input file path)
        - design_shape: tuple (post-mirror array shape)
        - num_triangles: int (alias of num_faces; preserved for backwards compatibility)
        - num_faces: int (mesh face count)
        - num_vertices: int (mesh vertex count)
        - non_zero_cells: int (cells with density >= threshold)
        - connected_design: bool (connectivity report)
        - num_components: int (number of disconnected regions in the field)
        - scale_xy: float (echo of input)
        - scale_z: float (echo of input)
        - mirrored: bool (echo of input mirror_y)
        - threshold: float (echo of input)
        - is_watertight: bool (always True with xeltofab, but verified)
        - volume_mm3: float | None (mesh volume; None only if watertightness check fails)
        - surface_area_mm2: float (mesh surface area)
        - watertight_check_available: bool (always True now)
        - message: str

    Example:
        Basic conversion:
        >>> result = convert_design_to_stl("beam_design.npy")

        Photonics (continuous) design with custom threshold:
        >>> result = convert_design_to_stl(
        ...     npy_file_path="photonics_design.npy",
        ...     problem_type="photonics2d",
        ...     threshold=0.3,
        ... )

        Half-beam mirrored to full beam with smoother surfaces:
        >>> result = convert_design_to_stl(
        ...     npy_file_path="half_beam.npy",
        ...     mirror_y=True,
        ...     smooth_sigma=0.8,
        ...     fill_holes=True,
        ... )

        3D beam, 2 mm voxels:
        >>> result = convert_design_to_stl(
        ...     npy_file_path="beams3d_design.npy",
        ...     problem_type="beams3d",
        ...     scale_xy=2.0,
        ... )
    """
    try:
        input_path = Path(npy_file_path)
        if not input_path.exists():
            return {
                "success": False,
                "error": f"File not found: {npy_file_path}",
            }

        data = np.load(input_path)

        output_path = _export_path(stl_file_path, problem_type, ".stl")

        if data.ndim not in (2, 3):
            return {
                "success": False,
                "error": f"Expected a 2D or 3D array, got {data.ndim}D array",
            }
        is_3d = data.ndim == 3  # noqa: PLR2004

        data = _prepare_field(data, problem_type, mirror_y)

        non_zero_count = int(np.count_nonzero(data >= threshold))

        # Use the same cutoff as xeltofab's `level=threshold` so the connectivity
        # report and the extruded geometry describe the same binary segmentation.
        connected_design, num_components = _check_design_connectivity(
            data, threshold=threshold
        )

        tmesh = _build_mesh(
            data,
            threshold=threshold,
            scale_xy=scale_xy,
            scale_z=scale_z,
            smooth_sigma=smooth_sigma,
            fill_holes=fill_holes,
            min_component_area=min_component_area,
        )

        tmesh.export(str(output_path))

        num_faces = len(tmesh.faces)
        num_vertices = len(tmesh.vertices)
        is_watertight = bool(tmesh.is_watertight)
        surface_area = float(tmesh.area)
        volume = float(tmesh.volume) if is_watertight else None

        if is_3d:
            depth_y, width, depth_z = data.shape
            dimensions = (
                f"Dimensions: {width}x{depth_y}x{depth_z} voxels, {scale_xy} units per voxel"
                + (" (scale_z applies only to 2D designs)" if scale_z != 10.0 else "")  # noqa: PLR2004
            )
        else:
            height, width = data.shape
            dimensions = f"Dimensions: {width}x{height} grid, scaled by {scale_xy}x{scale_xy}x{scale_z}"
        message = (
            f"Successfully converted {input_path.name} to outputs/{output_path.name}"
            + (" (mirrored along Y-axis)" if mirror_y else "")
            + f". Created watertight mesh with {num_faces} triangles "
            + f"({num_vertices} vertices) from {non_zero_count} solid cells. "
            + f"Connected: {connected_design} ({num_components} component{'s' if num_components != 1 else ''}). "
            + f"{dimensions}. "
            + f"Watertight: {is_watertight}"
        )

        return {
            "success": True,
            "stl_path": str(output_path),
            "npy_path": str(input_path),
            "design_shape": data.shape,
            "num_triangles": num_faces,
            "num_faces": num_faces,
            "num_vertices": num_vertices,
            "non_zero_cells": non_zero_count,
            "connected_design": connected_design,
            "num_components": num_components,
            "scale_xy": scale_xy,
            "scale_z": scale_z,
            "mirrored": mirror_y,
            "threshold": threshold,
            "is_watertight": is_watertight,
            "volume_mm3": volume,
            "surface_area_mm2": surface_area,
            "watertight_check_available": True,
            "message": message,
        }
    except ValueError as e:
        # xeltofab raises ValueError for a range of conditions: empty/all-void fields,
        # min_component_area filtering out everything, negative smooth_sigma,
        # non-positive thickness, etc. Surface the underlying message verbatim.
        return {
            "success": False,
            "error": f"STL conversion failed: {e!s}",
        }
    except Exception as e:
        logger.exception("convert_design_to_stl failed")
        return {"success": False, "error": f"STL conversion failed: {e!s}"}


# Re-export for legacy imports (trimesh is the runtime mesh type)
__all__ = [
    "CELL_THRESHOLD",
    "_check_design_connectivity",
    "_get_versioned_filename",
    "_mirror_beam_along_y",
    "convert_design_to_stl",
    "trimesh",
]
