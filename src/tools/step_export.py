"""Export a design as a STEP solid that opens in CAD.

A 2D design becomes the very mesh `convert_design_to_stl` writes (`_prepare_field`
and `_build_mesh`), turned into an OpenCascade solid with its coplanar triangles
merged into faces, so the CAD part and the printed part are the same.

A 3D design becomes a voxel solid at the design's own grid instead. Its smooth STL
mesh has 40-70 thousand triangles, and as STEP that took 22-38 s, 2-3 GB and
107-165 MB per design (measured on 14 beams3d and thermoelastic3d designs); the
voxel solid takes about a second and 1-2 MB, with a few hundred flat faces. A voxel
STL is written beside it, so a 3D part's CAD model and print still agree.

OCP comes from the optional `cad` extra, so it is imported inside functions and
`step_export_available` tells the engineering agent whether to offer the tool.
OCP 8 renamed parts of the OCCT API: casts are `TopoDS.Shell`, not `TopoDS.Shell_s`,
and the collection types live in `OCP.OCP.collections`.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from langchain_core.tools import tool

from src.tools.stl_export import _build_mesh, _export_path, _prepare_field

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import trimesh

# A 2D mesh above this many triangles is refused rather than left to hang the
# chat: 2D designs mesh to a few thousand, and OCC's cost grows with the count.
MAX_STEP_TRIANGLES = 100_000

# Interface_Static holds the STEP writer's settings for the whole process.
_STEP_LOCK = threading.Lock()

# Relative agreement the STEP read back must have with the mesh it came from.
_READBACK_TOLERANCE = 1e-6

_ProblemType = Literal[
    "beams2d", "photonics2d", "thermoelastic2d", "beams3d", "thermoelastic3d"
]

# (outer surface, cavity surfaces) of one solid.
_Body = tuple["trimesh.Trimesh", list["trimesh.Trimesh"]]


def step_export_available() -> bool:
    """Whether OCP (the `cad` extra) is installed, so the tool can run."""
    return find_spec("OCP") is not None


@dataclass
class _Part:
    """The geometry to export, and what the file must agree with once read back."""

    bodies: list[_Body]
    volume: float
    area: float
    bounds: np.ndarray
    triangles: int
    matching_stl: Path | None = None
    warnings: list[str] = field(default_factory=list)


# --- 3D: the voxel solid ------------------------------------------------------------------


def _voxel_solid(
    data: np.ndarray, *, threshold: float, min_component_area: int
) -> tuple[np.ndarray, int]:
    """The voxels at or above ``threshold``, as ``[x, y, z]``, made safe to mesh.

    Small components are removed as `_mesh_3d` removes them. Voxels that touch
    only along an edge or at a corner would make the surface non-manifold there,
    and OCC would split the part into separate solids, so each such contact is
    bridged with solid voxels. Returns the field and how many voxels were added.
    """
    from scipy.ndimage import label  # noqa: PLC0415

    if min_component_area > 0:
        labels, _ = label(data >= threshold, structure=np.ones((3, 3, 3)))
        sizes = np.bincount(labels.ravel())
        small = np.flatnonzero(sizes < min_component_area)
        data = np.where(np.isin(labels, small[small > 0]), 0.0, data)
    solid = np.ascontiguousarray(np.transpose(data >= threshold, (1, 0, 2)))
    before = int(solid.sum())
    while _bridge_once(solid):
        pass
    return solid, int(solid.sum()) - before


def _bridge_once(solid: np.ndarray) -> bool:
    """Fill one round of edge-only and corner-only contacts in place."""
    changed = False
    # Two voxels sharing only an edge: a 2x2 window with one diagonal solid.
    for axes in ((0, 1), (1, 2), (0, 2)):
        v = np.moveaxis(solid, axes, (0, 1))
        a, b, c, d = v[:-1, :-1], v[1:, 1:], v[1:, :-1], v[:-1, 1:]
        diagonal, anti = a & b & ~c & ~d, c & d & ~a & ~b
        if diagonal.any() or anti.any():
            c[diagonal] = True
            a[anti] = True
            changed = True
    if changed:
        return True

    # Two voxels sharing only a corner, or two voids doing so among solid. Once
    # no edge-only contact is left, these are the only ways a 2x2x2 window can
    # be non-manifold. A window that crosses the grid's edge holds four outside
    # (void) cells, so neither can happen there.
    def corner(i: int, j: int, k: int) -> np.ndarray:
        x, y, z = solid.shape
        return solid[i : x - 1 + i, j : y - 1 + j, k : z - 1 + k]

    cells = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    for p in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]:
        q = (1 - p[0], 1 - p[1], 1 - p[2])
        others = [corner(*c) for c in cells if c not in (p, q)]
        lone = corner(*p) & corner(*q) & ~np.logical_or.reduce(others)
        enclosed = ~corner(*p) & ~corner(*q) & np.logical_and.reduce(others)
        if lone.any():
            # Grow from p toward q along x; the edge rule finishes the bridge.
            corner(1 - p[0], p[1], p[2])[lone] = True
            changed = True
        if enclosed.any():
            corner(*p)[enclosed] = True
            changed = True
    return changed


# Corner offsets of a unit square in the plane of two axes, in order.
_QUAD = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])


def _voxel_surface(solid: np.ndarray, scale: float) -> trimesh.Trimesh:
    """The outward-wound staircase surface of ``solid``, ``scale`` per voxel."""
    import trimesh  # noqa: PLC0415

    padded = np.pad(solid, 1)
    vertices, faces, count = [], [], 0
    for axis in range(3):
        u, v = (a for a in range(3) if a != axis)
        for step in (1, -1):
            exposed = padded & ~np.roll(padded, -step, axis=axis)
            origins = np.argwhere(exposed) - 1
            if not len(origins):
                continue
            corners = np.repeat(origins[:, None, :], 4, axis=1).astype(float)
            corners[:, :, axis] += 1.0 if step == 1 else 0.0
            corners[:, :, u] += _QUAD[:, 0]
            corners[:, :, v] += _QUAD[:, 1]
            # Corners in (u, v) order face along u x v; reverse them when that
            # points into the solid.
            order = [0, 1, 2, 3]
            if (step == 1) != ((u, v) in ((0, 1), (1, 2), (2, 0))):
                order.reverse()
            quad = count + np.arange(len(origins))[:, None] * 4 + np.array(order)
            faces.append(np.concatenate([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]]))
            vertices.append(corners.reshape(-1, 3))
            count += 4 * len(origins)
    return trimesh.Trimesh(np.concatenate(vertices) * scale, np.concatenate(faces))


def _voxel_part(  # noqa: PLR0913
    data: np.ndarray,
    output_path: Path,
    *,
    threshold: float,
    scale_xy: float,
    smooth_sigma: float,
    fill_holes: bool,
    min_component_area: int,
) -> _Part | str:
    """A 3D design's voxel solid, one body per face-connected component."""
    from scipy.ndimage import label  # noqa: PLC0415

    warnings = []
    if smooth_sigma > 0 or fill_holes:
        warnings.append(
            "smooth_sigma and fill_holes do not apply to the voxel solid of a 3D "
            "design; they were ignored."
        )
    solid, bridged = _voxel_solid(
        data, threshold=threshold, min_component_area=min_component_area
    )
    if not solid.any():
        return "no material above threshold"
    if bridged:
        warnings.append(
            f"Added {bridged} voxel(s) where parts touched only along an edge or at "
            "a corner, so each part is one solid."
        )

    labels, components = label(solid)
    bodies: list[_Body] = []
    for component in range(1, components + 1):
        pieces = _voxel_surface(labels == component, scale_xy).split(
            only_watertight=False
        )
        outer = max(pieces, key=lambda piece: piece.volume)
        # The faces around a cavity point into it, so it reads as negative volume.
        bodies.append((outer, [piece for piece in pieces if piece is not outer]))

    surface = _voxel_surface(solid, scale_xy)
    matching_stl = output_path.with_name(output_path.stem + "_voxels.stl")
    surface.export(str(matching_stl))
    return _Part(
        bodies=bodies,
        volume=float(surface.volume),
        area=float(surface.area),
        bounds=surface.bounds,
        triangles=len(surface.faces),
        matching_stl=matching_stl,
        warnings=warnings,
    )


# --- 2D: the STL's own mesh ------------------------------------------------------------------


def _mesh_part(data: np.ndarray, **mesh_args: Any) -> _Part | str:
    """A 2D design's extrusion, exactly as `convert_design_to_stl` builds it."""
    mesh = _build_mesh(data, **mesh_args)
    if len(mesh.faces) > MAX_STEP_TRIANGLES:
        return (
            f"the mesh has {len(mesh.faces)} triangles, over the "
            f"{MAX_STEP_TRIANGLES} limit; smooth the design (smooth_sigma) or "
            "remove small components (min_component_area) first"
        )
    pieces = mesh.split(only_watertight=False)
    if any(piece.volume <= 0 for piece in pieces):
        # An extrusion has through-holes, never enclosed cavities.
        return "the 2D mesh has an inward-facing piece"
    return _Part(
        bodies=[(piece, []) for piece in pieces],
        volume=float(mesh.volume),
        area=float(mesh.area),
        bounds=mesh.bounds,
        triangles=len(mesh.faces),
    )


# --- Mesh -> OCC solid -> STEP ----------------------------------------------------------------


def _shell(mesh: trimesh.Trimesh) -> Any:
    """A closed OCC shell with shared edges, one planar face per triangle."""
    from OCP.BRep import BRep_Builder, BRep_Tool  # noqa: PLC0415
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeShapeOnMesh  # noqa: PLC0415
    from OCP.gp import gp_Pnt  # noqa: PLC0415
    from OCP.Poly import Poly_Triangle, Poly_Triangulation  # noqa: PLC0415
    from OCP.TopAbs import TopAbs_FACE  # noqa: PLC0415
    from OCP.TopExp import TopExp_Explorer  # noqa: PLC0415
    from OCP.TopoDS import TopoDS_Shell  # noqa: PLC0415

    triangulation = Poly_Triangulation(len(mesh.vertices), len(mesh.faces), False)
    for i, (x, y, z) in enumerate(mesh.vertices, 1):
        triangulation.SetNode(i, gp_Pnt(float(x), float(y), float(z)))
    for i, (a, b, c) in enumerate(mesh.faces, 1):
        triangulation.SetTriangle(i, Poly_Triangle(int(a) + 1, int(b) + 1, int(c) + 1))
    maker = BRepBuilderAPI_MakeShapeOnMesh(triangulation)
    maker.Build()
    # MakeShapeOnMesh returns a compound of faces, not a shell.
    shell, builder = TopoDS_Shell(), BRep_Builder()
    builder.MakeShell(shell)
    faces = TopExp_Explorer(maker.Shape(), TopAbs_FACE)
    while faces.More():
        builder.Add(shell, faces.Current())
        faces.Next()
    shell.Closed(BRep_Tool.IsClosed_s(shell))
    return shell


def _solids(bodies: list[_Body]) -> tuple[Any, bool]:
    """A compound of one valid OCC solid per body, and whether faces were merged."""
    from OCP.BRep import BRep_Builder  # noqa: PLC0415
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid  # noqa: PLC0415
    from OCP.BRepCheck import BRepCheck_Analyzer  # noqa: PLC0415
    from OCP.BRepLib import BRepLib  # noqa: PLC0415
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain  # noqa: PLC0415
    from OCP.TopoDS import TopoDS_Compound  # noqa: PLC0415

    compound, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(compound)
    for outer, cavities in bodies:
        maker = BRepBuilderAPI_MakeSolid(_shell(outer))
        for cavity in cavities:
            maker.Add(_shell(cavity))
        solid = maker.Solid()
        BRepLib.OrientClosedSolid_s(solid)
        builder.Add(compound, solid)
    if not BRepCheck_Analyzer(compound).IsValid():
        msg = "the mesh did not make a valid solid"
        raise ValueError(msg)

    # One face per triangle is valid but useless in CAD; merge the coplanar ones.
    unify = ShapeUpgrade_UnifySameDomain(compound, True, True, False)
    unify.SetLinearTolerance(_READBACK_TOLERANCE)
    unify.SetAngularTolerance(_READBACK_TOLERANCE)
    unify.Build()
    merged = unify.Shape()
    if BRepCheck_Analyzer(merged).IsValid():
        return merged, True
    return compound, False


def _quiet_occt() -> None:
    """Stop OCCT printing its transfer banner to stdout on every read and write."""
    from OCP.Message import Message  # noqa: PLC0415

    messenger = Message.DefaultMessenger_s()
    for printer in list(messenger.Printers()):
        messenger.RemovePrinter(printer)


def _write_step(shape: Any, path: Path, product: str) -> None:
    from OCP.IFSelect import IFSelect_RetDone  # noqa: PLC0415
    from OCP.Interface import Interface_Static  # noqa: PLC0415
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer  # noqa: PLC0415

    with _STEP_LOCK:
        _quiet_occt()
        Interface_Static.SetCVal_s("write.step.schema", "AP214IS")
        Interface_Static.SetCVal_s("write.step.unit", "MM")
        Interface_Static.SetCVal_s("write.step.product.name", product)
        writer = STEPControl_Writer()
        writer.Transfer(shape, STEPControl_AsIs)
        if writer.Write(str(path)) != IFSelect_RetDone:
            msg = "the STEP writer failed"
            raise ValueError(msg)


def _read_step(path: Path) -> dict[str, Any]:
    """What a CAD program will find in the file: solids, faces, validity, size."""
    from OCP.IFSelect import IFSelect_RetDone  # noqa: PLC0415
    from OCP.STEPControl import STEPControl_Reader  # noqa: PLC0415

    with _STEP_LOCK:
        _quiet_occt()
        reader = STEPControl_Reader()
        if reader.ReadFile(str(path)) != IFSelect_RetDone:
            msg = "the STEP file could not be read back"
            raise ValueError(msg)
        reader.TransferRoots()
        shape = reader.OneShape()
    return _shape_properties(shape)


def _shape_properties(shape: Any) -> dict[str, Any]:
    """Solids, faces, validity, closed shells, volume, area and bounds of a shape."""
    from OCP.Bnd import Bnd_Box  # noqa: PLC0415
    from OCP.BRep import BRep_Tool  # noqa: PLC0415
    from OCP.BRepBndLib import BRepBndLib  # noqa: PLC0415
    from OCP.BRepCheck import BRepCheck_Analyzer  # noqa: PLC0415
    from OCP.BRepGProp import BRepGProp  # noqa: PLC0415
    from OCP.GProp import GProp_GProps  # noqa: PLC0415
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID  # noqa: PLC0415
    from OCP.TopExp import TopExp_Explorer  # noqa: PLC0415

    def members(kind: Any) -> list[Any]:
        found, explorer = [], TopExp_Explorer(shape, kind)
        while explorer.More():
            found.append(explorer.Current())
            explorer.Next()
        return found

    volume, area = GProp_GProps(), GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, volume)
    BRepGProp.SurfaceProperties_s(shape, area)
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    lo, hi = box.CornerMin(), box.CornerMax()
    return {
        "solids": len(members(TopAbs_SOLID)),
        "faces": len(members(TopAbs_FACE)),
        "valid": bool(BRepCheck_Analyzer(shape).IsValid()),
        "closed": all(BRep_Tool.IsClosed_s(s) for s in members(TopAbs_SHELL)),
        "volume": float(volume.Mass()),
        "area": float(area.Mass()),
        "bounds": [[lo.X(), lo.Y(), lo.Z()], [hi.X(), hi.Y(), hi.Z()]],
    }


def _readback_problems(  # noqa: PLR0913
    back: dict[str, Any],
    *,
    solids: int,
    volume: float,
    area: float,
    bounds: Any,
    text: str,
) -> list[str]:
    """Every way the file read back disagrees with the part that was written."""
    bounds = np.asarray(bounds, dtype=float)
    diagonal = float(np.linalg.norm(np.ptp(bounds, axis=0)))
    bounds_error = float(np.max(np.abs(np.array(back["bounds"]) - bounds)))
    checks = {
        f"{back['solids']} solids, expected {solids}": back["solids"] == solids,
        "invalid solid": back["valid"],
        "open shell": back["closed"],
        "volume differs": abs(back["volume"] - volume) <= _READBACK_TOLERANCE * volume,
        "area differs": abs(back["area"] - area) <= _READBACK_TOLERANCE * area,
        "bounding box differs": bounds_error <= _READBACK_TOLERANCE * diagonal,
        "units are not millimetres": "SI_UNIT(.MILLI.,.METRE.)" in text,
    }
    return [problem for problem, ok in checks.items() if not ok]


@tool
def export_design_to_step(  # noqa: PLR0911, PLR0913
    npy_file_path: str,
    step_file_path: str | None = None,
    scale_xy: float = 1.0,
    scale_z: float = 10.0,
    mirror_y: bool = False,
    problem_type: _ProblemType = "beams2d",
    threshold: float = 0.5,
    smooth_sigma: float = 0.0,
    fill_holes: bool = False,
    min_component_area: int = 0,
) -> dict[str, Any]:
    """
    Export a design (.npy file) as a STEP solid that opens in CAD (SolidWorks, Fusion,
    Onshape, FreeCAD), in millimetres.

    Takes the same arguments as `convert_design_to_stl`. A 2D design exports as the
    very part the STL describes. A 3D design (beams3d, thermoelastic3d) exports as a
    voxel solid, one `scale_xy`-sized cube per voxel at or above `threshold`, and a
    matching voxel STL is written beside it so the CAD model and the print agree;
    `smooth_sigma` and `fill_holes` do not apply to it.

    The file is saved to 'outputs/' with timestamp-based naming, and read back
    before success is reported.

    Args:
        npy_file_path: Path to the input .npy file containing the design array
        step_file_path: Optional custom base name for the STEP file (saved in outputs/)
        scale_xy: Millimetres per design pixel in X and Y (default: 1.0); for a 3D
            design, the edge length of one voxel along every axis
        scale_z: Extrusion height in millimetres (default: 10.0). 2D designs only
        mirror_y: If True, mirror the design along Y-axis to create the full symmetric
            structure from a half-structure simulation (default: False)
        problem_type: How the density field is interpreted, as for `convert_design_to_stl`
        threshold: Density iso-level for solid vs void (default: 0.5)
        smooth_sigma: Pre-threshold Gaussian smoothing sigma (default: 0.0). 2D only
        fill_holes: Morphological opening+closing before meshing (default: False). 2D only
        min_component_area: Removes connected components smaller than this pixel
            (voxel) count before meshing (default: 0 = keep all)

    Returns:
        dict with:
        - success: bool
        - step_path: str (where the STEP file was saved)
        - matching_stl_path: str | None (3D only: the voxel STL of the same part)
        - solids: int (solid bodies in the file; more than one means separate parts)
        - brep_faces: int (faces after coplanar triangles are merged)
        - solid_volume: float (mm^3, as read back from the file)
        - bounding_box: [[xmin, ymin, zmin], [xmax, ymax, zmax]] in mm
        - warnings: list[str]
        - message: str
    """
    started = time.perf_counter()
    try:
        if not step_export_available():
            return {
                "success": False,
                "error": "STEP export needs the 'cad' extra: pip install '.[cad]'",
            }
        input_path = Path(npy_file_path)
        if not input_path.exists():
            return {"success": False, "error": f"File not found: {npy_file_path}"}
        data = np.load(input_path)
        if data.ndim not in (2, 3):
            return {
                "success": False,
                "error": f"Expected a 2D or 3D array, got {data.ndim}D array",
            }
        output_path = _export_path(step_file_path, problem_type, ".step")
        data = _prepare_field(data, problem_type, mirror_y)
        is_3d = data.ndim == 3  # noqa: PLR2004

        part = (
            _voxel_part(
                data,
                output_path,
                threshold=threshold,
                scale_xy=scale_xy,
                smooth_sigma=smooth_sigma,
                fill_holes=fill_holes,
                min_component_area=min_component_area,
            )
            if is_3d
            else _mesh_part(
                data,
                threshold=threshold,
                scale_xy=scale_xy,
                scale_z=scale_z,
                smooth_sigma=smooth_sigma,
                fill_holes=fill_holes,
                min_component_area=min_component_area,
            )
        )
        if isinstance(part, str):
            return {"success": False, "error": f"STEP export failed: {part}"}

        shape, merged = _solids(part.bodies)
        _write_step(shape, output_path, f"EngiAI {problem_type} design")
        back = _read_step(output_path)
        problems = _readback_problems(
            back,
            solids=len(part.bodies),
            volume=part.volume,
            area=part.area,
            bounds=part.bounds,
            text=output_path.read_text(errors="replace"),
        )
        if problems:
            return {
                "success": False,
                "error": "STEP export failed its read-back check: "
                + ", ".join(problems),
                "step_path": str(output_path),
            }

        warnings = list(part.warnings)
        if len(part.bodies) > 1:
            warnings.append(
                f"The design has {len(part.bodies)} separate parts; the STEP file holds "
                "one solid for each."
            )
        if not merged:
            warnings.append("Coplanar faces could not be merged.")
        also = (
            f" and the matching voxel STL outputs/{part.matching_stl.name}"
            if part.matching_stl
            else ""
        )
        message = (
            f"Exported {input_path.name} to outputs/{output_path.name}{also}: "
            f"{back['solids']} solid{'s' if back['solids'] != 1 else ''}, "
            f"{back['faces']} faces, {back['volume']:.1f} mm^3, in millimetres."
            + "".join(f" {w}" for w in warnings)
        )
        return {
            "success": True,
            "step_path": str(output_path),
            "matching_stl_path": str(part.matching_stl) if part.matching_stl else None,
            "npy_path": str(input_path),
            "problem_type": problem_type,
            "design_shape": data.shape,
            "geometry": "voxels" if is_3d else "mesh",
            "threshold": threshold,
            "scale_xy": scale_xy,
            "scale_z": scale_z,
            "mirror_y": mirror_y,
            "units": "mm",
            "schema": "AP214",
            "solids": back["solids"],
            "brep_faces": back["faces"],
            "mesh_triangles": part.triangles,
            "faces_merged": merged,
            "solid_volume": back["volume"],
            "solid_area": back["area"],
            "bounding_box": back["bounds"],
            "file_size_kb": round(output_path.stat().st_size / 1024, 1),
            "elapsed_s": round(time.perf_counter() - started, 2),
            "warnings": warnings,
            "message": message,
        }
    except Exception as e:
        logger.exception("export_design_to_step failed")
        return {"success": False, "error": f"STEP export failed: {e!s}"}


def _self_test() -> dict[str, Any]:
    """Export a 2D and a 3D block and read them back, for an image without pytest."""
    here = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            np.save("block2d.npy", np.ones((5, 8)))
            block3d = np.zeros((6, 6, 6))
            block3d[1:5, 1:5, 1:5] = 1
            np.save("block3d.npy", block3d)
            flat = export_design_to_step.invoke({"npy_file_path": "block2d.npy"})
            cube = export_design_to_step.invoke(
                {"npy_file_path": "block3d.npy", "problem_type": "beams3d"}
            )
        finally:
            os.chdir(here)
    keys = ("success", "solids", "brep_faces", "solid_volume", "error")
    return {
        "2d": {k: flat[k] for k in keys if k in flat},
        "3d": {k: cube[k] for k in keys if k in cube},
        "ok": bool(flat.get("success") and cube.get("success")),
    }


if __name__ == "__main__":  # pragma: no cover - run inside the Docker image
    if "--self-test" in sys.argv:
        report = _self_test()
        print(json.dumps(report, indent=1))
        sys.exit(0 if report["ok"] else 1)
