"""Re-check a design's stiffness with an independent finite-element solver.

The optimizer reports on its grey density field. What gets exported and printed
is that field thresholded to solid and void, which can be stiffer or softer, and
can even come apart. This solves the thresholded part again with scikit-fem, a
solver sharing no code with EngiBench's, under the same supports and load, and
says how the two compare and whether the load still reaches the supports.

It earns trust with a self-check on every call: the independent solver must first
reproduce EngiBench's own compliance for the grey design, or no thresholded number
is reported. Measured agreement is about 1e-11 for beams2d and 1e-13 for beams3d,
with EngiBench's own quirks copied on purpose so that the two solve one problem:

- beams2d places its load with ``int(1 + 2*forcedist*nelx*(nely+1))``. Float
  truncation makes that index even for forcedist 0.29, 0.57 and 0.58, so EngiBench
  pushes the top node sideways, and a forcedist*nelx that is not an integer puts
  the load on an interior node.
- beams3d rounds the load position with Python's banker's rounding and raises the
  design to the third power in its own float32.

beams2d and beams3d only. The thermoelastic problems couple a heat solve into
their load, and photonics2d is not structural.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Literal

import numpy as np
from langchain_core.tools import tool

from src.tools.design_conditions import load_conditions
from src.tools.problem_conditions import build_problem_config, scalar_condition_keys
from src.tools.problems import PROBLEM_CLASSES

logger = logging.getLogger(__name__)

STRUCTURAL_PROBLEMS = ("beams2d", "beams3d")
# The independent solver must reproduce EngiBench's compliance this closely
# before its own number for the thresholded part is reported.
SELF_CHECK_TOLERANCE = 1e-6
# A change in compliance smaller than this is reported as "about the same".
SAME_STIFFNESS_PCT = 5.0

_NU = 0.3
_EMIN_2D = 1e-9  # EngiBench beams2d's void stiffness
_XMIN_3D = 1e-3  # beams3d has no Emin; its optimizer keeps densities above this
_SHAPES = {"beams2d": (50, 100), "beams3d": (16, 16, 16)}
_LOAD_KEYS = {"beams2d": ("forcedist",), "beams3d": ("forcedist_x", "forcedist_y")}


def structural_check_available() -> bool:
    """Whether scikit-fem is installed, so the tool can run."""
    return find_spec("skfem") is not None


# --- Load cases, as EngiBench builds them ---------------------------------------------------


@dataclass(frozen=True)
class LoadCase:
    """Supports and a single point load, on grid nodes in physical coordinates."""

    fixed: list[tuple[tuple[int, ...], int]]  # (node, displacement component)
    node: tuple[int, ...]
    component: int  # 0 = x, 1 = y, 2 = z
    value: float
    warnings: list[str] = field(default_factory=list)


def beams2d_load_case(nelx: int, nely: int, forcedist: float) -> LoadCase:
    """EngiBench beams2d's supports and load (backend.py), node for node.

    Its nodes are numbered top88-style, ``n = (nely+1)*ix + row`` with row 0 at
    the top, and its load index is copied exactly, quirks included.
    """
    dof = int(1 + (2 * forcedist * nelx) * (nely + 1))
    n, component = divmod(dof, 2)
    ix, row = divmod(n, nely + 1)
    if not (0 <= ix <= nelx):
        msg = f"forcedist must lie in [0, 1], got {forcedist}"
        raise ValueError(msg)
    warnings = []
    if component == 0:
        warnings.append(
            f"For forcedist={forcedist} EngiBench applies the load horizontally (its "
            "load index rounds to an x component); this check follows it."
        )
    if row != 0:
        warnings.append(
            f"For forcedist={forcedist} EngiBench applies the load to an interior node, "
            f"{row} element(s) below the top edge; this check follows it."
        )
    # u_x on the whole left edge (the symmetry plane), u_y at the bottom-right node.
    fixed: list[tuple[tuple[int, ...], int]] = [((0, j), 0) for j in range(nely + 1)]
    fixed.append(((nelx, 0), 1))
    return LoadCase(fixed, (ix, nely - row), component, -1.0, warnings)


def beams3d_load_case(n: int, forcedist_x: float, forcedist_y: float) -> LoadCase:
    """EngiBench beams3d's supports and load (v0.py): four pinned corners, one load."""
    # Python's round (banker's rounding), clipped to the grid, as EngiBench does.
    lx = int(np.clip(round(forcedist_x * n), 0, n))
    ly = int(np.clip(round(forcedist_y * n), 0, n))
    corners = [(a, b, 0) for a in (0, n) for b in (0, n)]
    fixed: list[tuple[tuple[int, ...], int]] = [
        (corner, c) for corner in corners for c in range(3)
    ]
    return LoadCase(fixed, (lx, ly, n), 2, 0.5)


# --- The independent solver -----------------------------------------------------------------


def _solve(
    problem_type: str, modulus: np.ndarray, case: LoadCase
) -> tuple[float, float]:
    """Compliance f.u, and the displacement at the load, for per-cell ``modulus``.

    ``modulus`` is indexed like the design: [row, col] with row 0 on top for
    beams2d, [y, x, z] for beams3d. Unit cells, plane stress in 2D.
    """
    from skfem import (  # noqa: PLC0415
        Basis,
        BilinearForm,
        ElementHex0,
        ElementHex1,
        ElementQuad0,
        ElementQuad1,
        ElementVector,
        MeshHex,
        MeshQuad,
        asm,
        condense,
        solve,
    )
    from skfem.helpers import ddot, sym_grad, trace  # noqa: PLC0415

    @BilinearForm
    def elasticity(u: Any, v: Any, w: Any) -> Any:
        eu, ev = sym_grad(u), sym_grad(v)
        return w.E * (2.0 * w.mu * ddot(eu, ev) + w.lam * trace(eu) * trace(ev))

    if problem_type == "beams2d":
        nely, nelx = modulus.shape
        mesh = MeshQuad.init_tensor(np.arange(nelx + 1.0), np.arange(nely + 1.0))
        element, element0 = ElementQuad1(), ElementQuad0()
        lam = _NU / (1 - _NU**2)  # plane stress
    else:
        ny, nx, nz = modulus.shape
        mesh = MeshHex.init_tensor(
            np.arange(nx + 1.0), np.arange(ny + 1.0), np.arange(nz + 1.0)
        )
        element, element0 = ElementHex1(), ElementHex0()
        lam = _NU / ((1 + _NU) * (1 - 2 * _NU))
    basis = Basis(mesh, ElementVector(element), intorder=2)

    # Cells and nodes are matched to the design by position, never by order.
    cell = np.floor(mesh.p[:, mesh.t].mean(axis=1)).astype(int)
    if problem_type == "beams2d":
        per_cell = modulus[nely - 1 - cell[1], cell[0]]
    else:
        per_cell = modulus[cell[1], cell[0], cell[2]]
    node = {tuple(round(float(c)) for c in p): i for i, p in enumerate(mesh.p.T)}

    stiffness = asm(
        elasticity,
        basis,
        E=basis.with_element(element0).interpolate(per_cell),
        lam=lam,
        mu=1.0 / (2 * (1 + _NU)),
    )
    dofs = basis.nodal_dofs
    assert dofs is not None  # a vector Q1/Hex1 basis has a dof on every node
    load_dof = dofs[case.component, node[case.node]]
    force = np.zeros(basis.N)
    force[load_dof] = case.value
    fixed = np.array([dofs[c, node[n]] for n, c in case.fixed])
    displacement = solve(*condense(stiffness, force, D=fixed))
    return float(force @ displacement), float(displacement[load_dof])


def _moduli(problem_type: str, density: np.ndarray) -> np.ndarray:
    """Per-cell stiffness exactly as EngiBench's simulate computes it."""
    if problem_type == "beams2d":
        return _EMIN_2D + density.astype(np.float64) ** 3 * (1 - _EMIN_2D)
    # x**3 in the design's own dtype (float32 from the optimizer), then widened.
    return (density**3).astype(np.float64)


def _engibench_compliance(problem_type: str, design: np.ndarray, config: dict) -> float:
    """EngiBench's own number, from a fresh instance: an instance keeps its first config."""
    problem = PROBLEM_CLASSES[problem_type](seed=0, config=config)
    return float(np.asarray(problem.simulate(design, config=config)).ravel()[0])


# --- The part that gets exported ------------------------------------------------------------


def _thresholded(  # noqa: PLR0913
    problem_type: str,
    design: np.ndarray,
    *,
    threshold: float,
    smooth_sigma: float,
    fill_holes: bool,
    min_component_area: int,
) -> np.ndarray:
    """The solid cells the STL and STEP exports build, as a bool array like the design."""
    if problem_type == "beams2d":
        from xeltofab import extrude  # noqa: PLC0415

        # What stl_export.extrude_2d segments: the rounded field, xeltofab's steps.
        return extrude._build_binary(
            np.round(design).astype(np.float32),
            field_type="density",
            level=threshold,
            smooth_sigma=smooth_sigma,
            fill_holes=fill_holes,
            min_component_area=min_component_area,
        )
    from src.tools.step_export import _voxel_solid  # noqa: PLC0415

    # The STEP export's voxel solid, bridged contacts included, back to [y, x, z].
    solid, _ = _voxel_solid(
        design, threshold=threshold, min_component_area=min_component_area
    )
    return np.transpose(solid, (1, 0, 2))


@dataclass(frozen=True)
class _LoadPath:
    connected: bool
    point_contacts: bool
    supports_reached: str
    load_in_void: bool


def _load_path(problem_type: str, solid: np.ndarray, case: LoadCase) -> _LoadPath:
    """Whether solid material carries the load to enough supports."""
    from scipy.ndimage import label  # noqa: PLC0415

    load_cells: list[tuple[int, ...]]
    supports: list[list[tuple[int, ...]]]
    if problem_type == "beams2d":
        nely, nelx = solid.shape
        lx, ly = case.node
        load_cells = [
            (nely - 1 - j, i)
            for i in (lx - 1, lx)
            for j in (ly - 1, ly)
            if 0 <= i < nelx and 0 <= j < nely
        ]
        # The symmetry edge is every column-0 cell; the roller is the bottom-right one.
        supports = [[(r, 0) for r in range(nely)], [(nely - 1, nelx - 1)]]
        needed, structures = 2, (np.ones((3, 3)), None)
    else:
        ny, nx, nz = solid.shape
        lx, ly, _ = case.node
        load_cells = [
            (j, i, nz - 1)
            for i in (lx - 1, lx)
            for j in (ly - 1, ly)
            if 0 <= i < nx and 0 <= j < ny
        ]
        supports = [[(b, a, 0)] for a in (0, nx - 1) for b in (0, ny - 1)]
        # Any three of four pinned corners hold the part still.
        needed, structures = 3, (np.ones((3, 3, 3)), None)

    def reached(structure: np.ndarray | None) -> int:
        labels, _ = label(solid, structure=structure)
        carrying = {labels[c] for c in load_cells} - {0}
        return sum(any(labels[c] in carrying for c in group) for group in supports)

    full, faces = reached(structures[0]), reached(structures[1])
    return _LoadPath(
        connected=faces >= needed,
        point_contacts=full >= needed > faces,
        supports_reached=f"{faces} of {len(supports)}",
        load_in_void=not any(solid[c] for c in load_cells),
    )


# --- Conditions -----------------------------------------------------------------------------


def _resolve_conditions(
    npy_path: Path,
    problem_type: str,
    problem_config: dict[str, Any] | None,
    flat: dict[str, Any],
) -> tuple[dict[str, Any], str, list[str]] | str:
    """The conditions to check under: those saved with the design, then the given ones.

    Returns (config, where it came from, warnings), or an error message.
    """
    problem_class = PROBLEM_CLASSES[problem_type]
    given = build_problem_config(
        problem_type, problem_class, problem_config, flat
    ).config
    saved_record = load_conditions(npy_path)
    accepted = set(scalar_condition_keys(problem_class))
    saved = {}
    if saved_record and saved_record.get("problem_type") == problem_type:
        saved = {k: v for k, v in saved_record["conditions"].items() if k in accepted}
    warnings = [
        f"{key}={value} differs from the {saved[key]} this design was optimized with."
        for key, value in given.items()
        if key in saved and saved[key] != value
    ]
    config = {**saved, **given}
    missing = [key for key in _LOAD_KEYS[problem_type] if key not in config]
    if missing:
        return (
            f"the load position is unknown: pass {' and '.join(missing)} as used for "
            "optimize_design (this design has no saved conditions)"
        )
    source = "saved with the design" if saved else "given"
    if saved and given:
        source = "saved with the design, with the given values overriding it"
    return config, source, warnings


# --- The tool -----------------------------------------------------------------------------


def _physical(  # noqa: PLR0913
    problem_type: str,
    load_displacement: float,
    *,
    youngs_modulus_mpa: float,
    load_n: float,
    scale_xy: float,
    scale_z: float,
    mirror_y: bool,
    case: LoadCase,
) -> dict[str, Any]:
    """Load-point deflection in mm and stiffness in N/mm, for a real material and load.

    Linear elasticity scales: in plane stress the deflection goes as P / (E t) at
    any in-plane size, in 3D as P / (E h) for voxel size h.
    """
    per_unit_load = abs(load_displacement / case.value)
    # A mirrored half beam carries half of the full beam's load.
    load = load_n / 2 if (problem_type == "beams2d" and mirror_y) else load_n
    length = scale_z if problem_type == "beams2d" else scale_xy
    deflection = per_unit_load * load / (youngs_modulus_mpa * length)
    return {
        "youngs_modulus_mpa": youngs_modulus_mpa,
        "poisson_ratio": _NU,
        "load_n": load_n,
        "deflection_mm": deflection,
        "stiffness_n_per_mm": load_n / deflection if deflection else None,
    }


@tool
def check_design_stiffness(  # noqa: PLR0911, PLR0913, PLR0912, PLR0915
    npy_file_path: str,
    problem_type: Literal[
        "beams2d", "photonics2d", "thermoelastic2d", "beams3d", "thermoelastic3d"
    ] = "beams2d",
    threshold: float = 0.5,
    mirror_y: bool = False,
    smooth_sigma: float = 0.0,
    fill_holes: bool = False,
    min_component_area: int = 0,
    problem_config: dict[str, Any] | None = None,
    forcedist: float | None = None,
    force_distance: float | None = None,
    forcedist_x: float | None = None,
    forcedist_y: float | None = None,
    scale_xy: float = 1.0,
    scale_z: float = 10.0,
    youngs_modulus_mpa: float | None = None,
    load_n: float | None = None,
) -> dict[str, Any]:
    """
    Check how stiff an optimized design still is once thresholded to solid and void,
    the part that gets exported and printed, with an independent finite-element solver.

    Compares the optimizer's compliance for the grey design with the compliance of the
    thresholded part under the same supports and load, and checks the load still
    reaches the supports. beams2d and beams3d only. Pass the optimizer's own .npy
    (unmirrored) and the threshold and cleanup options used for the export. The load
    position is read from the conditions saved with the design; pass `forcedist`
    (beams2d) or `forcedist_x`/`forcedist_y` (beams3d) for a design without them.

    Args:
        npy_file_path: Path to the optimized design (.npy), as optimize_design saved it
        problem_type: "beams2d" or "beams3d"; the other problems are not covered
        threshold: Density iso-level for solid vs void, as used for the export (default 0.5)
        mirror_y: Whether the exported beams2d part is mirrored; only changes how
            `load_n` is shared (the half beam carries half of it)
        smooth_sigma: As used for the export (beams2d)
        fill_holes: As used for the export (beams2d)
        min_component_area: As used for the export
        problem_config: Problem conditions, as for optimize_design
        forcedist: beams2d load position on the top edge, as for optimize_design:
            0 at the middle of the whole span (the half beam's symmetry edge),
            1 above the support
        force_distance: Alias of forcedist
        forcedist_x: beams3d load position along x (fraction of the width)
        forcedist_y: beams3d load position along y (fraction of the depth)
        scale_xy: Millimetres per design pixel or voxel, as for the export
        scale_z: Extrusion thickness in millimetres (beams2d), as for the export
        youngs_modulus_mpa: Material stiffness in MPa (e.g. 3500 for PLA); with
            `load_n`, adds the load-point deflection in mm
        load_n: Load in newtons on the exported part; with `youngs_modulus_mpa`

    Returns:
        dict with compliance_optimized, compliance_thresholded, stiffness_change_pct
        (positive: the thresholded part is stiffer), load_path_connected, verdict,
        self_check, warnings, message, and physical (deflection_mm) when a material
        and load are given.
    """
    started = time.perf_counter()
    try:
        if not structural_check_available():
            return {"success": False, "error": "The stiffness check needs scikit-fem."}
        if problem_type not in STRUCTURAL_PROBLEMS:
            return {
                "success": False,
                "error": (
                    f"The stiffness check covers beams2d and beams3d, not {problem_type}: "
                    "the thermoelastic problems couple a heat solve into their load, "
                    "and photonics2d is not structural."
                ),
            }
        npy_path = Path(npy_file_path)
        if not npy_path.exists():
            return {"success": False, "error": f"File not found: {npy_file_path}"}
        design = np.load(npy_path)
        if design.shape != _SHAPES[problem_type]:
            return {
                "success": False,
                "error": (
                    f"Expected a {problem_type} design of shape {_SHAPES[problem_type]}, got "
                    f"{design.shape}. Pass the optimizer's own .npy, before any mirroring."
                ),
            }
        if not 0 < threshold < 1:
            return {
                "success": False,
                "error": f"threshold must lie in (0, 1), got {threshold}",
            }
        if problem_type == "beams3d" and mirror_y:
            return {
                "success": False,
                "error": "beams3d is not a half model, so a mirrored part has no load case.",
            }
        warnings: list[str] = []
        if problem_type == "beams3d" and (smooth_sigma > 0 or fill_holes):
            warnings.append(
                "smooth_sigma and fill_holes do not apply to a 3D design's exported "
                "voxel solid; they were ignored."
            )

        resolved = _resolve_conditions(
            npy_path,
            problem_type,
            problem_config,
            {
                "forcedist": forcedist,
                "force_distance": force_distance,
                "forcedist_x": forcedist_x,
                "forcedist_y": forcedist_y,
            },
        )
        if isinstance(resolved, str):
            return {"success": False, "error": f"Stiffness check failed: {resolved}"}
        config, source, condition_warnings = resolved
        warnings += condition_warnings

        if problem_type == "beams2d":
            case = beams2d_load_case(100, 50, float(config["forcedist"]))
        else:
            case = beams3d_load_case(
                16, float(config["forcedist_x"]), float(config["forcedist_y"])
            )
        warnings += case.warnings

        solid = _thresholded(
            problem_type,
            design,
            threshold=threshold,
            smooth_sigma=smooth_sigma,
            fill_holes=fill_holes,
            min_component_area=min_component_area,
        )
        path = _load_path(problem_type, solid, case)

        # The self-check: both solvers on the grey design first.
        optimized = _engibench_compliance(problem_type, design, config)
        independent, _ = _solve(problem_type, _moduli(problem_type, design), case)
        agreement = abs(independent - optimized) / abs(optimized)
        self_check = {
            "engibench": optimized,
            "independent": independent,
            "rel_error": agreement,
            "tolerance": SELF_CHECK_TOLERANCE,
        }
        if not agreement <= SELF_CHECK_TOLERANCE and not path.connected:
            # A part that does not connect has a compliance set by the void
            # stiffness, ~1e9, where neither solve is well conditioned. Its answer
            # is the load path, not a number.
            self_check["applies"] = False
        elif not agreement <= SELF_CHECK_TOLERANCE:
            return {
                "success": False,
                "error": (
                    "Stiffness check failed its self-check: the independent solver gives "
                    f"{independent:.6g} for the optimized design where EngiBench gives "
                    f"{optimized:.6g}, so its number for the thresholded part is not reported."
                ),
                "self_check": self_check,
            }

        void = 0.0 if problem_type == "beams2d" else _XMIN_3D
        binary = np.where(solid, 1.0, void).astype(design.dtype)
        thresholded, load_displacement = _solve(
            problem_type, _moduli(problem_type, binary), case
        )

        change = (optimized / thresholded - 1) * 100 if path.connected else None
        if path.load_in_void:
            verdict = "The load point is in void: the thresholded part does not carry the load."
        elif change is None:
            verdict = (
                "The thresholded part does not connect the load to the supports"
                + (
                    " except through corner-only contacts, which act as hinges."
                    if path.point_contacts
                    else "."
                )
            )
        elif abs(change) < SAME_STIFFNESS_PCT:
            verdict = "The thresholded part is about as stiff as the optimized design."
        elif change > 0:
            verdict = f"The thresholded part is {change:.0f}% stiffer than the optimized design."
        else:
            verdict = f"The thresholded part is {-change:.0f}% less stiff than the optimized design."

        result: dict[str, Any] = {
            "success": True,
            "problem_type": problem_type,
            "npy_path": str(npy_path),
            "conditions": config,
            "conditions_source": source,
            "threshold": threshold,
            "compliance_optimized": optimized,
            "compliance_thresholded": thresholded,
            "stiffness_change_pct": change,
            "verdict": verdict,
            "material_fraction_optimized": float(design.mean()),
            "material_fraction_thresholded": float(solid.mean()),
            "load_path_connected": path.connected,
            "load_path_point_contacts": path.point_contacts,
            "supports_reached": path.supports_reached,
            "load_point": list(case.node),
            "load_direction": "xyz"[case.component],
            "self_check": self_check,
            "fe_model": (
                "The design grid, one element per pixel, plane stress; it is the exported "
                "outline at threshold 0.5 without smoothing."
                if problem_type == "beams2d"
                else "The exported voxel solid, one element per voxel."
            ),
            "warnings": warnings,
        }
        if (youngs_modulus_mpa is None) != (load_n is None):
            warnings.append(
                "Give both youngs_modulus_mpa and load_n for a deflection in millimetres."
            )
        elif youngs_modulus_mpa is not None and load_n is not None and path.connected:
            result["physical"] = _physical(
                problem_type,
                load_displacement,
                youngs_modulus_mpa=youngs_modulus_mpa,
                load_n=load_n,
                scale_xy=scale_xy,
                scale_z=scale_z,
                mirror_y=mirror_y,
                case=case,
            )

        message = (
            f"{verdict} Compliance: {optimized:.4g} optimized, {thresholded:.4g} thresholded "
            f"at {threshold}; material {design.mean():.1%} grey, {solid.mean():.1%} solid. "
            f"Load path: {'connected' if path.connected else 'NOT connected'} "
            f"({path.supports_reached} supports reached)."
            + (
                f" Independent solver agrees with EngiBench to {agreement:.0e}."
                if self_check.get("applies", True)
                else ""
            )
        )
        if "physical" in result:
            p = result["physical"]
            message += (
                f" Under {load_n:g} N on E = {youngs_modulus_mpa:g} MPa: "
                f"{p['deflection_mm']:.3g} mm at the load, {p['stiffness_n_per_mm']:.3g} N/mm."
            )
        result["message"] = message + "".join(f" {w}" for w in warnings)
        result["elapsed_s"] = round(time.perf_counter() - started, 2)
    except Exception as e:
        logger.exception("check_design_stiffness failed")
        return {"success": False, "error": f"Stiffness check failed: {e!s}"}
    return result
