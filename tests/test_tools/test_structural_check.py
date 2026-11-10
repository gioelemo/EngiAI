"""The independent stiffness check, and what it must agree with.

The golden tests are the reason to trust it: the independent solver must give
EngiBench's own compliance for the same design and conditions, quirks included,
or its number for the thresholded part would describe a different problem.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("skfem")
pytest.importorskip("engibench")

from engibench.problems.beams2d.backend import State
from engibench.problems.beams3d.v0 import (
    _fixed_elements,
    _force_elements_z_from_forcedist,
)

from src.tools import structural_check
from src.tools.design_conditions import conditions_path, load_conditions
from src.tools.engibench import optimize_design
from src.tools.structural_check import (
    _engibench_compliance,
    _moduli,
    _solve,
    beams2d_load_case,
    beams3d_load_case,
    check_design_stiffness,
)

_RNG = np.random.default_rng(0)
_GREY_2D = _RNG.uniform(0.0, 1.0, (50, 100))
_GREY_3D = _RNG.uniform(1e-3, 1.0, (16, 16, 16)).astype(np.float32)


def _independent(problem_type, design, case):
    return _solve(problem_type, _moduli(problem_type, design), case)[0]


# --- Golden: the same problem as EngiBench --------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("design", "expected"),
    [(np.full((50, 100), 0.35), 1183.6017518), (np.ones((50, 100)), 50.746926)],
    ids=["uniform 0.35", "all solid"],
)
def test_beams2d_reproduces_engibench_on_known_designs(design, expected):
    case = beams2d_load_case(100, 50, 0.0)

    assert _independent("beams2d", design, case) == pytest.approx(expected, rel=1e-7)
    assert _engibench_compliance(
        "beams2d", design, {"forcedist": 0.0}
    ) == pytest.approx(expected, rel=1e-7)


@pytest.mark.unit
@pytest.mark.parametrize(
    "forcedist",
    # 0.29, 0.57, 0.58: EngiBench's load index lands on an x dof (sideways load);
    # 0.255, 0.333: forcedist * nelx is no integer, so the load is interior.
    [0.0, 0.25, 0.29, 0.5, 0.57, 0.58, 0.255, 0.333, 1.0],
)
def test_beams2d_agrees_with_engibench_to_1e9(forcedist):
    case = beams2d_load_case(100, 50, forcedist)

    ours = _independent("beams2d", _GREY_2D, case)
    theirs = _engibench_compliance("beams2d", _GREY_2D, {"forcedist": forcedist})

    assert ours == pytest.approx(theirs, rel=1e-9)


def _assert_load_case_matches_engibench(forcedists):
    nelx, nely = 100, 50

    def dof(node, component):
        ix, y = node
        return 2 * ((nely + 1) * ix + (nely - y)) + component

    for forcedist in forcedists:
        case = beams2d_load_case(nelx, nely, forcedist)
        state = State.new(nelx, nely, 2.0, forcedist)
        loaded = np.flatnonzero(state.f.ravel())
        assert loaded.tolist() == [dof(case.node, case.component)], forcedist
        assert state.f.ravel()[loaded[0]] == case.value
        assert sorted(dof(n, c) for n, c in case.fixed) == sorted(state.fixed.tolist())


@pytest.mark.unit
def test_the_beams2d_load_case_is_engibenchs_dof_for_dof():
    """The same fixed dofs, loaded dof and sign, at each kind of load position."""
    _assert_load_case_matches_engibench([0.0, 0.25, 0.29, 0.333, 0.5, 0.57, 0.58, 1.0])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("forcedist", "share_of_span"), [(0.0, 0.0), (0.5, 0.25), (1.0, 0.5)]
)
def test_forcedist_runs_from_mid_span_to_above_the_support(forcedist, share_of_span):
    """What the chat tells the model (prompts.BEAMS2D_LOAD_GUIDELINE), checked here.

    The half beam's left edge is the middle of a whole beam twice its length,
    so a load forcedist along it is that share of half the span from the middle.
    """
    case = beams2d_load_case(100, 50, forcedist)

    assert case.node == (share_of_span * 200, 50)  # on the top edge
    assert case.fixed[-1] == ((100, 0), 1)  # the roller, under forcedist 1


@pytest.mark.slow
def test_the_beams2d_load_case_is_engibenchs_at_every_hundredth():
    """Every forcedist k/100: the float truncation that moves the load is irregular."""
    _assert_load_case_matches_engibench([k / 100 for k in range(101)])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("design", "fx", "fy"),
    [
        (np.full((16, 16, 16), 0.3, dtype=np.float32), 0.5, 0.5),
        (_GREY_3D, 0.25, 0.75),
    ],
    ids=["uniform 0.3", "random, off-centre"],
)
def test_beams3d_agrees_with_engibench_to_1e9(design, fx, fy):
    case = beams3d_load_case(16, fx, fy)

    ours = _independent("beams3d", design, case)
    theirs = _engibench_compliance(
        "beams3d", design, {"forcedist_x": fx, "forcedist_y": fy}
    )

    assert ours == pytest.approx(theirs, rel=1e-9)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("fx", "fy"), [(0.5, 0.5), (0.0, 0.0), (1.0, 1.0), (0.53125, 0.5), (1.3, -0.2)]
)
def test_the_beams3d_load_case_is_engibenchs(fx, fy):
    """Banker's rounding (0.53125 * 16 = 8.5 -> 8) and clipping, as EngiBench."""
    case = beams3d_load_case(16, fx, fy)

    load_mask = _force_elements_z_from_forcedist(16, 16, 16, fx, fy)
    assert [tuple(n) for n in np.argwhere(load_mask)] == [case.node]
    corners = {tuple(n) for n in np.argwhere(_fixed_elements(16, 16, 16))}
    assert {node for node, _ in case.fixed} == corners
    assert {c for _, c in case.fixed} == {0, 1, 2}


# --- The tool -----------------------------------------------------------------------------


def _design(tmp_path, monkeypatch, design):
    monkeypatch.chdir(tmp_path)
    np.save(tmp_path / "design.npy", design)
    return str(tmp_path / "design.npy")


def _two_blocks(touching):
    """A beams2d design: the loaded corner block and the roller block."""
    design = np.zeros((50, 100))
    design[0:25, 0:50] = 1  # holds the load (top-left node) and the symmetry edge
    if touching == "face":
        design[25:50, 49:100] = 1  # shares the edge x = 49..50
    elif touching == "corner":
        design[25:50, 50:100] = 1  # meets the other only at node (50, 25)
    return design


@pytest.mark.unit
@pytest.mark.parametrize(
    ("touching", "connected", "point_contacts"),
    [("face", True, False), ("corner", False, True), ("none", False, False)],
)
def test_the_load_path_is_followed_through_faces_only(
    tmp_path, monkeypatch, touching, connected, point_contacts
):
    path = _design(tmp_path, monkeypatch, _two_blocks(touching))

    result = check_design_stiffness.invoke({"npy_file_path": path, "forcedist": 0.0})

    assert result["success"], result
    assert result["load_path_connected"] is connected
    assert result["load_path_point_contacts"] is point_contacts
    if connected:
        assert result["stiffness_change_pct"] == pytest.approx(0, abs=1e-6)
    else:
        assert result["stiffness_change_pct"] is None
        assert "does not connect" in result["verdict"]
        assert result["self_check"].get("applies") is False


@pytest.mark.unit
def test_a_load_point_in_void_is_said_so(tmp_path, monkeypatch):
    design = np.ones((50, 100))
    design[:, 90:] = 0  # the load at forcedist 1.0 sits at the top-right node

    result = check_design_stiffness.invoke(
        {"npy_file_path": _design(tmp_path, monkeypatch, design), "forcedist": 1.0}
    )

    assert result["success"], result
    assert result["verdict"].startswith("The load point is in void")


@pytest.mark.unit
def test_thresholding_is_compared_with_the_optimized_design(tmp_path, monkeypatch):
    """Uniform 0.95 thresholds to all solid: stiffer by exactly 1/0.95^3.

    Not a design with void in it: a grey void of 0.05 still adds 0.05^3 of
    stiffness everywhere, and thresholding removes that, so such a design can
    come out softer.
    """
    grey = np.full((50, 100), 0.95)

    result = check_design_stiffness.invoke(
        {"npy_file_path": _design(tmp_path, monkeypatch, grey), "forcedist": 0.0}
    )

    assert result["success"], result
    assert result["self_check"]["rel_error"] < 1e-7
    assert result["stiffness_change_pct"] == pytest.approx(
        (1 / 0.95**3 - 1) * 100, rel=1e-6
    )
    assert "stiffer" in result["verdict"]
    assert "watertight" not in json.dumps(result)


@pytest.mark.unit
def test_a_failed_self_check_reports_no_thresholded_number(tmp_path, monkeypatch):
    real = structural_check._solve
    monkeypatch.setattr(
        structural_check,
        "_solve",
        lambda *a: tuple(v * 1.01 for v in real(*a)),
    )

    result = check_design_stiffness.invoke(
        {
            "npy_file_path": _design(tmp_path, monkeypatch, _two_blocks("face")),
            "forcedist": 0.0,
        }
    )

    assert result["success"] is False
    assert "self-check" in result["error"]
    assert "compliance_thresholded" not in result


@pytest.mark.unit
def test_a_real_material_and_load_give_a_deflection(tmp_path, monkeypatch):
    path = _design(tmp_path, monkeypatch, _two_blocks("face"))

    def deflection(**kwargs):
        result = check_design_stiffness.invoke(
            {"npy_file_path": path, "forcedist": 0.0, "load_n": 100.0, **kwargs}
        )
        assert result["success"], result
        return result["physical"]["deflection_mm"]

    pla = deflection(youngs_modulus_mpa=3500.0)
    assert deflection(youngs_modulus_mpa=7000.0) == pytest.approx(pla / 2)
    assert deflection(youngs_modulus_mpa=3500.0, scale_z=20.0) == pytest.approx(pla / 2)
    # The mirrored full beam: each half carries half the load.
    assert deflection(youngs_modulus_mpa=3500.0, mirror_y=True) == pytest.approx(
        pla / 2
    )


@pytest.mark.unit
def test_a_material_without_a_load_is_flagged_not_guessed(tmp_path, monkeypatch):
    result = check_design_stiffness.invoke(
        {
            "npy_file_path": _design(tmp_path, monkeypatch, _two_blocks("face")),
            "forcedist": 0.0,
            "youngs_modulus_mpa": 3500.0,
        }
    )

    assert "physical" not in result
    assert any("Give both" in w for w in result["warnings"])


@pytest.mark.unit
def test_a_3d_design_is_checked_as_its_exported_voxel_solid(tmp_path, monkeypatch):
    from src.tools.step_export import _voxel_solid

    path = _design(tmp_path, monkeypatch, _GREY_3D)

    result = check_design_stiffness.invoke(
        {
            "npy_file_path": path,
            "problem_type": "beams3d",
            "forcedist_x": 0.5,
            "forcedist_y": 0.5,
        }
    )

    assert result["success"], result
    solid, _ = _voxel_solid(_GREY_3D, threshold=0.5, min_component_area=0)
    assert result["material_fraction_thresholded"] == pytest.approx(solid.mean())
    assert result["load_direction"] == "z"


# --- Conditions ---------------------------------------------------------------------------


@pytest.mark.unit
def test_without_a_load_position_it_asks_for_one(tmp_path, monkeypatch):
    result = check_design_stiffness.invoke(
        {"npy_file_path": _design(tmp_path, monkeypatch, _two_blocks("face"))}
    )

    assert result["success"] is False
    assert "pass forcedist" in result["error"]


@pytest.mark.unit
def test_force_distance_is_taken_as_forcedist(tmp_path, monkeypatch):
    result = check_design_stiffness.invoke(
        {
            "npy_file_path": _design(tmp_path, monkeypatch, _two_blocks("face")),
            "force_distance": 0.0,
        }
    )

    assert result["success"], result
    assert result["conditions"]["forcedist"] == 0.0


@pytest.fixture
def capped_beams3d(monkeypatch):
    """Beams3D optimizing for 3 iterations, from its uniform start (no dataset)."""
    from engibench.problems.beams3d.v0 import Beams3D

    optimize = Beams3D.optimize
    monkeypatch.setattr(
        Beams3D,
        "optimize",
        lambda self, starting_point, config=None: optimize(
            self, starting_point, {**(config or {}), "max_iter": 3}
        ),
    )


@pytest.mark.unit
@pytest.mark.usefixtures("capped_beams3d")
def test_the_check_reads_the_conditions_optimize_design_saved(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EVAL_MODE", "false")
    monkeypatch.delenv("SKIP_CAD_TOOLS", raising=False)
    optimized = optimize_design.invoke(
        {
            "problem_type": "beams3d",
            "volfrac": 0.3,
            "forcedist_x": 0.25,
            "forcedist_y": 0.5,
        }
    )
    assert optimized["success"], optimized

    saved = load_conditions(optimized["design_path"])
    assert saved is not None
    assert saved["conditions"]["forcedist_x"] == 0.25

    checked = check_design_stiffness.invoke(
        {"npy_file_path": optimized["design_path"], "problem_type": "beams3d"}
    )
    assert checked["success"], checked
    assert checked["conditions_source"] == "saved with the design"
    assert checked["load_point"] == [4, 8, 16]

    overridden = check_design_stiffness.invoke(
        {
            "npy_file_path": optimized["design_path"],
            "problem_type": "beams3d",
            "forcedist_x": 0.75,
        }
    )
    assert any("differs from the 0.25" in w for w in overridden["warnings"])


@pytest.mark.unit
@pytest.mark.usefixtures("capped_beams3d")
def test_benchmark_runs_save_no_conditions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EVAL_MODE", "true")
    optimized = optimize_design.invoke(
        {
            "problem_type": "beams3d",
            "volfrac": 0.3,
            "forcedist_x": 0.25,
            "forcedist_y": 0.5,
        }
    )

    assert optimized["success"], optimized
    assert not conditions_path(optimized["design_path"]).exists()


@pytest.mark.unit
def test_a_failed_save_does_not_fail_the_optimization(tmp_path, monkeypatch, caplog):
    from src.tools import design_conditions, engibench

    monkeypatch.setenv("EVAL_MODE", "false")
    monkeypatch.delenv("SKIP_CAD_TOOLS", raising=False)

    def _broken(*_a, **_k):
        raise OSError("read-only volume")

    monkeypatch.setattr(design_conditions, "save_conditions", _broken)

    engibench._save_conditions_for_check(tmp_path / "d.npy", "beams3d", object(), 0)

    assert "Could not save the conditions" in caplog.text


# --- Refusals -----------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("design", "kwargs", "error"),
    [
        (
            np.ones((50, 100)),
            {"problem_type": "thermoelastic2d"},
            "covers beams2d and beams3d",
        ),
        (np.ones((50, 200)), {"forcedist": 0.0}, "before any mirroring"),
        (
            np.ones((50, 100)),
            {"forcedist": 0.0, "threshold": 1.0},
            "threshold must lie in",
        ),
        (
            np.ones((16, 16, 16)),
            {
                "problem_type": "beams3d",
                "mirror_y": True,
                "forcedist_x": 0.5,
                "forcedist_y": 0.5,
            },
            "not a half model",
        ),
    ],
    ids=["other problem", "mirrored array", "threshold", "mirrored 3D"],
)
def test_what_it_cannot_check_is_explained(
    tmp_path, monkeypatch, design, kwargs, error
):
    result = check_design_stiffness.invoke(
        {"npy_file_path": _design(tmp_path, monkeypatch, design), **kwargs}
    )

    assert result["success"] is False
    assert error in result["error"]
