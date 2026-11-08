"""STEP export: what a CAD program will find in the file.

Every check reads the written file back with OpenCascade, or compares it with the
STL that `convert_design_to_stl` writes from the same arguments, since the point
of the export is that the CAD part and the printed part are the same.
"""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

pytest.importorskip("OCP")

from langchain_core.messages import ToolMessage

from benchmarks.shared.scorers.output_quality_scorer import (
    _extract_watertightness_from_messages,
)
from src.tools import step_export
from src.tools.step_export import export_design_to_step
from src.tools.stl_export import convert_design_to_stl


def _export(tmp_path, monkeypatch, design, tool=export_design_to_step, **kwargs):
    monkeypatch.chdir(tmp_path)
    np.save(tmp_path / "design.npy", design)
    return tool.invoke({"npy_file_path": str(tmp_path / "design.npy"), **kwargs})


def _cube(shape, *slices):
    field = np.zeros(shape)
    field[slices] = 1.0
    return field


# --- 2D: the STL's own part ----------------------------------------------------------------


@pytest.mark.integration
def test_a_2d_design_exports_as_one_valid_solid(tmp_path, monkeypatch):
    result = _export(tmp_path, monkeypatch, np.ones((5, 8)), scale_xy=2.0, scale_z=3.0)

    assert result["success"], result
    assert result["solids"] == 1
    assert result["units"] == "mm"
    # Coplanar triangles merge: an octagonal prism (marching squares cuts each
    # convex corner), not one face per triangle.
    assert result["brep_faces"] == 10 < result["mesh_triangles"]
    assert result["solid_volume"] == pytest.approx((40 - 4 * 0.125) * 4 * 3, rel=1e-9)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("kwargs", "seed"),
    [({}, 0), ({"mirror_y": True, "scale_xy": 1.5, "scale_z": 4.0}, 1)],
)
def test_the_step_part_is_the_stl_part(tmp_path, monkeypatch, kwargs, seed):
    """Same arguments, same part: volume, area and extent agree with the STL."""
    design = np.random.default_rng(seed).uniform(0, 1, (20, 30))

    step = _export(tmp_path, monkeypatch, design, **kwargs)
    stl = _export(tmp_path, monkeypatch, design, tool=convert_design_to_stl, **kwargs)
    mesh = trimesh.load_mesh(stl["stl_path"])

    assert step["success"], step
    assert step["solid_volume"] == pytest.approx(mesh.volume, rel=1e-6)
    assert step["solid_area"] == pytest.approx(mesh.area, rel=1e-6)
    np.testing.assert_allclose(step["bounding_box"], mesh.bounds, atol=1e-6)


@pytest.mark.integration
def test_a_hole_stays_a_hole(tmp_path, monkeypatch):
    design = np.ones((5, 8))
    design[1:4, 2:6] = 0

    result = _export(tmp_path, monkeypatch, design)

    assert result["success"], result
    assert result["solids"] == 1
    assert result["solid_volume"] == pytest.approx(28 * 10, rel=1e-9)


@pytest.mark.integration
def test_separate_parts_become_separate_solids(tmp_path, monkeypatch):
    design = np.zeros((8, 8))
    design[0:3, 0:3] = 1
    design[5:8, 5:8] = 1

    result = _export(tmp_path, monkeypatch, design)

    assert result["success"], result
    assert result["solids"] == 2
    assert any("2 separate parts" in w for w in result["warnings"])


# --- 3D: the voxel solid -------------------------------------------------------------------


@pytest.mark.integration
def test_a_3d_design_exports_its_voxels_and_a_matching_stl(tmp_path, monkeypatch):
    result = _export(
        tmp_path,
        monkeypatch,
        _cube((6, 6, 6), slice(1, 5), slice(1, 5), slice(1, 5)),
        problem_type="beams3d",
        scale_xy=2.0,
    )

    assert result["success"], result
    assert result["geometry"] == "voxels"
    assert (result["solids"], result["brep_faces"]) == (1, 6)
    assert result["solid_volume"] == pytest.approx(64 * 8, rel=1e-12)
    stl = trimesh.load_mesh(result["matching_stl_path"])
    assert stl.is_watertight
    assert stl.volume == pytest.approx(result["solid_volume"], rel=1e-12)


@pytest.mark.integration
def test_an_enclosed_cavity_is_kept(tmp_path, monkeypatch):
    design = _cube((8, 8, 8), slice(1, 7), slice(1, 7), slice(1, 7))
    design[3:5, 3:5, 3:5] = 0

    result = _export(tmp_path, monkeypatch, design, problem_type="beams3d")

    assert result["success"], result
    assert (result["solids"], result["brep_faces"]) == (1, 12)
    assert result["solid_volume"] == pytest.approx(216 - 8, rel=1e-12)


@pytest.mark.integration
@pytest.mark.parametrize(
    "touching",
    ["edge", "corner", "voids at a corner"],
)
def test_parts_touching_without_a_shared_face_are_bridged(
    tmp_path, monkeypatch, touching
):
    """Otherwise the surface is non-manifold there and OCC splits the part."""
    if touching == "edge":
        design = np.zeros((4, 4, 4))
        design[0:2, 0:2, :] = 1
        design[2:4, 2:4, :] = 1
    elif touching == "corner":
        design = np.zeros((4, 4, 4))
        design[0:2, 0:2, 0:2] = 1
        design[2:4, 2:4, 2:4] = 1
    else:
        design = _cube((4, 4, 4), slice(0, 4), slice(0, 4), slice(0, 4))
        design[1, 1, 1] = design[2, 2, 2] = 0

    result = _export(tmp_path, monkeypatch, design, problem_type="beams3d")

    assert result["success"], result
    assert result["solids"] == 1
    assert any(
        "touched only along an edge or at a corner" in w for w in result["warnings"]
    )


@pytest.mark.unit
def test_bridging_leaves_a_face_connected_design_alone():
    design = _cube((5, 5, 5), slice(1, 4), slice(1, 4), slice(1, 4))
    solid, added = step_export._voxel_solid(design, threshold=0.5, min_component_area=0)

    assert added == 0
    assert solid.sum() == 27


@pytest.mark.integration
def test_3d_smoothing_options_are_reported_as_ignored(tmp_path, monkeypatch):
    result = _export(
        tmp_path,
        monkeypatch,
        _cube((6, 6, 6), slice(1, 5), slice(1, 5), slice(1, 5)),
        problem_type="beams3d",
        smooth_sigma=1.0,
    )

    assert result["success"], result
    assert any(
        "smooth_sigma and fill_holes do not apply" in w for w in result["warnings"]
    )


# --- The file ----------------------------------------------------------------------------


@pytest.mark.integration
def test_the_file_is_ap214_in_millimetres_under_outputs(tmp_path, monkeypatch):
    result = _export(
        tmp_path, monkeypatch, np.ones((4, 4)), step_file_path="anything.stp"
    )

    assert result["success"], result
    path = tmp_path / result["step_path"]
    assert path.parent.name == "outputs"
    assert path.name.startswith("beams2d_design_exported_") and path.suffix == ".step"
    text = path.read_text()
    assert "AUTOMOTIVE_DESIGN" in text
    assert "SI_UNIT(.MILLI.,.METRE.)" in text
    assert "EngiAI beams2d design" in text
    assert f"outputs/{path.name}" in result["message"]


@pytest.mark.integration
def test_a_file_that_reads_back_wrong_is_a_failure(tmp_path, monkeypatch):
    real = step_export._read_step

    def _off(path):
        back = real(path)
        return {**back, "volume": back["volume"] * 1.01}

    monkeypatch.setattr(step_export, "_read_step", _off)

    result = _export(tmp_path, monkeypatch, np.ones((4, 4)))

    assert result["success"] is False
    assert "volume differs" in result["error"]


# --- Refusals and errors -----------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize(
    ("design", "kwargs", "error"),
    [
        (None, {}, "File not found"),
        (np.ones(5), {}, "Expected a 2D or 3D array"),
        (
            np.zeros((4, 4, 4)),
            {"problem_type": "beams3d"},
            "no material above threshold",
        ),
        (np.zeros((4, 4)), {}, "STEP export failed"),
    ],
)
def test_bad_input_is_explained(tmp_path, monkeypatch, design, kwargs, error):
    if design is None:
        monkeypatch.chdir(tmp_path)
        result = export_design_to_step.invoke({"npy_file_path": "missing.npy"})
    else:
        result = _export(tmp_path, monkeypatch, design, **kwargs)

    assert result["success"] is False
    assert error in result["error"]


@pytest.mark.integration
def test_an_oversized_mesh_is_refused_not_attempted(tmp_path, monkeypatch):
    monkeypatch.setattr(step_export, "MAX_STEP_TRIANGLES", 10)

    result = _export(tmp_path, monkeypatch, np.ones((5, 8)))

    assert result["success"] is False
    assert "over the 10 limit" in result["error"]


@pytest.mark.unit
def test_without_opencascade_it_says_how_to_install_it(monkeypatch):
    monkeypatch.setattr(step_export, "step_export_available", lambda: False)

    result = export_design_to_step.invoke({"npy_file_path": "design.npy"})

    assert result == {
        "success": False,
        "error": "STEP export needs the 'cad' extra: pip install '.[cad]'",
    }


# --- The benchmark's STL scorer must not mistake it for the STL --------------------------


@pytest.mark.integration
def test_no_result_mentions_the_word_the_stl_scorer_looks_for(tmp_path, monkeypatch):
    """output_quality_scorer takes the last tool message containing it as the STL."""
    good = _export(tmp_path, monkeypatch, np.ones((4, 4)))
    bad = _export(tmp_path, monkeypatch, np.zeros((4, 4)))

    assert "watertight" not in str(good) + str(bad)


@pytest.mark.integration
def test_the_stl_scorer_still_reads_the_stl_after_a_step_export(tmp_path, monkeypatch):
    stl = _export(tmp_path, monkeypatch, np.ones((4, 4)), tool=convert_design_to_stl)
    step = _export(tmp_path, monkeypatch, np.ones((4, 4)))
    messages = [
        ToolMessage(content=str(stl), tool_call_id="1", name="convert_design_to_stl"),
        ToolMessage(content=str(step), tool_call_id="2", name="export_design_to_step"),
    ]

    metrics = _extract_watertightness_from_messages(messages, 0)

    assert metrics["is_watertight"] is True
    assert metrics["volume_mm3"] == pytest.approx(stl["volume_mm3"])


@pytest.mark.integration
def test_the_docker_self_test_passes(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    report = step_export._self_test()

    assert report["ok"], report
    assert (report["2d"]["solids"], report["3d"]["solids"]) == (1, 1)
