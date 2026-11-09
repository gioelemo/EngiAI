"""
Tests for STL export functionality.

Covers 2D array to 3D STL mesh conversion via xeltofab's extrude_2d backend:
mirroring, versioning, connectivity reporting, and the result-dict contract
that the benchmark scorer depends on. 3D designs (beams3d) are meshed directly,
and their tests check the mesh's geometry against the voxels it came from.
"""

import itertools
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import trimesh
from shapely.geometry import Point
from xeltofab import extrude

from src.tools.stl_export import (
    _check_design_connectivity,
    _get_versioned_filename,
    _mirror_beam_along_y,
    convert_design_to_stl,
    outline_2d,
)

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def sample_2d_array():
    """Simple 2D binary array for testing."""
    return np.array([[1, 0, 1], [0, 1, 0], [1, 1, 1]])


@pytest.fixture
def sample_half_beam():
    """Simple half-beam array for mirroring tests."""
    return np.array([[1, 1], [0, 1], [1, 1]])


@pytest.fixture
def empty_array():
    """All-zeros array."""
    return np.zeros((3, 3))


@pytest.fixture
def solid_design():
    """Fully-filled design that produces a clean watertight mesh."""
    return np.ones((5, 5))


# ============================================================================
# _mirror_beam_along_y
# ============================================================================


@pytest.mark.unit
def test_mirror_beam_along_y_basic(sample_half_beam):
    result = _mirror_beam_along_y(sample_half_beam)
    assert result.shape == (3, 4)
    expected = np.array([[1, 1, 1, 1], [1, 0, 0, 1], [1, 1, 1, 1]])
    np.testing.assert_array_equal(result, expected)


@pytest.mark.unit
def test_mirror_beam_along_y_symmetry(sample_half_beam):
    result = _mirror_beam_along_y(sample_half_beam)
    left = result[:, : result.shape[1] // 2]
    right = result[:, result.shape[1] // 2 :]
    np.testing.assert_array_equal(left, np.fliplr(right))


@pytest.mark.unit
def test_mirror_beam_single_column():
    single_col = np.array([[1], [0], [1]])
    result = _mirror_beam_along_y(single_col)
    assert result.shape == (3, 2)
    np.testing.assert_array_equal(result, np.array([[1, 1], [0, 0], [1, 1]]))


# ============================================================================
# _check_design_connectivity
# ============================================================================


@pytest.mark.unit
def test_connectivity_single_connected_component():
    connected = np.array([[1, 1, 0], [0, 1, 0], [0, 1, 1]])
    is_connected, num_components = _check_design_connectivity(connected)
    assert is_connected is True
    assert num_components == 1


@pytest.mark.unit
def test_connectivity_diagonal_connection():
    diagonal = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    is_connected, num_components = _check_design_connectivity(diagonal)
    assert is_connected is True
    assert num_components == 1


@pytest.mark.unit
def test_connectivity_disconnected_components():
    disconnected = np.array([[1, 0, 1], [0, 0, 0], [1, 0, 1]])
    is_connected, num_components = _check_design_connectivity(disconnected)
    assert is_connected is False
    assert num_components == 4


@pytest.mark.unit
def test_connectivity_two_components():
    two_bars = np.array([[1, 1, 1], [0, 0, 0], [1, 1, 1]])
    is_connected, num_components = _check_design_connectivity(two_bars)
    assert is_connected is False
    assert num_components == 2


@pytest.mark.unit
def test_connectivity_empty_design():
    is_connected, num_components = _check_design_connectivity(np.zeros((3, 3)))
    assert is_connected is False
    assert num_components == 0


@pytest.mark.unit
def test_connectivity_full_design():
    is_connected, num_components = _check_design_connectivity(np.ones((5, 5)))
    assert is_connected is True
    assert num_components == 1


@pytest.mark.unit
def test_connectivity_threshold_applied():
    continuous = np.array([[0.8, 0.3, 0.9], [0.2, 0.7, 0.1], [0.6, 0.4, 0.8]])
    is_connected, num_components = _check_design_connectivity(continuous)
    assert is_connected is True
    assert num_components == 1


@pytest.mark.unit
def test_connectivity_single_cell():
    is_connected, num_components = _check_design_connectivity(np.array([[1]]))
    assert is_connected is True
    assert num_components == 1


@pytest.mark.unit
def test_connectivity_custom_threshold_changes_topology():
    """Lowering the threshold should re-connect components that the default cutoff splits."""
    # Two solid blocks linked by a bridge of mid-density cells (0.4).
    # At the default cutoff (0.5), the bridge is void → 2 components.
    # At threshold=0.3, the bridge becomes solid → 1 component.
    field = np.array(
        [
            [0.9, 0.9, 0.4, 0.9, 0.9],
            [0.9, 0.9, 0.4, 0.9, 0.9],
            [0.0, 0.0, 0.4, 0.0, 0.0],
            [0.9, 0.9, 0.4, 0.9, 0.9],
            [0.9, 0.9, 0.4, 0.9, 0.9],
        ]
    )
    is_conn_default, n_default = _check_design_connectivity(field)
    is_conn_low, n_low = _check_design_connectivity(field, threshold=0.3)

    assert is_conn_default is False
    assert n_default > 1
    assert is_conn_low is True
    assert n_low == 1


@pytest.mark.integration
def test_thermoelastic_connectivity_uses_user_threshold(tmp_path, monkeypatch):
    """Regression: thermoelastic2d non_zero_cells and num_components must agree on the same cutoff.

    Pre-fix, _check_design_connectivity hardcoded CELL_THRESHOLD=0.5 while
    non_zero_count used the user's threshold. With threshold=0.3 on a field
    whose values fall between 0.3 and 0.5, the result dict would report
    non_zero_cells > 0 but num_components = 0 — a self-contradiction.
    """
    monkeypatch.chdir(tmp_path)
    # All cells at 0.4: solid at threshold=0.3, void at the default 0.5.
    field = np.full((5, 5), 0.4, dtype=np.float32)
    npy_path = tmp_path / "design.npy"
    np.save(npy_path, field)

    result = convert_design_to_stl.invoke(
        {
            "npy_file_path": str(npy_path),
            "problem_type": "thermoelastic2d",
            "threshold": 0.3,
        }
    )

    assert result["success"] is True
    # Both signals must reflect the threshold=0.3 segmentation.
    assert result["non_zero_cells"] == 25  # entire 5x5 above 0.3
    assert result["num_components"] == 1
    assert result["connected_design"] is True


# ============================================================================
# convert_design_to_stl — error paths
# ============================================================================


@pytest.mark.unit
def test_convert_design_missing_file():
    result = convert_design_to_stl.invoke({"npy_file_path": "nonexistent.npy"})
    assert result["success"] is False
    assert "File not found" in result["error"]


@pytest.mark.unit
def test_convert_design_wrong_dimensions(tmp_path):
    wrong_dim = np.ones((3, 3, 3, 3))
    npy_path = tmp_path / "wrong_dim.npy"
    np.save(npy_path, wrong_dim)

    result = convert_design_to_stl.invoke({"npy_file_path": str(npy_path)})
    assert result["success"] is False
    assert "Expected a 2D or 3D array, got 4D" in result["error"]


# ============================================================================
# convert_design_to_stl — happy paths (integration with real xeltofab)
# ============================================================================


@pytest.mark.integration
def test_convert_design_basic(tmp_path, monkeypatch, sample_2d_array):
    """Basic conversion writes an STL and returns success."""
    monkeypatch.chdir(tmp_path)
    npy_path = tmp_path / "design.npy"
    np.save(npy_path, sample_2d_array)

    result = convert_design_to_stl.invoke({"npy_file_path": str(npy_path)})

    assert result["success"] is True
    assert "stl_path" in result
    assert Path(result["stl_path"]).exists()
    assert result["num_triangles"] > 0
    assert result["num_faces"] == result["num_triangles"]
    assert result["non_zero_cells"] == 6  # six 1s in the sample array


@pytest.mark.integration
def test_convert_design_with_mirroring(tmp_path, monkeypatch, sample_half_beam):
    """mirror_y=True doubles the width and reports mirrored=True."""
    monkeypatch.chdir(tmp_path)
    npy_path = tmp_path / "half_beam.npy"
    np.save(npy_path, sample_half_beam)

    result = convert_design_to_stl.invoke(
        {"npy_file_path": str(npy_path), "mirror_y": True}
    )

    assert result["success"] is True
    assert result["mirrored"] is True
    # Original (3, 2) → mirrored width (3, 4)
    assert result["design_shape"] == (3, 4)


@pytest.mark.integration
def test_convert_design_custom_scaling(tmp_path, monkeypatch, solid_design):
    """scale_xy and scale_z are echoed and applied to the mesh bounds."""
    monkeypatch.chdir(tmp_path)
    npy_path = tmp_path / "design.npy"
    np.save(npy_path, solid_design)

    result = convert_design_to_stl.invoke(
        {
            "npy_file_path": str(npy_path),
            "scale_xy": 2.0,
            "scale_z": 15.0,
        }
    )

    assert result["success"] is True
    assert result["scale_xy"] == 2.0
    assert result["scale_z"] == 15.0


# ============================================================================
# 2D geometry: the printed part spans the design grid, the right way up.
# Unpadded, xeltofab clipped the outline to pixel centres: a solid 100x50
# design printed 99x49 and every border member half a pixel thinner.
# ============================================================================


def _export_2d(tmp_path, monkeypatch, design, **kwargs):
    monkeypatch.chdir(tmp_path)
    np.save(tmp_path / "design.npy", design)
    result = convert_design_to_stl.invoke(
        {"npy_file_path": str(tmp_path / "design.npy"), **kwargs}
    )
    assert result["success"], result
    return result, trimesh.load_mesh(result["stl_path"])


@pytest.mark.integration
def test_a_solid_2d_design_spans_the_whole_design_grid(tmp_path, monkeypatch):
    result, mesh = _export_2d(
        tmp_path, monkeypatch, np.ones((5, 8)), scale_xy=2.0, scale_z=3.0
    )

    np.testing.assert_allclose(mesh.bounds, [[0, 0, 0], [16, 10, 3]], atol=1e-9)
    # Marching squares cuts each convex corner by a quarter-pixel triangle.
    assert result["volume_mm3"] == pytest.approx((8 * 5 - 4 * 0.125) * 4 * 3)
    assert result["is_watertight"] is True


@pytest.mark.integration
@pytest.mark.parametrize(
    ("threshold", "walls"),
    [
        # Material grows into the void, but never past the design domain.
        (0.3, [0.0, 4.2, 4.8, 8.0]),
        # Material shrinks, at the border exactly as inside.
        (0.7, [0.2, 3.8, 5.2, 7.8]),
    ],
)
def test_walls_move_with_the_threshold_at_the_border_as_inside(
    tmp_path, monkeypatch, threshold, walls
):
    """At level t a wall sits 1 - t from its solid pixel's centre."""
    design = np.ones((5, 8))
    design[:, 4] = 0  # a void column: one interior wall either side of it

    _, mesh = _export_2d(tmp_path, monkeypatch, design, threshold=threshold)

    np.testing.assert_allclose(_walls_at(mesh, y=2.5), walls, atol=1e-6)


def _walls_at(mesh, y):
    """x of every side wall the line at height ``y`` crosses.

    The cut through the caps also has vertices wherever it crosses their
    triangulation; only its vertical segments are walls.
    """
    cut = mesh.section(plane_origin=[0, y, 1], plane_normal=[0, 1, 0])
    walls = set()
    for entity in cut.entities:
        points = cut.vertices[entity.points]
        for a, b in itertools.pairwise(points):
            if abs(a[0] - b[0]) < 1e-9 and abs(a[2] - b[2]) > 1e-9:
                walls.add(round(float(a[0]), 6))
    return sorted(walls)


@pytest.mark.integration
def test_the_first_image_row_prints_on_top(tmp_path, monkeypatch):
    """Row 0 is the loaded edge of a beams2d design, so it must end up at max y."""
    design = np.zeros((5, 8))
    design[0, :] = 1

    _, mesh = _export_2d(tmp_path, monkeypatch, design)

    np.testing.assert_allclose(mesh.bounds[:, 1], [4, 5], atol=1e-9)


@pytest.mark.integration
def test_a_border_member_keeps_its_full_thickness(tmp_path, monkeypatch):
    """A 2-pixel top chord used to print 1.5 pixels thick."""
    design = np.zeros((10, 20))
    design[0:2, :] = 1

    _, mesh = _export_2d(tmp_path, monkeypatch, design)

    np.testing.assert_allclose(mesh.extents[:2], [20, 2], atol=1e-9)


@pytest.mark.integration
def test_a_mirrored_half_beam_doubles_the_width(tmp_path, monkeypatch):
    design = np.zeros((10, 20))
    design[0:2, :] = 1
    design[:, 0:2] = 1

    _, mesh = _export_2d(tmp_path, monkeypatch, design, mirror_y=True)

    np.testing.assert_allclose(mesh.bounds[:, :2], [[0, 0], [40, 10]], atol=1e-9)


# A crop of a checkerboarded beams2d design. Its rings touch at saddle points,
# where xeltofab's own polygonize gave a hole to a shell it only touches, and
# its union raised a GEOSException: the export crashed.
CHECKERBOARD = np.array(
    [
        [1, 1, 1, 1, 0, 1],
        [1, 1, 1, 1, 1, 0],
        [1, 1, 1, 0, 1, 1],
        [1, 1, 0, 1, 0, 1],
        [0, 1, 1, 0, 1, 1],
        [1, 0, 1, 1, 1, 1],
    ],
    dtype=float,
)


def _pixels_inside(outline, shape):
    """Which pixels' centres the outline covers, as an image (row 0 on top)."""
    rows, cols = shape
    return np.array(
        [
            [outline.contains(Point(c + 0.5, rows - r - 0.5)) for c in range(cols)]
            for r in range(rows)
        ]
    )


@pytest.mark.integration
def test_a_checkerboarded_design_exports_as_its_pixels(tmp_path, monkeypatch):
    outline = outline_2d(CHECKERBOARD)
    result, mesh = _export_2d(tmp_path, monkeypatch, CHECKERBOARD, scale_z=1.0)

    assert outline.is_valid
    np.testing.assert_array_equal(
        _pixels_inside(outline, CHECKERBOARD.shape), CHECKERBOARD == 1
    )
    assert result["is_watertight"] is True
    assert mesh.volume == pytest.approx(outline.area)


@pytest.mark.integration
def test_an_island_in_a_void_leaves_the_void_open(tmp_path, monkeypatch):
    """xeltofab gave the void to the island, and the void printed solid."""
    design = np.ones((12, 12))
    design[3:9, 3:9] = 0
    design[5:7, 5:7] = 1

    result, _ = _export_2d(tmp_path, monkeypatch, design, scale_z=1.0)

    # The block and the island lose their corners; the void gains its back.
    assert result["volume_mm3"] == pytest.approx(144 - 36 + 4 - 4 * 0.125)
    np.testing.assert_array_equal(
        _pixels_inside(outline_2d(design), (12, 12)), design == 1
    )


@pytest.mark.integration
@pytest.mark.parametrize("level", [0.5, 0.3])
def test_the_outline_is_xeltofabs_where_xeltofab_is_right(level):
    design = np.ones((12, 16))
    design[3:9, 3:7] = 0
    design[4:8, 10:13] = 0
    design[0, :] = 0.4  # solid only at the lower level

    ours = outline_2d(design, level=level)
    with patch(
        "src.tools.stl_export._enclosed_region", side_effect=extrude._polygonize
    ):
        theirs = outline_2d(design, level=level)

    assert ours.symmetric_difference(theirs).area < 1e-9


# ============================================================================
# Scorer-contract regression — these keys MUST be in the result dict.
# task_completion_scorer.py reads them by name at lines 629-637.
# ============================================================================


@pytest.mark.integration
def test_result_dict_preserves_scorer_contract(tmp_path, monkeypatch, solid_design):
    """The benchmark scorer reads these exact keys — they must always be present."""
    monkeypatch.chdir(tmp_path)
    npy_path = tmp_path / "design.npy"
    np.save(npy_path, solid_design)

    result = convert_design_to_stl.invoke(
        {
            "npy_file_path": str(npy_path),
            "scale_xy": 1.5,
            "scale_z": 12.0,
            "mirror_y": False,
            "threshold": 0.5,
        }
    )

    # Scorer keys from task_completion_scorer.py:629-637
    required_keys = {
        "success",
        "stl_path",
        "num_vertices",
        "num_faces",
        "scale_xy",
        "scale_z",
        "mirrored",
        "threshold",
        "message",
    }
    assert required_keys.issubset(result.keys())
    assert result["scale_xy"] == 1.5
    assert result["scale_z"] == 12.0
    assert result["mirrored"] is False
    assert result["threshold"] == 0.5


@pytest.mark.integration
def test_result_dict_full_field_set(tmp_path, monkeypatch, solid_design):
    """All historically-published result fields are still present."""
    monkeypatch.chdir(tmp_path)
    npy_path = tmp_path / "design.npy"
    np.save(npy_path, solid_design)

    result = convert_design_to_stl.invoke({"npy_file_path": str(npy_path)})

    expected = {
        "success",
        "stl_path",
        "npy_path",
        "design_shape",
        "num_triangles",
        "num_faces",
        "num_vertices",
        "non_zero_cells",
        "connected_design",
        "num_components",
        "scale_xy",
        "scale_z",
        "mirrored",
        "threshold",
        "is_watertight",
        "volume_mm3",
        "surface_area_mm2",
        "watertight_check_available",
        "message",
    }
    assert expected.issubset(result.keys())


# ============================================================================
# xeltofab parameter pass-through (unit tests with mocking)
# ============================================================================


@pytest.mark.unit
def test_xeltofab_extra_params_forwarded(tmp_path, monkeypatch, solid_design):
    """smooth_sigma, fill_holes, min_component_area must reach extrude_2d."""
    monkeypatch.chdir(tmp_path)
    npy_path = tmp_path / "design.npy"
    np.save(npy_path, solid_design)

    fake_mesh = MagicMock()
    fake_mesh.faces = np.zeros((10, 3))
    fake_mesh.vertices = np.zeros((20, 3))
    fake_mesh.is_watertight = True
    fake_mesh.volume = 100.0
    fake_mesh.area = 50.0

    with patch("src.tools.stl_export.extrude_2d", return_value=fake_mesh) as mock_extr:
        result = convert_design_to_stl.invoke(
            {
                "npy_file_path": str(npy_path),
                "smooth_sigma": 0.8,
                "fill_holes": True,
                "min_component_area": 5,
                "threshold": 0.4,
                "scale_z": 12.0,
            }
        )

    assert result["success"] is True
    kwargs = mock_extr.call_args.kwargs
    assert kwargs["thickness"] == 12.0
    assert kwargs["level"] == 0.4
    assert kwargs["field_type"] == "density"
    assert kwargs["smooth_sigma"] == 0.8
    assert kwargs["fill_holes"] is True
    assert kwargs["min_component_area"] == 5


@pytest.mark.unit
def test_scale_xy_triggers_apply_scale(tmp_path, monkeypatch, solid_design):
    """scale_xy != 1.0 must call tmesh.apply_scale; scale_xy == 1.0 must not."""
    monkeypatch.chdir(tmp_path)
    npy_path = tmp_path / "design.npy"
    np.save(npy_path, solid_design)

    fake_mesh = MagicMock()
    fake_mesh.faces = np.zeros((10, 3))
    fake_mesh.vertices = np.zeros((20, 3))
    fake_mesh.is_watertight = True
    fake_mesh.volume = 100.0
    fake_mesh.area = 50.0

    with patch("src.tools.stl_export.extrude_2d", return_value=fake_mesh):
        convert_design_to_stl.invoke({"npy_file_path": str(npy_path), "scale_xy": 2.5})

    fake_mesh.apply_scale.assert_called_once_with([2.5, 2.5, 1.0])

    # Reset and verify the scale_xy==1.0 case skips apply_scale
    fake_mesh.reset_mock()
    with patch("src.tools.stl_export.extrude_2d", return_value=fake_mesh):
        convert_design_to_stl.invoke({"npy_file_path": str(npy_path), "scale_xy": 1.0})

    fake_mesh.apply_scale.assert_not_called()


# ============================================================================
# Naming pattern
# ============================================================================


@pytest.mark.integration
def test_default_output_path_pattern(tmp_path, monkeypatch, solid_design):
    """Default output path follows {problem_type}_design_exported_<timestamp>_N.stl."""
    import re

    monkeypatch.chdir(tmp_path)
    npy_path = tmp_path / "design.npy"
    np.save(npy_path, solid_design)

    result = convert_design_to_stl.invoke(
        {"npy_file_path": str(npy_path), "problem_type": "beams2d"}
    )

    assert result["success"] is True
    pattern = r"beams2d_design_exported_\d{8}_\d{6}_\d{3}_\d+\.stl"
    assert re.search(pattern, result["stl_path"]), result["stl_path"]


@pytest.mark.integration
def test_output_always_in_outputs_dir(tmp_path, monkeypatch, solid_design):
    """Even when stl_file_path points elsewhere, output is redirected to outputs/."""
    monkeypatch.chdir(tmp_path)
    npy_path = tmp_path / "design.npy"
    np.save(npy_path, solid_design)

    result = convert_design_to_stl.invoke(
        {
            "npy_file_path": str(npy_path),
            "stl_file_path": "somewhere/else/file.stl",
        }
    )

    assert result["success"] is True
    assert "outputs" in result["stl_path"]


# ============================================================================
# xeltofab extra kwargs — behavior and edge cases
# ============================================================================


@pytest.fixture
def noisy_field():
    """A 10x10 solid block plus a single-pixel noise blob at (1, 1).

    The blob has area 1, so min_component_area >= 2 should drop it from the mesh.
    """
    field = np.zeros((20, 20), dtype=np.float32)
    field[5:15, 5:15] = 1.0  # main 10x10 component (area 100)
    field[1, 1] = 1.0  # 1-pixel noise blob
    return field


@pytest.mark.integration
def test_min_component_area_filters_small_blobs(tmp_path, monkeypatch, noisy_field):
    """Raising min_component_area drops small disconnected blobs from the mesh."""
    monkeypatch.chdir(tmp_path)
    npy_path = tmp_path / "noisy.npy"
    np.save(npy_path, noisy_field)

    no_filter = convert_design_to_stl.invoke(
        {"npy_file_path": str(npy_path), "min_component_area": 0}
    )
    filtered = convert_design_to_stl.invoke(
        {"npy_file_path": str(npy_path), "min_component_area": 10}
    )

    assert no_filter["success"] is True
    assert filtered["success"] is True
    # Filtering the 1-px blob reduces mesh complexity.
    assert filtered["num_faces"] < no_filter["num_faces"]
    assert filtered["is_watertight"] is True


@pytest.mark.integration
def test_min_component_area_too_large_is_graceful_error(
    tmp_path, monkeypatch, solid_design
):
    """A min_component_area that filters out everything is a tool failure, not a crash."""
    monkeypatch.chdir(tmp_path)
    npy_path = tmp_path / "design.npy"
    np.save(npy_path, solid_design)

    result = convert_design_to_stl.invoke(
        {"npy_file_path": str(npy_path), "min_component_area": 100_000}
    )

    assert result["success"] is False
    # xeltofab's message mentions threshold/material when no geometry survives.
    assert "STL conversion failed" in result["error"]


@pytest.mark.integration
def test_smooth_sigma_positive_produces_watertight_mesh(
    tmp_path, monkeypatch, solid_design
):
    """A reasonable smoothing sigma still yields a watertight mesh."""
    monkeypatch.chdir(tmp_path)
    npy_path = tmp_path / "design.npy"
    np.save(npy_path, solid_design)

    result = convert_design_to_stl.invoke(
        {"npy_file_path": str(npy_path), "smooth_sigma": 2.0}
    )

    assert result["success"] is True
    assert result["is_watertight"] is True


@pytest.mark.integration
def test_smooth_sigma_negative_is_graceful_error(tmp_path, monkeypatch, solid_design):
    """xeltofab rejects negative sigma; the tool surfaces this as success=False."""
    monkeypatch.chdir(tmp_path)
    npy_path = tmp_path / "design.npy"
    np.save(npy_path, solid_design)

    result = convert_design_to_stl.invoke(
        {"npy_file_path": str(npy_path), "smooth_sigma": -1.0}
    )

    assert result["success"] is False
    assert "smooth_sigma" in result["error"]


@pytest.mark.integration
def test_fill_holes_with_custom_threshold(tmp_path, monkeypatch):
    """fill_holes is compatible with a non-default threshold on continuous designs."""
    monkeypatch.chdir(tmp_path)
    field = np.full((10, 10), 0.5, dtype=np.float32)
    field[4:6, 4:6] = 0.2  # below 0.4 threshold = void region
    npy_path = tmp_path / "holey.npy"
    np.save(npy_path, field)

    result = convert_design_to_stl.invoke(
        {
            "npy_file_path": str(npy_path),
            "problem_type": "thermoelastic2d",
            "threshold": 0.4,
            "fill_holes": True,
        }
    )

    assert result["success"] is True
    assert result["is_watertight"] is True


@pytest.mark.integration
def test_all_zero_field_is_graceful_error(tmp_path, monkeypatch):
    """All-void input is reported as a tool failure rather than crashing the agent."""
    monkeypatch.chdir(tmp_path)
    empty = np.zeros((5, 5), dtype=np.float32)
    npy_path = tmp_path / "empty.npy"
    np.save(npy_path, empty)

    result = convert_design_to_stl.invoke({"npy_file_path": str(npy_path)})

    assert result["success"] is False
    assert "STL conversion failed" in result["error"]


@pytest.mark.integration
def test_all_extras_combined_with_mirror_and_scale(
    tmp_path, monkeypatch, sample_half_beam
):
    """Sanity: every new kwarg combined with mirror+scale produces a valid mesh."""
    monkeypatch.chdir(tmp_path)
    npy_path = tmp_path / "design.npy"
    np.save(npy_path, sample_half_beam.astype(np.float32))

    result = convert_design_to_stl.invoke(
        {
            "npy_file_path": str(npy_path),
            "mirror_y": True,
            "scale_xy": 2.0,
            "scale_z": 12.0,
            "threshold": 0.5,
            "smooth_sigma": 0.5,
            "fill_holes": True,
            "min_component_area": 1,
        }
    )

    assert result["success"] is True
    assert result["mirrored"] is True
    assert result["is_watertight"] is True
    assert result["scale_xy"] == 2.0
    assert result["scale_z"] == 12.0


# ============================================================================
# Watertightness contract — the "watertight-by-construction" guarantee
# from xeltofab must survive export, apply_scale, mirroring, and the
# continuous (thermoelastic2d) path. Regressions in xeltofab itself or
# in our pipeline (e.g. apply_scale order, threshold handling) should
# fail one of these tests.
# ============================================================================


@pytest.mark.integration
def test_default_export_is_watertight(tmp_path, monkeypatch, solid_design):
    """Baseline: a default conversion reports watertight AND the exported file
    re-loads as watertight (round-trip catches both xeltofab regressions
    and STL-export corruption)."""
    monkeypatch.chdir(tmp_path)
    npy_path = tmp_path / "design.npy"
    np.save(npy_path, solid_design)

    result = convert_design_to_stl.invoke({"npy_file_path": str(npy_path)})

    assert result["success"] is True
    assert result["is_watertight"] is True
    assert result["volume_mm3"] is not None
    assert result["volume_mm3"] > 0

    # Strongest guarantee: load the exported STL fresh and re-verify.
    reloaded = trimesh.load_mesh(result["stl_path"])
    assert reloaded.is_watertight, "Exported STL is not watertight after reload"
    # Volume must agree with what the tool reported (within 1% — trimesh's
    # is_watertight + volume are pure numerics, so they should match exactly,
    # but allow a small tolerance for float-precision drift through the file).
    assert abs(reloaded.volume - result["volume_mm3"]) / result["volume_mm3"] < 0.01


@pytest.mark.integration
def test_scale_xy_preserves_watertight(tmp_path, monkeypatch, solid_design):
    """apply_scale([scale_xy, scale_xy, 1.0]) must not break the manifold."""
    monkeypatch.chdir(tmp_path)
    npy_path = tmp_path / "design.npy"
    np.save(npy_path, solid_design)

    result = convert_design_to_stl.invoke(
        {"npy_file_path": str(npy_path), "scale_xy": 3.0, "scale_z": 8.0}
    )

    assert result["success"] is True
    assert result["is_watertight"] is True

    reloaded = trimesh.load_mesh(result["stl_path"])
    assert reloaded.is_watertight
    # Volume should scale as scale_xy^2 * scale_z relative to unit scale.
    # We don't assert an absolute value (xeltofab's marching-cubes bounds
    # depend on the field, not the array shape), but we do check the
    # volume grew by roughly scale_xy^2 compared to scale_xy=1.
    baseline = convert_design_to_stl.invoke(
        {"npy_file_path": str(npy_path), "scale_xy": 1.0, "scale_z": 8.0}
    )
    ratio = result["volume_mm3"] / baseline["volume_mm3"]
    assert 8.5 < ratio < 9.5, f"Expected ~9x volume for 3x XY scale, got {ratio:.2f}x"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("config", "field_factory"),
    [
        pytest.param(
            {"problem_type": "beams2d"},
            lambda: np.ones((6, 6), dtype=np.float32),
            id="solid-binary",
        ),
        pytest.param(
            {"problem_type": "beams2d", "mirror_y": True},
            # Use a half-beam so mirror_y actually does something meaningful.
            lambda: np.array([[1, 1, 0], [1, 1, 1], [1, 1, 0]], dtype=np.float32),
            id="mirrored-half-beam",
        ),
        pytest.param(
            {"problem_type": "thermoelastic2d", "threshold": 0.35},
            # Continuous field: values straddle the 0.35 threshold.
            lambda: np.linspace(0.1, 0.9, 36).reshape(6, 6).astype(np.float32),
            id="continuous-threshold",
        ),
        pytest.param(
            {"scale_xy": 2.5, "scale_z": 15.0},
            lambda: np.ones((6, 6), dtype=np.float32),
            id="non-default-scaling",
        ),
    ],
)
def test_watertight_across_configurations(tmp_path, monkeypatch, config, field_factory):
    """Watertightness must hold across all the realistic agent invocation paths."""
    monkeypatch.chdir(tmp_path)
    npy_path = tmp_path / "design.npy"
    np.save(npy_path, field_factory())

    result = convert_design_to_stl.invoke({"npy_file_path": str(npy_path), **config})

    assert result["success"] is True, result.get("error")
    assert result["is_watertight"] is True

    reloaded = trimesh.load_mesh(result["stl_path"])
    assert reloaded.is_watertight, f"Reloaded STL not watertight for config {config}"


# ============================================================================
# _get_versioned_filename
# ============================================================================


@pytest.mark.unit
def test_versioned_filename_nonexistent_file(tmp_path):
    p = tmp_path / "beam.stl"
    assert _get_versioned_filename(p) == p


@pytest.mark.unit
def test_versioned_filename_adds_v1(tmp_path):
    p = tmp_path / "beam.stl"
    p.touch()
    assert _get_versioned_filename(p) == tmp_path / "beam_v1.stl"


@pytest.mark.unit
def test_versioned_filename_increments_existing_version(tmp_path):
    p = tmp_path / "beam_v2.stl"
    p.touch()
    assert _get_versioned_filename(p) == tmp_path / "beam_v3.stl"


@pytest.mark.unit
def test_versioned_filename_skips_taken_versions(tmp_path):
    (tmp_path / "beam.stl").touch()
    (tmp_path / "beam_v1.stl").touch()
    (tmp_path / "beam_v2.stl").touch()
    assert _get_versioned_filename(tmp_path / "beam.stl") == tmp_path / "beam_v3.stl"


# ============================================================================
# convert_design_to_stl — 3D designs (beams3d)
# ============================================================================


def _export_3d(tmp_path, monkeypatch, design, **args):
    monkeypatch.chdir(tmp_path)
    npy_path = tmp_path / "design3d.npy"
    np.save(npy_path, design.astype(np.float32))
    result = convert_design_to_stl.invoke(
        {"npy_file_path": str(npy_path), "problem_type": "beams3d", **args}
    )
    assert result["success"] is True, result
    return result, trimesh.load_mesh(result["stl_path"])


def _block(shape=(16, 16, 16), corner=(0, 0, 0), size=6):
    """A solid cube of ``size`` voxels at ``corner``, indexed [y, x, z]."""
    field = np.zeros(shape)
    y, x, z = corner
    field[y : y + size, x : x + size, z : z + size] = 1.0
    return field


@pytest.mark.integration
def test_3d_block_meshes_to_its_voxels(tmp_path, monkeypatch):
    """One voxel is one unit, the mesh is closed and wound outward.

    The block touches the grid's corner: unpadded, marching cubes would leave
    those faces open.
    """
    result, mesh = _export_3d(tmp_path, monkeypatch, _block())

    assert result["is_watertight"] is True
    assert result["volume_mm3"] == pytest.approx(216, rel=0.03)  # > 0: outward
    np.testing.assert_allclose(mesh.bounds, [[0, 0, 0], [6, 6, 6]], atol=0.1)
    assert result["non_zero_cells"] == 216
    assert result["design_shape"] == (16, 16, 16)
    assert "6x6" not in result["message"]
    assert "16x16x16 voxels, 1.0 units per voxel" in result["message"]


@pytest.mark.integration
def test_3d_axes_come_out_as_x_y_z(tmp_path, monkeypatch):
    """beams3d designs are indexed [y, x, z]; the STL must read [x, y, z]."""
    field = np.zeros((16, 16, 16))
    field[0:2, 0:8, 0:4] = 1.0  # 2 deep in y, 8 wide in x, 4 tall in z

    _, mesh = _export_3d(tmp_path, monkeypatch, field)

    np.testing.assert_allclose(mesh.extents, [8, 2, 4], atol=0.1)


@pytest.mark.integration
def test_3d_scale_xy_sets_the_voxel_size_on_every_axis(tmp_path, monkeypatch):
    result, mesh = _export_3d(tmp_path, monkeypatch, _block(), scale_xy=2.5)

    np.testing.assert_allclose(mesh.extents, [15, 15, 15], atol=0.25)
    assert result["volume_mm3"] == pytest.approx(216 * 2.5**3, rel=0.03)


@pytest.mark.integration
def test_3d_mirror_reflects_along_x(tmp_path, monkeypatch):
    result, mesh = _export_3d(tmp_path, monkeypatch, _block(), mirror_y=True)

    assert result["design_shape"] == (16, 32, 16)
    assert result["num_components"] == 2
    # 32 wide, so upsampled only 2x: smoothing overshoots a little more.
    np.testing.assert_allclose(mesh.extents, [32, 6, 6], atol=0.15)
    assert result["volume_mm3"] == pytest.approx(2 * 216, rel=0.03)


@pytest.mark.integration
def test_3d_min_component_area_counts_voxels(tmp_path, monkeypatch):
    field = _block()
    field[12, 12, 12] = 1.0  # a lone voxel, far from the block

    result, mesh = _export_3d(tmp_path, monkeypatch, field, min_component_area=2)

    assert result["num_components"] == 2, "reported before filtering, as in 2D"
    assert len(mesh.split(only_watertight=False)) == 1


@pytest.mark.integration
def test_3d_says_scale_z_does_not_apply(tmp_path, monkeypatch):
    result, mesh = _export_3d(tmp_path, monkeypatch, _block(), scale_z=20.0)

    assert "scale_z applies only to 2D designs" in result["message"]
    np.testing.assert_allclose(mesh.extents, [6, 6, 6], atol=0.1)


@pytest.mark.unit
def test_3d_connectivity_counts_diagonal_voxels_as_connected():
    """Corner-touching voxels share a vertex: 26-connectivity, not 6."""
    field = np.zeros((4, 4, 4))
    field[0, 0, 0] = field[1, 1, 1] = 1.0
    assert _check_design_connectivity(field) == (True, 1)

    field[3, 3, 3] = 1.0  # separated by a void cell
    assert _check_design_connectivity(field) == (False, 2)
