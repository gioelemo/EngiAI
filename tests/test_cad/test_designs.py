"""Optimized designs as part bodies: exact plates from stored fields, ready for features."""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

pytest.importorskip("build123d")

from src.cad.builder import build_part, cad_geometry_key
from src.cad.designs import clearance
from src.cad.errors import SpecError
from src.cad.files import ensure_step
from src.cad.service import edit_part
from src.cad.spec import load_spec, resolve
from src.cad.store import Built, By, PartStore
from src.ui.database import DatabaseManager

pytestmark = pytest.mark.unit

PIXEL = 2.0  # mm: a 20-column design 40 mm long
T = 5.0
# The outline is traced with marching squares, as the STL's is, which cuts each
# convex corner of a pixel region by an eighth of a pixel.
CORNER = 0.125
BLOCK = (200 - 4 * CORNER) * PIXEL**2 * T  # the 20 x 10 block


@pytest.fixture
def db():
    return DatabaseManager(database_url="sqlite:///:memory:")


@pytest.fixture
def store(db):
    return PartStore(db)


def _spec(design_id: str, *features, **design_fields) -> dict:
    return {
        "schema_version": 1,
        "name": "Bracket",
        "parameters": {"length": {"value": 40}, "thickness": {"value": T}},
        "features": [
            {
                "id": "design",
                "type": "design",
                "design": design_id,
                "length": "length",
                "thickness": "thickness",
                **design_fields,
            },
            *features,
        ],
    }


def _block(rows: int = 10, cols: int = 20) -> np.ndarray:
    return np.ones((rows, cols))


def _build(store, field, *features, problem="thermoelastic2d", **design_fields):
    design = store.add_design("chat-1", field, problem)
    return build_part(_spec(design, *features, **design_fields), store)


# --- The plate ---------------------------------------------------------------------------


def test_a_solid_design_is_its_whole_grid_at_the_set_length(store):
    result = _build(store, _block())

    assert result.metrics["volume_mm3"] == pytest.approx(BLOCK, rel=1e-6)
    assert result.metrics["bounds_mm"] == [[-20.0, -10.0, 0.0], [20.0, 10.0, T]]


def test_a_void_in_the_design_is_a_hole_through_the_plate(store):
    field = _block()
    field[3:7, 8:12] = 0

    result = _build(store, field)

    # The void's corners are cut too, from its side: it loses what the plate gains.
    void = (16 - 4 * CORNER) * PIXEL**2 * T
    assert result.metrics["volume_mm3"] == pytest.approx(BLOCK - void, rel=1e-6)


def test_image_row_0_is_at_plus_y(store):
    field = np.zeros((10, 20))
    field[0, :] = 1  # the top row, whole
    field[1, :5] = 1  # and a stub under its left end

    result = _build(store, field)

    assert result.solid.center().Y > 0


def test_its_bounding_box_is_centred_like_any_first_body(store):
    field = np.zeros((10, 20))
    field[2:5, 3:9] = 1  # off-centre in its grid

    result = _build(store, field)

    (x0, y0, _), (x1, y1, _) = result.metrics["bounds_mm"]
    assert (x0 + x1, y0 + y1) == pytest.approx((0, 0), abs=1e-9)
    assert result.metrics["size_mm"] == [6 * PIXEL, 3 * PIXEL, T]


def test_a_half_design_mirrored_spans_the_whole_length(store):
    field = _block(10, 10)
    field[:, 7:] = 0  # void at the far end; the symmetry line is the left edge

    result = _build(store, field, problem="beams2d", mirror=True)

    # 20 columns once mirrored, 2 mm each: the 14 solid ones are in the middle.
    assert result.metrics["size_mm"] == [28.0, 20.0, T]
    assert result.metrics["volume_mm3"] == pytest.approx(
        (140 - 4 * CORNER) * PIXEL**2 * T, rel=1e-6
    )


def test_the_threshold_decides_what_is_solid(store):
    faint = np.full((10, 20), 0.4)

    with pytest.raises(SpecError) as error:
        _build(store, faint)
    solid = _build(store, faint, threshold=0.3)

    assert error.value.as_list() == [
        "features[0] (design 'design').threshold: nothing in the design is solid at 0.5 "
        "(lower the threshold)"
    ]
    # 0.4 inside, void beyond: the edge interpolates to a quarter pixel in.
    assert solid.metrics["size_mm"] == [39.0, 19.0, T]


def test_a_threshold_outside_0_and_1_is_refused(store):
    with pytest.raises(SpecError, match=r"threshold: 1\.2 must be between 0 and 1"):
        _build(store, _block(), threshold=1.2)


def test_the_main_piece_is_kept_and_the_specks_reported(store):
    field = np.zeros((10, 20))
    field[:, :15] = 1
    field[5, 18] = 1  # one pixel, apart from the rest

    result = _build(store, field)

    assert result.metrics["volume_mm3"] == pytest.approx(
        (150 - 4 * CORNER) * PIXEL**2 * T, rel=1e-6
    )
    [warning] = result.warnings
    assert "kept its main piece; 1 smaller one (0.3% of the solid area)" in warning


def test_an_unknown_design_is_refused_with_what_to_do(store):
    with pytest.raises(SpecError) as error:
        build_part(_spec("0123456789abcdef"), store)

    assert error.value.as_list() == [
        "features[0] (design 'design').design: design '0123456789abcdef' is not stored "
        "(import it with import_design first)"
    ]


# --- Features on it ----------------------------------------------------------------------


def test_a_hole_in_material_removes_its_cylinder(store):
    hole = {"id": "bolt", "type": "hole", "on": "design.top", "size": "M3"}

    result = _build(store, _block(), hole)

    assert result.metrics["volume_mm3"] == pytest.approx(
        BLOCK - math.pi * 1.7**2 * T, rel=1e-6
    )


def test_a_hole_over_a_void_of_the_design_is_refused(store):
    field = _block()
    field[3:7, 8:12] = 0  # an 8 mm square void at the centre
    hole = {"id": "bolt", "type": "hole", "on": "design.top", "size": "M3"}

    with pytest.raises(
        SpecError,
        match=re.escape("hole 1 of 1, at (0, 0) on design.top: not fully on the face"),
    ):
        _build(store, field, hole)


def test_a_boss_stands_on_the_design(store):
    boss = {
        "id": "boss",
        "type": "cylinder",
        "on": "design.top",
        "diameter": 8,
        "height": 6,
    }

    result = _build(store, _block(), boss)

    assert result.metrics["volume_mm3"] == pytest.approx(
        BLOCK + math.pi * 16 * 6, rel=1e-6
    )


# --- Room for holes ----------------------------------------------------------------------


def test_room_is_the_distance_to_the_nearest_edge(store):
    design = store.design(store.add_design("chat-1", _block(), "thermoelastic2d"))

    room = clearance(design, length=40, threshold=0.5, mirror=False)

    # Five pixels in from the long edges at most, the last half of one to its wall.
    assert room.room.max() == pytest.approx(4.5 * PIXEL)
    assert room.room[0, 0] == pytest.approx(0.5 * PIXEL)
    # The pixel centres, row 0 at +y, the block centred on the origin.
    assert (room.xs[0], room.ys[0]) == (-19.0, 9.0)
    nearest = room.spots(0.0, 0.0, 4.5 * PIXEL)[0]
    assert np.hypot(*nearest) == pytest.approx(np.hypot(1.0, 1.0))


def test_a_dropped_speck_has_no_room(store):
    field = np.zeros((10, 20))
    field[:, :15] = 1
    field[5, 18] = 1
    design = store.design(store.add_design("chat-1", field, "thermoelastic2d"))

    room = clearance(design, length=40, threshold=0.5, mirror=False)

    assert room.room[5, 18] == 0
    assert room.room[5, 7] > 0


def _missed(store, field, points, size="M3"):
    hole = {
        "id": "bolt",
        "type": "hole",
        "on": "design.top",
        "size": size,
        "positions": {"points": points},
    }
    with pytest.raises(SpecError) as error:
        _build(store, field, hole)
    [message] = error.value.as_list()
    return message, hole


def test_a_hole_that_misses_the_design_is_told_the_nearest_spot_that_fits(store):
    field = _block()
    field[3:7, 8:12] = 0  # an 8 mm square void at the centre

    message, hole = _missed(store, field, [[0, 0]])

    assert "the nearest spot where it fits, with a wall as thick as its radius" in (
        message
    )
    spot = re.search(r'= \["([^"]+)", "([^"]+)"\]', message)
    assert spot is not None
    hole["positions"] = {"points": [list(spot.groups())]}
    built = build_part(
        _spec(store.add_design("chat-1", field, "thermoelastic2d"), hole), store
    )
    assert built.metrics["volume_mm3"] < BLOCK  # the hole went in


def test_where_no_spot_holds_the_hole_it_says_so(store):
    field = np.zeros((10, 20))
    field[4:6, :] = 1  # a 4 mm strip

    message, _ = _missed(store, field, [[0, 6]])

    assert "no spot on the design holds a 3.4 mm hole" in message


# --- Storage -----------------------------------------------------------------------------


def test_the_same_design_stored_twice_is_one_id(store):
    first = store.add_design("chat-1", _block(), "beams2d", source_path="outputs/a.npy")
    again = store.add_design("chat-1", _block(), "beams2d")

    design = store.design(first)
    assert first == again
    assert np.array_equal(design.array, _block())
    assert (design.problem, design.source_path) == ("beams2d", "outputs/a.npy")


@pytest.mark.parametrize(
    ("array", "problem", "message"),
    [
        (np.ones((4, 4, 4)), "beams3d", "beams3d designs cannot be made into parts"),
        (
            np.ones((4, 4, 4)),
            "beams2d",
            "only 2D designs can be made into parts so far",
        ),
        (
            np.ones((8, 8)),
            "photonics2d",
            "photonics2d designs cannot be made into parts",
        ),
    ],
)
def test_only_2d_structural_designs_are_accepted(store, array, problem, message):
    with pytest.raises(ValueError, match=message):
        store.add_design("chat-1", array, problem)


def test_deleting_a_conversation_keeps_another_ones_copy(db, store):
    design = store.add_design("chat-1", _block(), "beams2d")
    store.add_design("chat-2", _block(), "beams2d")

    db.delete_conversation("chat-1")

    assert store.design(design) is not None
    assert build_part(_spec(design), store).metrics["volume_mm3"] > 0
    db.delete_conversation("chat-2")
    assert store.design(design) is None


def test_the_geometry_follows_the_threshold(store):
    design = store.add_design(
        "chat-1", np.linspace(0, 1, 200).reshape(10, 20), "beams2d"
    )

    def key(threshold):
        return cad_geometry_key(resolve(load_spec(_spec(design, threshold=threshold))))

    assert key(0.5) != key(0.6)


def test_an_edit_rebuilds_from_the_stored_design(store, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    design = store.add_design("chat-1", _block(), "thermoelastic2d")
    part, _ = store.create(
        "chat-1", Built.of(build_part(_spec(design), store)), By("agent")
    )

    outcome = edit_part(
        store,
        part.id,
        1,
        [{"op": "set", "parameter": "thickness", "value": 8}],
        By("user"),
    )

    assert outcome.version is not None
    assert outcome.metrics["volume_mm3"] == pytest.approx(BLOCK / T * 8, rel=1e-6)
    step = ensure_step(part.id, outcome.version.spec, tmp_path, designs=store)
    assert step.read_text(errors="replace").startswith("ISO-10303-21")
