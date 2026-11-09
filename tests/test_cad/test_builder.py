"""The builder: exact geometry, the edges selectors pick, and refusals that say why.

Volumes are compared with closed forms to a relative 1e-6. OpenCascade's
B-rep is exact for planes, cylinders and cones, so a looser match would hide a
tool placed a little off, or a fillet on one edge too many.
"""

from __future__ import annotations

import math
import threading

import pytest

pytest.importorskip("build123d")

from src.cad import selectors
from src.cad.builder import (
    _Builder,
    _self_test,
    build_part,
    cad_geometry_key,
    write_step,
    write_stl,
)
from src.cad.errors import SpecError
from src.cad.fasteners import (
    counterbore,
    countersink_diameter,
    hole_diameter,
)
from src.cad.materials import MATERIALS
from src.cad.templates import TEMPLATES, template_spec

pytestmark = pytest.mark.unit

L, W, T = 100.0, 60.0, 5.0


def _spec(*features, parameters=None, material="PLA"):
    return {
        "schema_version": 1,
        "name": "test part",
        "material": material,
        "parameters": parameters or {},
        "features": list(features),
    }


def _plate(length=L, width=W, height=T, **extra):
    return {
        "id": "plate",
        "type": "box",
        "length": length,
        "width": width,
        "height": height,
        **extra,
    }


def _hole(positions, **extra):
    return {
        "id": "holes",
        "type": "hole",
        "on": "plate.top",
        "positions": {"points": positions},
        **extra,
    }


def _volume(*features, **kwargs):
    return build_part(_spec(*features, **kwargs)).metrics["volume_mm3"]


def _refusal(*features, **kwargs):
    with pytest.raises(SpecError) as error:
        build_part(_spec(*features, **kwargs))
    return error.value.as_list()


def _circle(r):
    return math.pi * r * r


# --- Golden volumes -------------------------------------------------------------------------


def test_a_plate_is_its_box():
    result = build_part(_spec(_plate()))

    assert result.metrics["volume_mm3"] == pytest.approx(L * W * T, rel=1e-6)
    assert result.metrics["size_mm"] == [L, W, T]
    assert result.metrics["bounds_mm"] == [[-L / 2, -W / 2, 0.0], [L / 2, W / 2, T]]


def test_through_holes_remove_their_cylinders():
    points = [[-30, -15], [-30, 15], [30, -15], [30, 15]]

    volume = _volume(_plate(), _hole(points, size="M5"))

    r = hole_diameter("M5", "normal") / 2
    assert volume == pytest.approx(L * W * T - 4 * _circle(r) * T, rel=1e-6)


def test_a_blind_hole_stops_at_its_depth():
    volume = _volume(_plate(), _hole([[0, 0]], diameter=8, depth=3))

    assert volume == pytest.approx(L * W * T - _circle(4) * 3, rel=1e-6)


def test_a_counterbore_removes_its_seat_too():
    plate = _plate(height=10)

    volume = _volume(plate, _hole([[0, 0]], size="M6", style="counterbore"))

    r = hole_diameter("M6", "normal") / 2
    seat_diameter, seat_depth = counterbore("M6")
    seat = (_circle(seat_diameter / 2) - _circle(r)) * seat_depth
    assert volume == pytest.approx(L * W * 10 - _circle(r) * 10 - seat, rel=1e-6)


def test_a_countersink_removes_a_frustum():
    plate = _plate(height=10)

    volume = _volume(plate, _hole([[0, 0]], size="M6", style="countersink"))

    r, big = hole_diameter("M6", "normal") / 2, countersink_diameter("M6") / 2
    h = big - r  # 90 degrees: the cone narrows by its depth
    frustum = math.pi * h * (big * big + big * r + r * r) / 3
    expected = L * W * 10 - _circle(r) * 10 - (frustum - _circle(r) * h)
    assert volume == pytest.approx(expected, rel=1e-6)


def test_four_vertical_fillets_round_the_corners():
    r = 6.0
    fillet = {
        "id": "corners",
        "type": "fillet",
        "edges": {"kind": "parallel", "axis": "z", "of": "plate"},
        "radius": r,
    }

    assert _volume(_plate(), fillet) == pytest.approx(
        L * W * T - (4 - math.pi) * r * r * T, rel=1e-6
    )


def test_four_vertical_chamfers_cut_the_corners():
    c = 4.0
    chamfer = {
        "id": "corners",
        "type": "chamfer",
        "edges": {"kind": "parallel", "axis": "z"},
        "distance": c,
    }

    assert _volume(_plate(), chamfer) == pytest.approx(
        L * W * T - 2 * c * c * T, rel=1e-6
    )


def test_the_flange_template_is_a_disc_less_its_bore_and_bolts():
    result = build_part(template_spec("flange"))

    r = hole_diameter("M6", "normal") / 2
    expected = (_circle(40) - _circle(15) - 6 * _circle(r)) * 10
    assert result.metrics["volume_mm3"] == pytest.approx(expected, rel=1e-6)


def test_the_l_bracket_is_its_two_legs_and_a_rounded_inside_corner():
    r = 3.0
    result = build_part(template_spec("l_bracket", {"fillet": r}))

    hole_r = hole_diameter("M6", "normal") / 2
    legs = 80 * 50 * 3 + 80 * 3 * 40
    holes = 4 * _circle(hole_r) * 3
    corner = (1 - math.pi / 4) * r * r * 80  # a concave fillet adds material
    assert result.metrics["volume_mm3"] == pytest.approx(
        legs - holes + corner, rel=1e-6
    )
    assert result.metrics["size_mm"] == [80.0, 50.0, 43.0]


def test_mass_follows_the_material():
    result = build_part(_spec(_plate(), material="Al6061"))

    assert result.metrics["mass_g"] == pytest.approx(
        L * W * T / 1000 * MATERIALS["Al6061"].density_g_cm3, rel=1e-6
    )


@pytest.mark.parametrize(
    ("profile", "area"),
    [
        ({"shape": "circle", "diameter": 10}, _circle(5)),
        (
            {"shape": "rect", "length": 30, "width": 10, "corner_radius": 2},
            300 - (4 - math.pi) * 4,
        ),
        ({"shape": "slot", "length": 30, "width": 10}, 20 * 10 + _circle(5)),
        (
            {"shape": "regular_polygon", "sides": 6, "across_flats": 10},
            2 * math.sqrt(3) * 25,
        ),
        ({"shape": "polygon", "points": [[0, 0], [20, 0], [0, 20]]}, 200.0),
    ],
)
def test_each_profile_extrudes_to_its_area(profile, area):
    body = {
        "id": "b",
        "type": "extrude",
        "plane": "XY",
        "distance": 4,
        "profile": profile,
    }

    assert _volume(body) == pytest.approx(area * 4, rel=1e-6)


def test_a_pocket_cut_removes_its_profile_to_its_depth():
    pocket = {
        "id": "pocket",
        "type": "cut",
        "on": "plate.top",
        "profile": {"shape": "slot", "length": 30, "width": 10, "rotation": 90},
        "depth": 2,
    }

    assert _volume(_plate(), pocket) == pytest.approx(
        L * W * T - (200 + _circle(5)) * 2, rel=1e-6
    )


# --- Placement ------------------------------------------------------------------------------


def test_a_body_aligned_max_sits_flush_with_the_far_edge():
    upright = {
        "id": "upright",
        "type": "box",
        "on": "plate.top",
        "align": {"v": "max"},
        "length": L,
        "width": 4,
        "height": 20,
    }

    result = build_part(_spec(_plate(), upright))

    assert result.metrics["bounds_mm"] == [
        [-L / 2, -W / 2, 0.0],
        [L / 2, W / 2, T + 20],
    ]
    assert result.metrics["volume_mm3"] == pytest.approx(
        L * W * T + L * 4 * 20, rel=1e-6
    )


def test_a_boss_stands_on_its_face_at_its_offset():
    boss = {
        "id": "boss",
        "type": "cylinder",
        "on": "plate.top",
        "at": [20, -10],
        "diameter": 12,
        "height": 8,
    }

    result = build_part(_spec(_plate(), boss))

    assert result.metrics["volume_mm3"] == pytest.approx(
        L * W * T + _circle(6) * 8, rel=1e-6
    )
    assert result.metrics["bounds_mm"][1][2] == pytest.approx(T + 8)


def test_a_hole_on_a_side_face_runs_along_its_normal():
    side = _hole([[0, 0]], diameter=2, depth=10, on="plate.+x")

    assert _volume(_plate(), side) == pytest.approx(
        L * W * T - _circle(1) * 10, rel=1e-6
    )


def test_xz_extrudes_toward_minus_y_and_symmetric_centres_on_the_plane():
    profile = {"shape": "rect", "length": 10, "width": 10}
    one_way = {
        "id": "a",
        "type": "extrude",
        "plane": "XZ",
        "distance": 4,
        "profile": profile,
    }
    both_ways = {**one_way, "symmetric": True}

    assert build_part(_spec(one_way)).metrics["bounds_mm"][0][1] == -4.0
    assert build_part(_spec(both_ways)).metrics["bounds_mm"][0][1] == -2.0


def test_frames_come_from_the_feature_not_the_part_so_later_bodies_do_not_move_them():
    """A hole on plate.top stays put when a taller body is added beside it first."""
    tower = {
        "id": "tower",
        "type": "box",
        "on": "plate.top",
        "at": [40, 0],
        "length": 10,
        "width": 10,
        "height": 30,
    }
    hole = _hole([[0, 0]], diameter=4)

    volume = _volume(_plate(), tower, hole)

    assert volume == pytest.approx(L * W * T + 10 * 10 * 30 - _circle(2) * T, rel=1e-6)


# --- Edge selection -------------------------------------------------------------------------


def test_seam_edges_are_never_selected():
    disc = build_part(
        _spec({"id": "disc", "type": "cylinder", "diameter": 20, "height": 5})
    )

    edges = selectors.part_edges(disc.solid)

    assert len(disc.solid.edges()) == 3  # two circles and the seam
    assert len(edges) == 2
    assert all(e.direction is None for e in edges)


def test_parallel_of_a_feature_skips_the_edges_of_a_cut_out():
    """Only the plate's own corners: rounding the cut-out too would add material."""
    window = {
        "id": "window",
        "type": "cut",
        "on": "plate.top",
        "profile": {"shape": "rect", "length": 20, "width": 10},
    }
    r = 5.0
    corners = {
        "id": "corners",
        "type": "fillet",
        "edges": {"kind": "parallel", "axis": "z", "of": "plate"},
        "radius": r,
    }

    volume = _volume(_plate(), window, corners)

    assert volume == pytest.approx(
        L * W * T - 20 * 10 * T - (4 - math.pi) * r * r * T, rel=1e-6
    )


def test_between_picks_only_the_inside_corner():
    legs = build_part(
        _spec(
            {"id": "base", "type": "box", "length": 80, "width": 50, "height": 3},
            {
                "id": "upright",
                "type": "box",
                "on": "base.top",
                "align": {"v": "max"},
                "length": 80,
                "width": 3,
                "height": 40,
            },
        )
    )
    builder = _Builder(legs.resolved)
    builder.run()

    chosen = selectors.select_edges(
        {"kind": "between", "features": ["base", "upright"]},
        builder.solid,
        builder.shapes,
        builder.frame,
        "test",
    )

    assert len(chosen) == 1
    assert pytest.approx(22.0) == chosen[0].center().Y
    assert pytest.approx(3.0) == chosen[0].center().Z


def test_loop_inner_rounds_only_the_rims_of_the_holes():
    r = 0.5
    rims = {
        "id": "rims",
        "type": "chamfer",
        "edges": {"kind": "loop", "face": "plate.top", "loop": "inner"},
        "distance": r,
    }
    hole_r = 3.0

    volume = _volume(_plate(), _hole([[-20, 0], [20, 0]], diameter=6), rims)

    # A 45-degree chamfer of a hole's rim removes a ring of triangular section.
    ring = math.pi * (r * r * hole_r + r**3 / 3) * 2
    assert volume == pytest.approx(L * W * T - 2 * _circle(hole_r) * T - ring, rel=1e-6)


def test_feature_with_a_face_takes_only_that_side():
    tops = {
        "id": "tops",
        "type": "chamfer",
        "edges": {"kind": "feature", "feature": "holes", "face": "top"},
        "distance": 0.5,
    }
    bottoms = {**tops, "edges": {"kind": "feature", "feature": "holes"}}
    holes = _hole([[-20, 0], [20, 0]], diameter=6)

    drilled = L * W * T - 2 * _circle(3) * T
    ring = math.pi * (0.5**2 * 3 + 0.5**3 / 3)  # one chamfered rim, by Pappus

    assert _volume(_plate(), holes, tops) == pytest.approx(drilled - 2 * ring, rel=1e-6)
    assert _volume(_plate(), holes, bottoms) == pytest.approx(
        drilled - 4 * ring, rel=1e-6
    )


_BOSS = {
    "id": "boss",
    "type": "cylinder",
    "on": "plate.top",
    "diameter": 10,
    "height": 5,
}


@pytest.mark.parametrize(
    ("bodies", "edges", "expected"),
    [
        (
            [],
            {"kind": "loop", "face": "plate.top", "loop": "inner"},
            "selects no edges: there are no inner edges around plate.top (it has no holes)",
        ),
        (
            [_BOSS],
            {"kind": "parallel", "axis": "z", "of": "boss"},
            "selects no edges: there are no straight edges along z on 'boss'",
        ),
        (
            [_BOSS],
            {"kind": "between", "features": ["plate", "boss"]},
            None,  # the boss's foot is an inside corner, so this one finds it
        ),
    ],
)
def test_a_selector_that_finds_nothing_says_what_it_looked_for(bodies, edges, expected):
    fillet = {"id": "rounding", "type": "fillet", "edges": edges, "radius": 1}

    if expected is None:
        build_part(_spec(_plate(), *bodies, fillet))
        return
    issues = _refusal(_plate(), *bodies, fillet)

    assert any(expected in issue for issue in issues), issues


def test_a_selector_over_its_edge_limit_is_refused(monkeypatch):
    monkeypatch.setattr(selectors, "MAX_SELECTED_EDGES", 3)
    rims = {
        "id": "rims",
        "type": "chamfer",
        "edges": {"kind": "loop", "face": "plate.top", "loop": "inner"},
        "distance": 0.3,
    }

    issues = _refusal(
        _plate(), _hole([[-30, 0], [-10, 0], [10, 0], [30, 0]], diameter=4), rims
    )

    assert any("selects 4 edges; the limit is 3" in issue for issue in issues), issues


# --- Refusals -------------------------------------------------------------------------------


def test_an_oversized_fillet_reports_the_largest_that_fits():
    corners = {
        "id": "corners",
        "type": "fillet",
        "edges": {"kind": "parallel", "axis": "z"},
        "radius": 45,
    }

    [issue] = _refusal(_plate(), corners)

    assert issue.startswith(
        "features[1] (fillet 'corners').radius: 45 mm does not fit these 4 edges; "
        "the largest radius that does is about "
    )
    largest = float(issue.rsplit("about ", 1)[1].removesuffix(" mm"))
    assert 29.5 < largest < 30.0  # half the 60 mm side


def test_a_body_off_the_part_is_refused():
    floating = {
        "id": "floating",
        "type": "box",
        "at": [500, 0],
        "length": 10,
        "width": 10,
        "height": 10,
    }

    [issue] = _refusal(_plate(), floating)

    assert issue == (
        "features[1] (box 'floating'): does not touch the part, so it would be a "
        "separate piece (check its 'on', 'at' and 'align')"
    )


def test_a_body_inside_the_part_adds_nothing_and_says_so():
    inside = {"id": "inside", "type": "box", "length": 10, "width": 10, "height": 2}

    result = build_part(_spec(_plate(), inside))

    # A warning, not a refusal: a pad a short part needs lies inside a long one.
    assert result.metrics["volume_mm3"] == pytest.approx(L * W * T, rel=1e-6)
    assert result.warnings == [
        "features[1] (box 'inside'): adds nothing at these dimensions, as it lies "
        "inside the part"
    ]


def test_a_cut_across_the_whole_part_splits_it():
    saw = {
        "id": "saw",
        "type": "cut",
        "on": "plate.top",
        "profile": {"shape": "rect", "length": 2, "width": W + 10},
    }

    [issue] = _refusal(_plate(), saw)

    assert issue.startswith("features[1] (cut 'saw'): splits the part into 2 pieces")


def test_a_hole_over_the_edge_names_it_and_the_face():
    [issue] = _refusal(_plate(), _hole([[0, 0], [48, 0]], size="M6"))

    assert issue == (
        "features[1] (hole 'holes').positions: hole 2 of 2, at (48, 0) on plate.top: "
        "not fully on the face, 6.6 mm wide: off an edge or into another opening "
        "(the face spans u -50 to 50, v -30 to 30)"
    )


def test_several_misplaced_holes_are_one_issue():
    far = [[100, 0], [200, 0], [300, 0], [400, 0], [0, 0]]

    [issue] = _refusal(_plate(), _hole(far, diameter=3))

    assert (
        "holes 1, 2, 3 and 1 more of 5, at (100, 0), (200, 0), (300, 0), ..." in issue
    )


def test_a_cut_off_the_face_is_refused():
    away = {
        "id": "away",
        "type": "cut",
        "on": "plate.top",
        "profile": {"shape": "circle", "diameter": 5},
        "positions": {"points": [[0, 0], [90, 0]]},
    }

    [issue] = _refusal(_plate(), away)

    assert "cut 2 of 2, at (90, 0) on plate.top: off the face entirely" in issue


def test_a_hole_where_another_body_covers_the_face_is_refused():
    lid = {
        "id": "lid",
        "type": "box",
        "on": "plate.top",
        "length": L,
        "width": W,
        "height": 2,
    }

    [issue] = _refusal(_plate(), lid, _hole([[0, 0]], diameter=3))

    assert issue == (
        "features[2] (hole 'holes').on: plate.top is not a flat face of the part: "
        "that side is curved, or something covers or cut it away"
    )


def test_a_counterbore_through_a_thin_plate_is_refused():
    [issue] = _refusal(_plate(), _hole([[0, 0]], size="M6", style="counterbore"))

    assert issue == (
        "features[1] (hole 'holes').positions: hole 1 of 1, at (0, 0) on plate.top: "
        "the counterbore (6.4 mm deep) goes through the part, leaving the screw head "
        "nothing to sit on (use a thicker part, a smaller size, or a plain hole)"
    )


def test_a_blind_hole_must_be_deeper_than_its_seat():
    shallow = _hole([[0, 0]], size="M3", style="counterbore", depth=2)

    assert _refusal(_plate(), shallow) == [
        "features[1] (hole 'holes').depth: 2 mm is no deeper than its counterbore (3.4 mm)"
    ]


def test_an_origin_on_a_face_is_refused():
    boss = {
        "id": "boss",
        "type": "extrude",
        "on": "plate.top",
        "origin": [1, 0, 0],
        "distance": 3,
        "profile": {"shape": "circle", "diameter": 4},
    }

    assert _refusal(_plate(), boss) == [
        "features[1] (extrude 'boss').origin: applies only with 'plane'; on a face, "
        "place the profile with 'positions'"
    ]


def test_overlapping_holes_build_but_warn():
    result = build_part(_spec(_plate(), _hole([[0, 0], [3, 0]], diameter=6)))

    assert result.warnings == [
        "hole 'holes': numbers 1 and 2 overlap (3 mm apart, 6 mm wide)"
    ]


# --- Output ---------------------------------------------------------------------------------


def test_the_stl_is_closed_and_close_to_the_exact_volume(tmp_path):
    import trimesh

    result = build_part(template_spec("flange"))

    mesh = trimesh.load(write_stl(result.solid, tmp_path / "flange.stl"))

    assert mesh.is_watertight
    assert mesh.volume == pytest.approx(result.metrics["volume_mm3"], rel=0.01)


def test_the_step_reads_back_as_the_same_solid(tmp_path):
    from src.tools.step_export import _read_step

    result = build_part(template_spec("l_bracket"))

    back = _read_step(write_step(result.solid, tmp_path / "bracket.step", "L-bracket"))

    assert back["solids"] == 1
    assert back["valid"]
    assert back["volume"] == pytest.approx(result.metrics["volume_mm3"], rel=1e-6)


def test_the_geometry_key_follows_the_numbers_not_how_they_are_written():
    plain = _spec(_plate(length=80))
    derived = _spec(_plate(length="2*half"), parameters={"half": {"value": 40}})
    wider = _spec(_plate(length=81))

    from src.cad.spec import load_spec, resolve

    def key(spec):
        return cad_geometry_key(resolve(load_spec(spec)))

    assert key(plain) == key(derived)
    assert key(plain) != key(wider)


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_every_template_builds_one_valid_solid(name):
    from OCP.BRepCheck import BRepCheck_Analyzer

    result = build_part(template_spec(name))

    assert len(result.solid.solids()) == 1
    assert BRepCheck_Analyzer(result.solid.wrapped).IsValid()
    assert result.warnings == []


def test_concurrent_builds_agree():
    volumes: list[float] = []
    errors: list[BaseException] = []

    def work():
        try:
            volumes.extend(
                build_part(template_spec("t_bracket")).metrics["volume_mm3"]
                for _ in range(5)
            )
        except BaseException as e:  # surfaced by the assertion below
            errors.append(e)

    threads = [threading.Thread(target=work) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors
    assert len(volumes) == 20
    assert len(set(volumes)) == 1


def test_the_self_test_builds_and_exports_every_template():
    report = _self_test()

    assert report["ok"], report
    assert set(report["parts"]) == set(TEMPLATES)
