"""Where an optimized design is held and loaded, in the pixels of the field it is built from."""

from __future__ import annotations

import numpy as np
import pytest

from src.cad.anchors import Anchor, design_anchors
from src.cad.designs import Design

pytestmark = pytest.mark.unit


def _beam(forcedist: float | None = 0.0) -> Design:
    conditions = None if forcedist is None else {"forcedist": forcedist}
    return Design("0" * 16, "beams2d", np.ones((50, 100)), conditions=conditions)


def test_the_whole_beam_rests_on_its_bottom_corners_and_is_loaded_mid_span():
    anchors, notes = design_anchors(_beam(), mirror=True)

    assert anchors == [
        Anchor("left support", "support", 0.0, 0.0),
        Anchor("right support", "support", 200.0, 0.0),
        Anchor("load", "load", 100.0, 50.0),
    ]
    assert notes == []


def test_a_load_off_the_symmetry_line_is_mirrored_too():
    anchors, _ = design_anchors(_beam(forcedist=0.5), mirror=True)

    # forcedist is a fraction of the half beam, from its symmetry edge.
    loads = [(a.name, a.x, a.y) for a in anchors if a.kind == "load"]
    assert loads == [("load", 150.0, 50.0), ("mirrored load", 50.0, 50.0)]


def test_the_half_beam_rests_on_its_roller_and_says_what_it_is():
    anchors, notes = design_anchors(_beam(forcedist=0.5), mirror=False)

    assert anchors == [
        Anchor("support", "support", 100.0, 0.0),
        Anchor("load", "load", 50.0, 50.0),
    ]
    assert notes == [
        "this is half of a symmetric beam: its left edge is the symmetry line, "
        "where the mirrored half would join; mirror it for the whole beam"
    ]


def test_without_saved_conditions_the_load_is_unknown_not_assumed():
    anchors, notes = design_anchors(_beam(forcedist=None), mirror=True)

    assert [a.kind for a in anchors] == ["support", "support"]
    assert notes == [
        "the load position is unknown: no conditions were saved with this design"
    ]


def _masks(**nodes):
    """Saved masks, as optimize_design records them: the [x, y-from-top] nodes set."""
    keys = (
        "fixed_elements",
        "force_elements_x",
        "force_elements_y",
        "heatsink_elements",
    )
    return {key: {"shape": [65, 65], "nodes": nodes.get(key, [])} for key in keys}


def _plate(**nodes):
    return Design(
        "0" * 16, "thermoelastic2d", np.ones((64, 64)), conditions=_masks(**nodes)
    )


def test_a_thermoelastic_design_is_held_where_its_masks_say():
    # EngiBench's default layout: three point supports up the left edge, a
    # heat sink between them, and a load at the bottom.
    design = _plate(
        fixed_elements=[[0, 21], [0, 32], [0, 43]],
        force_elements_y=[[31, 64]],
        heatsink_elements=[[0, 31], [0, 32], [0, 33]],
    )

    anchors, notes = design_anchors(design, mirror=False)

    # Pixels up from the bottom: a node 21 down from the top of 64 is 43 up.
    assert anchors == [
        Anchor("support 1", "support", 0.0, 43.0),
        Anchor("support 2", "support", 0.0, 32.0),
        Anchor("support 3", "support", 0.0, 21.0),
        Anchor("load", "load", 31.0, 0.0),
        Anchor("heat sink", "heat sink", 0.0, 32.0),
    ]
    assert notes == []


def test_a_load_in_x_and_in_y_on_touching_nodes_is_one_load():
    design = _plate(
        fixed_elements=[[0, 0]],
        force_elements_x=[[64, 10]],
        force_elements_y=[[64, 11]],
    )

    anchors, _ = design_anchors(design, mirror=False)

    assert [(a.name, a.x, a.y) for a in anchors if a.kind == "load"] == [
        ("load", 64.0, 53.5)
    ]


def test_a_mirrored_thermoelastic_design_has_its_anchors_mirrored_too():
    design = _plate(fixed_elements=[[0, 32]], force_elements_y=[[10, 64]])

    anchors, _ = design_anchors(design, mirror=True)

    assert [(a.name, a.x) for a in anchors] == [
        ("support", 0.0),
        ("load", 10.0),
        ("mirrored support", 128.0),
        ("mirrored load", 118.0),
    ]


def test_a_thermoelastic_design_without_saved_conditions_has_no_anchors():
    design = Design("0" * 16, "thermoelastic2d", np.ones((64, 64)))

    anchors, notes = design_anchors(design, mirror=False)

    assert anchors == []
    assert notes == [
        "where this thermoelastic2d design is held and loaded is not known: no "
        "conditions were saved with it"
    ]
