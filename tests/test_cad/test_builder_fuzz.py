"""Random specs either build one valid solid or are refused with a SpecError.

Anything else (a KeyError in the builder, an OpenCascade exception that slipped
through) would reach the agent as a crash instead of a reason it can act on.
The specs are seeded, so a failure here reproduces with the seed it prints.
"""

from __future__ import annotations

import random
from collections import Counter

import pytest

pytest.importorskip("build123d")

from OCP.BRepCheck import BRepCheck_Analyzer

from src.cad import builder
from src.cad.builder import build_part
from src.cad.errors import SpecError

pytestmark = pytest.mark.unit

CASES = 100  # ~4 s; the spike ran 300 more, each in its own process, with no crash
FACES = ("top", "bottom", "+x", "-x", "+y", "-y")
ALIGN = ("center", "min", "max")


def _profile(rng: random.Random) -> dict:
    shape = rng.choice(["rect", "circle", "slot", "polygon", "regular_polygon"])
    if shape == "rect":
        length, width = rng.uniform(1, 60), rng.uniform(1, 60)
        return {
            "shape": "rect",
            "length": length,
            "width": width,
            "corner_radius": rng.choice([0, min(length, width) * rng.uniform(0, 0.45)]),
            "rotation": rng.uniform(-90, 90),
        }
    if shape == "circle":
        return {"shape": "circle", "diameter": rng.uniform(0.5, 60)}
    if shape == "slot":
        width = rng.uniform(1, 20)
        return {"shape": "slot", "length": width + rng.uniform(0.5, 40), "width": width}
    if shape == "polygon":
        return {
            "shape": "polygon",
            "points": [
                [rng.uniform(-30, 30), rng.uniform(-30, 30)]
                for _ in range(rng.randint(3, 6))
            ],
        }
    return {
        "shape": "regular_polygon",
        "sides": rng.randint(3, 12),
        "across_flats": rng.uniform(1, 40),
    }


def _positions(rng: random.Random) -> dict:
    kind = rng.choice(["points", "grid", "circle"])
    if kind == "points":
        return {
            "points": [
                [rng.uniform(-20, 20), rng.uniform(-20, 20)]
                for _ in range(rng.randint(1, 4))
            ]
        }
    if kind == "grid":
        return {
            "grid": {
                "count_u": rng.randint(1, 4),
                "count_v": rng.randint(1, 3),
                "pitch_u": rng.uniform(2, 15),
                "pitch_v": rng.uniform(2, 15),
            }
        }
    return {"circle": {"count": rng.randint(2, 8), "diameter": rng.uniform(5, 40)}}


def _selector(rng: random.Random, bodies: list[str], features: list[str]) -> dict:
    kind = rng.choice(
        ["parallel", "loop", "feature", "between"][: 3 + (len(bodies) > 1)]
    )
    if kind == "parallel":
        # Sometimes a cut or a hole, which the spec must refuse rather than crash on.
        of = (
            rng.choice([*bodies, "part"])
            if rng.random() < 0.8
            else rng.choice(features)
        )
        return {"kind": "parallel", "axis": rng.choice("xyz"), "of": of}
    if kind == "loop":
        return {
            "kind": "loop",
            "face": f"{rng.choice([*bodies, 'part'])}.{rng.choice(FACES)}",
            "loop": rng.choice(["outer", "inner", "all"]),
        }
    if kind == "feature":
        return {
            "kind": "feature",
            "feature": rng.choice(features),
            **({"face": rng.choice(FACES)} if rng.random() < 0.5 else {}),
        }
    first, second = rng.sample(bodies, 2)
    return {"kind": "between", "features": [first, second]}


def _random_spec(rng: random.Random) -> dict:
    features: list[dict] = [
        {
            "id": "base",
            "type": "box",
            "length": rng.uniform(5, 150),
            "width": rng.uniform(5, 150),
            "height": rng.uniform(0.5, 40),
        }
    ]
    if rng.random() < 0.2:
        features[0] = {
            "id": "base",
            "type": "cylinder",
            "diameter": rng.uniform(5, 120),
            "height": rng.uniform(1, 40),
        }
    elif rng.random() < 0.1:
        features[0] = {
            "id": "base",
            "type": "extrude",
            "plane": rng.choice(["XY", "XZ", "YZ"]),
            "profile": _profile(rng),
            "distance": rng.uniform(1, 30),
            "symmetric": rng.random() < 0.5,
        }
    bodies, ids = ["base"], ["base"]
    for index in range(rng.randint(1, 6)):
        fid = f"f{index}"
        # Mostly tops, where most features go; any face some of the time.
        face = "top" if rng.random() < 0.5 else rng.choice(FACES)
        on = f"{rng.choice([*bodies, 'part'])}.{face}"
        kind = rng.choice(
            ["box", "cylinder", "extrude", "cut", "hole", "hole", "fillet", "chamfer"]
        )
        if kind == "box":
            feature = {
                "type": "box",
                "on": on,
                "at": [rng.uniform(-15, 15), rng.uniform(-15, 15)],
                "align": {"u": rng.choice(ALIGN), "v": rng.choice(ALIGN)},
                "length": rng.uniform(1, 80),
                "width": rng.uniform(1, 80),
                "height": rng.uniform(1, 40),
            }
        elif kind == "cylinder":
            feature = {
                "type": "cylinder",
                "on": on,
                "at": [rng.uniform(-15, 15), rng.uniform(-15, 15)],
                "diameter": rng.uniform(1, 60),
                "height": rng.uniform(1, 40),
            }
        elif kind == "extrude":
            feature = {
                "type": "extrude",
                "on": on,
                "profile": _profile(rng),
                "distance": rng.uniform(0.5, 30),
            }
        elif kind == "cut":
            feature = {
                "type": "cut",
                "on": on,
                "profile": _profile(rng),
                "positions": _positions(rng),
                "depth": rng.choice(["through", rng.uniform(0.2, 20)]),
            }
        elif kind == "hole":
            style = rng.choice(["simple", "simple", "counterbore", "countersink"])
            feature = {
                "type": "hole",
                "on": on,
                "positions": _positions(rng),
                "size": rng.choice(["M2", "M3", "M4", "M5", "M6", "M8"]),
                "style": style,
                "depth": rng.choice(["through", rng.uniform(1, 20)]),
            }
        else:
            feature = {
                "type": kind,
                "edges": _selector(rng, bodies, ids),
                ("radius" if kind == "fillet" else "distance"): rng.uniform(0.1, 6),
            }
        features.append({"id": fid, **feature})
        ids.append(fid)
        if kind in ("box", "cylinder", "extrude"):
            bodies.append(fid)
    return {"schema_version": 1, "name": "fuzz", "features": features}


def test_random_specs_build_or_are_refused_with_a_reason(monkeypatch):
    # Bisecting an oversized fillet is half the run otherwise, and is tested on its own.
    monkeypatch.setattr(builder, "MAX_BISECTIONS", 2)
    outcomes: Counter[str] = Counter()
    for seed in range(CASES):
        spec = _random_spec(random.Random(seed))
        try:
            result = build_part(spec)
        except SpecError as e:
            outcomes["refused"] += 1
            outcomes["kernel"] += any("could not be built" in m for m in e.as_list())
            continue
        except Exception as e:  # the property under test
            pytest.fail(f"seed {seed}: {type(e).__name__}: {e}\n{spec}")
        solids = result.solid.solids()
        assert len(solids) == 1, f"seed {seed}"
        assert BRepCheck_Analyzer(result.solid.wrapped).IsValid(), f"seed {seed}"
        assert result.metrics["volume_mm3"] > 0, f"seed {seed}"
        outcomes["built"] += 1

    # The generator must reach the builder, not stop at the spec's checks, and
    # the kernel must rarely be the one to say no.
    assert outcomes["built"] >= CASES // 5, outcomes
    assert outcomes["kernel"] <= CASES // 20, outcomes
