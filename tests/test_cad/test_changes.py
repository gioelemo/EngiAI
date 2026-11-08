"""Edits as operations: applied all or nothing, refused with a reason, described plainly."""

from __future__ import annotations

import pytest

from src.cad.changes import apply_changes, diff_specs
from src.cad.errors import SpecError
from src.cad.spec import load_spec
from src.cad.templates import template_spec

pytestmark = pytest.mark.unit


@pytest.fixture
def bracket():
    return load_spec(template_spec("l_bracket"))


def _refusal(spec, changes):
    with pytest.raises(SpecError) as error:
        apply_changes(spec, changes)
    return error.value.as_list()


def test_several_edits_apply_together_and_read_as_a_diff(bracket):
    edited = apply_changes(
        bracket,
        [
            {"op": "set", "parameter": "width", "value": 90},
            {"op": "update_feature", "id": "base_holes", "fields": {"size": "M8"}},
            {"op": "add_parameter", "name": "leg", "parameter": {"expr": "width/2"}},
            {"op": "remove_feature", "id": "inside_corner"},
            {"op": "rename", "name": "Wide L"},
            {"op": "set_material", "material": "Al6061"},
        ],
    )

    assert diff_specs(bracket, edited) == [
        "name: 'L-bracket' → 'Wide L'",
        "material: PLA → Al6061",
        "width: 80 → 90",
        "+ parameter 'leg': = width/2",
        "- fillet 'inside_corner'",
        "base_holes.size: M6 → M8",
    ]


def test_the_original_spec_is_never_modified(bracket):
    apply_changes(bracket, [{"op": "set", "parameter": "width", "value": 90}])

    assert bracket.parameters["width"].value == 80


def test_a_failing_edit_applies_none_of_the_list(bracket):
    """All or nothing: the valid first edit must not survive the invalid second one."""
    with pytest.raises(SpecError):
        apply_changes(
            bracket,
            [
                {"op": "set", "parameter": "width", "value": 90},
                {"op": "set", "parameter": "thickness", "value": 500},
            ],
        )

    assert bracket.parameters["width"].value == 80


def test_a_parameter_can_become_derived(bracket):
    edited = apply_changes(
        bracket, [{"op": "set", "parameter": "depth", "expr": "width * 0.5"}]
    )

    assert edited.parameters["depth"].expr == "width * 0.5"
    assert diff_specs(bracket, edited) == ["depth: 50 → = width * 0.5"]


def test_a_feature_is_added_where_asked(bracket):
    edited = apply_changes(
        bracket,
        [
            {
                "op": "add_feature",
                "after": "upright",
                "feature": {
                    "id": "slot",
                    "type": "cut",
                    "on": "base.top",
                    "profile": {"shape": "slot", "length": 20, "width": 6},
                },
            }
        ],
    )

    assert [f.id for f in edited.features][:3] == ["base", "upright", "slot"]


def test_updating_a_field_to_null_removes_it(bracket):
    edited = apply_changes(
        bracket,
        [
            {
                "op": "update_feature",
                "id": "base_holes",
                "fields": {"style": "counterbore", "cbore_depth": 4},
            },
        ],
    )
    restored = apply_changes(
        edited,
        [
            {
                "op": "update_feature",
                "id": "base_holes",
                "fields": {"style": "simple", "cbore_depth": None},
            },
        ],
    )

    assert restored == bracket


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        (
            [{"op": "set", "parameter": "widht", "value": 1}],  # codespell:ignore
            "there is no parameter 'widht' (did you mean 'width'?)",  # codespell:ignore
        ),
        (
            [{"op": "remove_parameter", "name": "thickness"}],
            "'thickness' is still used by box 'base', box 'upright'",
        ),
        (
            [{"op": "remove_feature", "id": "base"}],
            "'base' is still used by box 'upright', hole 'base_holes'",
        ),
        (
            [{"op": "update_feature", "id": "base", "fields": {"type": "cylinder"}}],
            "'id' and 'type' cannot be changed",
        ),
        (
            [{"op": "add_parameter", "name": "width", "parameter": {"value": 1}}],
            "already exists",
        ),
        (
            [{"op": "add_feature", "after": "nope", "feature": {"id": "x"}}],
            "no feature 'nope' to add it after",
        ),
        ([{"op": "stretch"}], "'stretch' is not an operation"),
        (
            [{"op": "set", "parameter": "width", "value": 90, "extra": 1}],
            "unknown field 'extra'",
        ),
        ([{"op": "set", "parameter": "width"}], "exactly one of 'value' or 'expr'"),
        (
            [{"op": "set", "parameter": "width", "value": 5}],
            "parameters.width: 5 is below its minimum 10",
        ),
        ([], "List should have at least 1 item"),
    ],
)
def test_refused_edits_say_why(bracket, changes, expected):
    issues = _refusal(bracket, changes)

    assert any(expected in issue for issue in issues), issues


def test_replace_swaps_the_whole_part(bracket):
    flange = template_spec("flange")

    edited = apply_changes(bracket, [{"op": "replace", "spec": flange}])

    assert edited == load_spec(flange)


def test_reordering_is_reported(bracket):
    data = bracket.model_dump(mode="json")
    data["features"][2], data["features"][3] = data["features"][3], data["features"][2]

    assert "features reordered" in diff_specs(bracket, load_spec(data))
