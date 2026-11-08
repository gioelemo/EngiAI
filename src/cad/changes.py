"""Edits to a part, as operations rather than a whole new spec.

The agent sends ``[{"op": "set", "parameter": "width", "value": 90}]``, not a
rewritten spec: the change is then exactly what was asked for, and the edit log
can say ``width: 80 → 90``. A list of operations is applied all or nothing,
and the result is checked like any spec.
"""

from __future__ import annotations

import copy
import difflib
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from src.cad import expressions
from src.cad.errors import SpecError, SpecIssue
from src.cad.materials import MaterialName
from src.cad.spec import (
    _FIELD_KINDS,
    FACE_REF_PATTERN,
    Number,
    PartSpec,
    face_ref,
    load_spec,
)


class _Op(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SetParameter(_Op):
    """Give a parameter a new value, or a new expression."""

    op: Literal["set"]
    parameter: str
    value: Number | None = None
    expr: str | None = None

    @model_validator(mode="after")
    def _one(self) -> SetParameter:
        if (self.value is None) == (self.expr is None):
            msg = "needs exactly one of 'value' or 'expr'"
            raise ValueError(msg)
        return self


class AddParameter(_Op):
    op: Literal["add_parameter"]
    name: str
    parameter: dict[str, Any]


class RemoveParameter(_Op):
    op: Literal["remove_parameter"]
    name: str


class AddFeature(_Op):
    """Add a feature, at the end or right after the feature ``after``."""

    op: Literal["add_feature"]
    feature: dict[str, Any]
    after: str | None = None


class UpdateFeature(_Op):
    """Change some fields of a feature; ``null`` removes an optional field."""

    op: Literal["update_feature"]
    id: str
    fields: dict[str, Any]


class RemoveFeature(_Op):
    op: Literal["remove_feature"]
    id: str


class Rename(_Op):
    op: Literal["rename"]
    name: str


class SetMaterial(_Op):
    op: Literal["set_material"]
    material: MaterialName


class Replace(_Op):
    """Replace the whole spec, for a redesign rather than an edit."""

    op: Literal["replace"]
    spec: dict[str, Any]


Change = Annotated[
    SetParameter
    | AddParameter
    | RemoveParameter
    | AddFeature
    | UpdateFeature
    | RemoveFeature
    | Rename
    | SetMaterial
    | Replace,
    Field(discriminator="op"),
]


class _Changes(BaseModel):
    changes: Annotated[list[Change], Field(min_length=1, max_length=64)]


def parse_changes(changes: list[dict[str, Any]]) -> list[Any]:
    """The operations, checked; SpecError says which one is malformed and why."""
    try:
        return _Changes.model_validate({"changes": changes}).changes
    except ValidationError as e:
        issues = []
        for error in e.errors():
            loc = [p for p in error["loc"] if p not in _OP_NAMES]
            path = "changes" + "".join(
                f"[{p}]" if isinstance(p, int) else f".{p}" for p in loc[1:]
            )
            message = str(error["msg"]).removeprefix("Value error, ")
            if error["type"] == "union_tag_invalid":
                message = f"'{(error.get('ctx') or {}).get('tag')}' is not an operation: use {', '.join(_OP_NAMES)}"
            elif error["type"] == "extra_forbidden":
                message = f"unknown field '{error['loc'][-1]}'"
            issues.append(SpecIssue(path, message))
        raise SpecError(issues) from None


_OP_NAMES = (
    "set",
    "add_parameter",
    "remove_parameter",
    "add_feature",
    "update_feature",
    "remove_feature",
    "rename",
    "replace",
)


def apply_changes(spec: PartSpec, changes: list[dict[str, Any]]) -> PartSpec:
    """The spec with ``changes`` applied, all or nothing; SpecError if any fails."""
    operations = parse_changes(changes)
    data = spec.model_dump(mode="json")
    for index, operation in enumerate(operations):
        try:
            data = _apply(data, operation)
        except _RefusedError as e:
            raise SpecError.single(f"changes[{index}]", str(e), e.hint) from None
    return load_spec(data)


class _RefusedError(Exception):
    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.hint = hint


def _apply(data: dict[str, Any], operation: Any) -> dict[str, Any]:  # noqa: PLR0911, PLR0912, PLR0915
    data = copy.deepcopy(data)
    parameters: dict[str, Any] = data["parameters"]
    features: list[dict[str, Any]] = data["features"]
    ids = [f["id"] for f in features]

    if isinstance(operation, SetParameter):
        if operation.parameter not in parameters:
            raise _RefusedError(
                f"there is no parameter '{operation.parameter}'",
                _known(
                    "parameters",
                    list(parameters),
                    operation.parameter
                    if isinstance(operation, SetParameter)
                    else operation.name,
                ),
            )
        parameter = parameters[operation.parameter]
        parameter["value"], parameter["expr"] = operation.value, operation.expr
        return data
    if isinstance(operation, AddParameter):
        if operation.name in parameters:
            raise _RefusedError(
                f"parameter '{operation.name}' already exists; use 'set' to change it"
            )
        parameters[operation.name] = operation.parameter
        return data
    if isinstance(operation, RemoveParameter):
        if operation.name not in parameters:
            raise _RefusedError(
                f"there is no parameter '{operation.name}'",
                _known(
                    "parameters",
                    list(parameters),
                    operation.parameter
                    if isinstance(operation, SetParameter)
                    else operation.name,
                ),
            )
        users = parameter_users(data, operation.name)
        if users:
            raise _RefusedError(
                f"'{operation.name}' is still used by {', '.join(users)}",
                "change those first",
            )
        del parameters[operation.name]
        return data
    if isinstance(operation, AddFeature):
        new_id = operation.feature.get("id")
        if new_id in ids:
            raise _RefusedError(f"a feature '{new_id}' already exists")
        if operation.after is None:
            features.append(operation.feature)
        elif operation.after in ids:
            features.insert(ids.index(operation.after) + 1, operation.feature)
        else:
            raise _RefusedError(
                f"there is no feature '{operation.after}' to add it after",
                _known("features", ids, operation.after),
            )
        return data
    if isinstance(operation, UpdateFeature):
        if operation.id not in ids:
            raise _RefusedError(
                f"there is no feature '{operation.id}'",
                _known("features", ids, operation.id),
            )
        if {"id", "type"} & set(operation.fields):
            raise _RefusedError(
                "'id' and 'type' cannot be changed; remove the feature and add a new one"
            )
        feature = features[ids.index(operation.id)]
        for key, value in operation.fields.items():
            if value is None:
                feature.pop(key, None)
            else:
                feature[key] = value
        return data
    if isinstance(operation, RemoveFeature):
        if operation.id not in ids:
            raise _RefusedError(
                f"there is no feature '{operation.id}'",
                _known("features", ids, operation.id),
            )
        users = feature_users(data, operation.id)
        if users:
            raise _RefusedError(
                f"'{operation.id}' is still used by {', '.join(users)}",
                "change or remove those first",
            )
        features.pop(ids.index(operation.id))
        return data
    if isinstance(operation, Rename):
        data["name"] = operation.name
        return data
    if isinstance(operation, SetMaterial):
        data["material"] = operation.material
        return data
    if isinstance(operation, Replace):
        return copy.deepcopy(operation.spec)
    raise _RefusedError("unknown operation")  # unreachable: parse_changes checks the op


def _known(what: str, names: list[str], wanted: str = "") -> str | None:
    close = difflib.get_close_matches(wanted, names, n=1) if wanted else []
    if close:
        return f"did you mean '{close[0]}'?"
    return f"{what}: {', '.join(names)}" if names else None


def parameter_users(data: dict[str, Any], name: str) -> list[str]:
    """Where a parameter is used: other parameters' expressions and feature dimensions."""
    users = [
        f"parameter '{other}'"
        for other, parameter in data["parameters"].items()
        if other != name
        and parameter.get("expr")
        and name in expressions.names(parameter["expr"])
    ]
    users.extend(f"{f['type']} '{f['id']}'" for f in data["features"] if _uses(f, name))
    return users


def _uses(data: Any, name: str, key: str = "") -> bool:
    if isinstance(data, dict):
        return any(_uses(v, name, k) for k, v in data.items())
    if isinstance(data, (list, tuple)):
        return any(_uses(v, name, key) for v in data)
    if isinstance(data, str) and key in _FIELD_KINDS and data != "through":
        try:
            return name in expressions.names(data)
        except expressions.ExpressionError:
            return False
    return False


def feature_users(data: dict[str, Any], feature_id: str) -> list[str]:
    """The features placed on, or selecting edges of, ``feature_id``."""
    import re  # noqa: PLC0415

    users = []
    for feature in data["features"]:
        refs: list[Any] = []
        if isinstance(feature.get("on"), str) and re.match(
            FACE_REF_PATTERN, feature["on"]
        ):
            refs.append(face_ref(feature["on"])[0])
        edges = feature.get("edges") or {}
        refs += [edges.get("of"), edges.get("feature"), *edges.get("features", [])]
        if isinstance(edges.get("face"), str) and re.match(
            FACE_REF_PATTERN, edges["face"]
        ):
            refs.append(face_ref(edges["face"])[0])
        if feature["id"] != feature_id and feature_id in refs:
            users.append(f"{feature['type']} '{feature['id']}'")
    return users


# --- Describing a change ---------------------------------------------------------------------


def diff_specs(old: PartSpec, new: PartSpec) -> list[str]:
    """What changed, one short line each: ``width: 80 → 90``."""
    lines: list[str] = []
    if old.name != new.name:
        lines.append(f"name: '{old.name}' → '{new.name}'")
    if old.material != new.material:
        lines.append(f"material: {old.material} → {new.material}")

    lines.extend(
        f"- parameter '{name}'"
        for name in sorted(old.parameters.keys() - new.parameters.keys())
    )
    for name, parameter in new.parameters.items():
        before = old.parameters.get(name)
        if before is None:
            lines.append(f"+ parameter '{name}': {_value(parameter)}")
        elif (before.value, before.expr) != (parameter.value, parameter.expr):
            lines.append(f"{name}: {_value(before)} → {_value(parameter)}")

    old_features = {f.id: f for f in old.features}
    new_features = {f.id: f for f in new.features}
    lines.extend(
        f"- {old_features[feature_id].type} '{feature_id}'"
        for feature_id in sorted(old_features.keys() - new_features.keys())
    )
    for feature in new.features:
        previous = old_features.get(feature.id)
        if previous is None:
            lines.append(f"+ {feature.type} '{feature.id}'")
            continue
        flat_old = _flatten(previous.model_dump(mode="json"))
        flat_new = _flatten(feature.model_dump(mode="json"))
        lines.extend(
            f"{feature.id}.{key}: {_show(flat_old.get(key))} → {_show(flat_new.get(key))}"
            for key in sorted(flat_old.keys() | flat_new.keys())
            if flat_old.get(key) != flat_new.get(key)
        )
    kept_old = [f for f in old_features if f in new_features]
    kept_new = [f for f in new_features if f in old_features]
    if kept_old != kept_new:
        lines.append("features reordered")
    return lines


def _value(parameter: Any) -> str:
    return (
        _show(parameter.value) if parameter.value is not None else f"= {parameter.expr}"
    )


def _show(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, (list, tuple)):
        return "(" + ", ".join(_show(v) for v in value) + ")"
    return str(value)


def _flatten(data: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(data, dict):
        flat: dict[str, Any] = {}
        for key, value in data.items():
            flat.update(_flatten(value, f"{prefix}.{key}" if prefix else key))
        return flat
    return {prefix: data}
