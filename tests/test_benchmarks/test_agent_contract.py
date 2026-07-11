"""Tests for benchmarks/shared/agent_contract.py (T6 v2 agent-declared interface).

The parser is STATIC (ast, no exec), so these feed source strings and assert the
validated AgentContract or an actionable AgentContractError.
"""

from __future__ import annotations

import pytest

from benchmarks.shared.agent_contract import (
    CONDITIONING_LAYOUTS,
    AgentContract,
    AgentContractError,
    parse_agent_contract,
    try_parse_agent_contract,
)

_VALID_CONTRACT = """
import torch as th


CONTRACT = {
    "family": "cvae_flat",
    "model_class": "CVAE",
    "conditioning_layout": "flat_2d",
    "checkpoint_filename": "model.pth",
    "checkpoint_key": "model",
    "artifact_suffix": "model",
    "sample_args": ["model", "conditions", "n_samples", "latent_dim", "design_shape", "device"],
    "latent_dim": 32,
}


class CVAE:
    pass
"""


def _src(**overrides) -> str:
    """A candidate source whose CONTRACT is _VALID_CONTRACT's dict with overrides.

    ``overrides`` values are repr()'d into the dict; a value of ``_OMIT`` drops
    the key entirely.
    """
    base = {
        "family": "cvae_flat",
        "model_class": "CVAE",
        "conditioning_layout": "flat_2d",
        "checkpoint_filename": "model.pth",
        "checkpoint_key": "model",
        "artifact_suffix": "model",
        "sample_args": ["model", "conditions", "n_samples"],
        "latent_dim": 32,
    }
    base.update(overrides)
    body = ",\n    ".join(f"{k!r}: {v!r}" for k, v in base.items() if v is not _OMIT)
    return f"CONTRACT = {{\n    {body}\n}}\n"


_OMIT = object()


@pytest.mark.unit
def test_parse_valid_contract():
    c = parse_agent_contract(_VALID_CONTRACT)
    assert isinstance(c, AgentContract)
    assert c.family == "cvae_flat"
    assert c.model_class == "CVAE"
    assert c.conditioning_layout == "flat_2d"
    assert c.checkpoint_filename == "model.pth"
    assert c.checkpoint_key == "model"
    assert c.artifact_suffix == "model"
    assert c.sample_args == (
        "model",
        "conditions",
        "n_samples",
        "latent_dim",
        "design_shape",
        "device",
    )
    assert c.latent_dim == 32


@pytest.mark.unit
def test_latent_dim_optional():
    c = parse_agent_contract(_src(latent_dim=_OMIT))
    assert c.latent_dim is None


@pytest.mark.unit
def test_annotated_contract_assignment_parses():
    """A top-level annotated assignment (CONTRACT: dict = {...}) is recognised,
    not misreported as 'not found' -- an agent may well write the annotation."""
    src = (
        "CONTRACT: dict = {\n"
        "    'family': 'x', 'model_class': 'M', 'conditioning_layout': 'flat_2d',\n"
        "    'checkpoint_filename': 'm.pth', 'checkpoint_key': 'm',\n"
        "    'artifact_suffix': 'm', 'sample_args': ['model', 'conditions'],\n"
        "}\n"
    )
    assert parse_agent_contract(src).family == "x"


@pytest.mark.unit
def test_unknown_keys_ignored():
    """Forward-compatible: family-specific extras don't break parsing."""
    c = parse_agent_contract(_src(num_timesteps=1000, my_custom_flag=True))
    assert c.family == "cvae_flat"


@pytest.mark.unit
def test_layouts_all_accepted():
    for layout in CONDITIONING_LAYOUTS:
        assert (
            parse_agent_contract(_src(conditioning_layout=layout)).conditioning_layout
            == layout
        )


@pytest.mark.unit
def test_missing_contract_raises():
    with pytest.raises(AgentContractError, match="no top-level"):
        parse_agent_contract("x = 1\nclass CVAE: pass\n")


@pytest.mark.unit
def test_contract_inside_function_is_not_top_level():
    src = "def f():\n    CONTRACT = {'family': 'x'}\n    return CONTRACT\n"
    with pytest.raises(AgentContractError, match="no top-level"):
        parse_agent_contract(src)


@pytest.mark.unit
@pytest.mark.parametrize(
    "field",
    [
        "family",
        "model_class",
        "checkpoint_filename",
        "checkpoint_key",
        "artifact_suffix",
        "sample_args",
        "conditioning_layout",
    ],
)
def test_missing_required_field_raises(field):
    with pytest.raises(AgentContractError, match="missing required"):
        parse_agent_contract(_src(**{field: _OMIT}))


@pytest.mark.unit
def test_bad_conditioning_layout_raises():
    with pytest.raises(AgentContractError, match="conditioning_layout"):
        parse_agent_contract(_src(conditioning_layout="spatial_9d"))


@pytest.mark.unit
@pytest.mark.parametrize("bad", [[], "model", ["model", 3], [""]])
def test_bad_sample_args_raises(bad):
    with pytest.raises(AgentContractError, match="sample_args"):
        parse_agent_contract(_src(sample_args=bad))


@pytest.mark.unit
def test_sample_args_must_be_bindable_names():
    """A declared sample_arg the harness has no value to pass (not in SAMPLE_BINDINGS)
    is rejected at parse time, not left to blow up at eval."""
    with pytest.raises(AgentContractError, match="cannot bind"):
        parse_agent_contract(_src(sample_args=["model", "not_a_harness_value"]))


@pytest.mark.unit
def test_sample_args_every_binding_accepted():
    """Every name the harness can bind (SAMPLE_BINDINGS) is a valid sample_arg."""
    from benchmarks.shared.agent_contract import SAMPLE_BINDINGS

    c = parse_agent_contract(_src(sample_args=sorted(SAMPLE_BINDINGS)))
    assert set(c.sample_args) == set(SAMPLE_BINDINGS)


@pytest.mark.unit
@pytest.mark.parametrize("bad", ["", 5, 3.0])
def test_empty_or_nonstr_string_field_raises(bad):
    with pytest.raises(AgentContractError, match="model_class"):
        parse_agent_contract(_src(model_class=bad))


@pytest.mark.unit
@pytest.mark.parametrize("bad", ["big", 3.5, True, 0, -4])
def test_bad_latent_dim_raises(bad):
    """Non-int, bool, and non-positive (0 / negative) latent widths are rejected."""
    with pytest.raises(AgentContractError, match="latent_dim"):
        parse_agent_contract(_src(latent_dim=bad))


@pytest.mark.unit
def test_computed_contract_value_raises():
    """A non-literal CONTRACT (name/call) is rejected -- parsing stays exec-free."""
    src = "N = 32\nCONTRACT = {'family': 'x', 'latent_dim': N}\n"
    with pytest.raises(AgentContractError, match="literal"):
        parse_agent_contract(src)


@pytest.mark.unit
def test_contract_not_a_dict_raises():
    with pytest.raises(AgentContractError, match="dict"):
        parse_agent_contract("CONTRACT = ['family', 'x']\n")


@pytest.mark.unit
def test_unparseable_source_raises():
    with pytest.raises(AgentContractError, match="does not parse"):
        parse_agent_contract("def broken(:\n")


@pytest.mark.unit
def test_try_parse_returns_none_when_absent():
    """A v1 / canonical candidate (no CONTRACT) -> None, so the eval falls back to
    the registered contract instead of erroring."""
    assert try_parse_agent_contract("x = 1\nclass Generator: pass\n") is None
    # A CONTRACT nested in a function is NOT a top-level declaration -> None.
    assert try_parse_agent_contract("def f():\n    CONTRACT = {'a': 1}\n") is None


@pytest.mark.unit
def test_try_parse_parses_when_present():
    c = try_parse_agent_contract(_VALID_CONTRACT)
    assert isinstance(c, AgentContract)
    assert c.family == "cvae_flat"


@pytest.mark.unit
def test_try_parse_raises_on_malformed_present():
    """Present-but-malformed CONTRACT still raises (distinct from absence)."""
    with pytest.raises(AgentContractError, match="missing required"):
        try_parse_agent_contract("CONTRACT = {'family': 'x'}\n")
