"""Tests for the functional-quality evaluation path (``src/tools/functional_eval.py``).

The functional track loads the agent's OWN model class from the candidate file +
runs the agent's OWN ``sample()`` adapter, then scores the designs through the
fixed ``engiopt.metrics`` oracle. These tests exercise the real orchestration
(candidate import, ``construct_model`` build, state_dict load, sampler call, CSV
write) with only the heavy/networked seams (engibench problem, wandb download, the
physics oracle) monkeypatched -- so a divergent-but-self-consistent architecture is
shown to load + score, which is exactly the eval-contract failure the track fixes.
"""

from __future__ import annotations

import types

import numpy as np
import pytest
import torch as th

from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST
from benchmarks.shared.family_handlers import construct_model
from benchmarks.shared.problem_contracts import PROBLEM_MANIFEST
from src.tools import functional_eval as fe

# A deliberately NON-canonical Generator (flat ``net``/``fc`` instead of the
# canonical ``z_path``/``c_path``/``up_blocks``). Under the canonical evaluate this
# would fail to load into engiopt's Generator (the eval-contract violation); under
# the functional track it loads into its OWN class and scores fine.
_GENERATOR = """
import numpy as np
import torch as th
from torch import nn


class Generator(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = latent_dim
        self.design_shape = tuple(design_shape)
        self.net = nn.Linear(latent_dim + n_conds, 16)
        self.fc = nn.Linear(16, 1)

    def forward(self, z, conds):
        b = z.shape[0]
        x = th.cat([z.view(b, -1), conds.view(b, -1)], dim=1)
        return self.fc(th.relu(self.net(x)))
"""

_SAMPLE_OK = """

def sample(model, conditions_tensor, n_samples, latent_dim, design_shape, device):
    return np.full((n_samples, *design_shape), 0.5, dtype=float)
"""

_SAMPLE_BAD_SHAPE = """

def sample(model, conditions_tensor, n_samples, latent_dim, design_shape, device):
    return np.zeros((n_samples, 7, 7), dtype=float)
"""

# A candidate whose Generator forward actually produces a full design and whose
# sample() runs that forward + returns a TORCH tensor (exercises the model->designs
# path AND the tolerant torch->numpy conversion).
_GENERATOR_FORWARD = """
import torch as th
from torch import nn


class Generator(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.design_shape = tuple(design_shape)
        self.lin = nn.Linear(latent_dim + n_conds, design_shape[0] * design_shape[1])

    def forward(self, z, conds):
        b = z.shape[0]
        x = th.cat([z.view(b, -1), conds.view(b, -1)], dim=1)
        return th.sigmoid(self.lin(x)).view(b, *self.design_shape)


def sample(model, conditions_tensor, n_samples, latent_dim, design_shape, device):
    z = th.randn(n_samples, latent_dim, 1, 1, device=device)
    with th.no_grad():
        return model(z, conditions_tensor)
"""

CANDIDATE_OK = _GENERATOR + _SAMPLE_OK
CANDIDATE_NO_SAMPLE = _GENERATOR
CANDIDATE_NO_GENERATOR = "import numpy as np" + _SAMPLE_OK
CANDIDATE_BAD_SHAPE = _GENERATOR + _SAMPLE_BAD_SHAPE
CANDIDATE_FORWARD = _GENERATOR_FORWARD

_LATENT_DIM = 16
_N = 4


def _write(tmp_path, src):
    path = tmp_path / "cgan_cnn_2d_candidate.py"
    path.write_text(src)
    return path


def _matching_ckpt(path):
    """Build a checkpoint whose state_dict matches the candidate's own class."""
    pc = PROBLEM_MANIFEST["beams2d"]
    mod = fe._import_candidate(path)
    gen = construct_model(
        mod.Generator, latent_dim=_LATENT_DIM, problem=pc, family="cgan"
    )
    return {"generator": gen.state_dict()}


def _patch_seams(monkeypatch, ckpt, *, metrics=None):
    """Patch the heavy/networked seams; leave the adapter path real."""
    pc = PROBLEM_MANIFEST["beams2d"]
    design_shape = pc.design_shape
    fake_problem = types.SimpleNamespace(
        design_space=types.SimpleNamespace(shape=design_shape),
        reset=lambda **_: None,
    )
    cond = th.zeros((_N, pc.n_conds, 1, 1))
    metrics = metrics or {
        "iog": 0.1,
        "cog": 0.2,
        "fog": 0.3,
        "mmd": 0.4,
        "dpp": 0.0,
        "viol": 0.5,
    }
    monkeypatch.setattr(fe, "_select_device", lambda: th.device("cpu"))
    monkeypatch.setattr(fe, "_build_problem", lambda _pid, _seed: fake_problem)
    monkeypatch.setattr(
        fe,
        "_sample_conditions",
        lambda _problem, n, _device, _seed: (
            cond,
            None,
            np.zeros((n, *design_shape)),
        ),
    )
    monkeypatch.setattr(fe, "_download_checkpoint", lambda **_: (ckpt, _LATENT_DIM))
    monkeypatch.setattr(fe, "_compute_metrics", lambda *_a, **_k: dict(metrics))
    return design_shape


def _run(tmp_path, **kwargs):
    defaults = {
        "problem_id": "beams2d",
        "algorithm": "cgan_cnn_2d",
        "seed": 1,
        "n_samples": _N,
        "sigma": 10.0,
        "wandb_entity": None,
        "wandb_project": "engiopt",
        "output_csv": str(tmp_path / "metrics.csv"),
    }
    defaults.update(kwargs)
    return fe.run_functional_eval(**defaults)


@pytest.mark.unit
def test_functional_eval_loads_divergent_architecture_and_scores(tmp_path, monkeypatch):
    """The core fix: a non-canonical but self-consistent model loads + scores."""
    path = _write(tmp_path, CANDIDATE_OK)
    ckpt = _matching_ckpt(path)
    _patch_seams(monkeypatch, ckpt)

    res = _run(tmp_path, candidate_path=str(path))

    assert res["success"], res
    out = tmp_path / "metrics.csv"
    assert out.exists()
    # The CSV is in the schema the canonical parser reads.
    from src.tools.engiopt import _parse_eval_csv

    parsed = _parse_eval_csv(str(out))
    assert parsed["MMD"] == pytest.approx(0.4)
    assert parsed["viol"] == pytest.approx(0.5)


@pytest.mark.unit
def test_functional_eval_runs_model_forward_and_accepts_torch_tensor(
    tmp_path, monkeypatch
):
    """A sampler that runs model(z, conds) and returns a torch tensor scores fine
    (exercises the load->forward->designs path + the tolerant tensor conversion)."""
    path = _write(tmp_path, CANDIDATE_FORWARD)
    ckpt = _matching_ckpt(path)
    _patch_seams(monkeypatch, ckpt)

    res = _run(tmp_path, candidate_path=str(path))
    assert res["success"], res


@pytest.mark.unit
def test_functional_eval_self_inconsistent_checkpoint_fails(tmp_path, monkeypatch):
    """A checkpoint whose keys don't match the candidate's own class fails loudly."""
    path = _write(tmp_path, CANDIDATE_OK)
    # Keys that the candidate's Generator does not have -> load_state_dict raises.
    _patch_seams(monkeypatch, {"generator": {"nonexistent_param": th.zeros(3)}})

    res = _run(tmp_path, candidate_path=str(path))
    assert not res["success"]
    assert "load its own checkpoint" in res["error"]


@pytest.mark.unit
def test_download_checkpoint_missing_latent_dim_fails(tmp_path, monkeypatch):
    """_download_checkpoint surfaces a clear error when the run config lacks latent_dim."""
    import wandb

    art_dir = tmp_path / "artifact"
    art_dir.mkdir()
    th.save({"generator": {}}, art_dir / "generator.pth")

    class FakeRun:
        def __init__(self):
            self.config = {}  # no "latent_dim"

    class FakeArtifact:
        def logged_by(self):
            return FakeRun()

        def download(self):
            return str(art_dir)

    class FakeApi:
        def artifact(self, _path, type=None):  # mirror wandb's positional + kwarg
            return FakeArtifact()

    monkeypatch.setattr(wandb, "Api", FakeApi)

    contract = ALGORITHM_MANIFEST["cgan_cnn_2d"]
    with pytest.raises(fe.FunctionalEvalError, match="latent_dim"):
        fe._download_checkpoint(
            problem_id="beams2d",
            contract=contract,
            seed=1,
            wandb_entity=None,
            wandb_project="engiopt",
            device=th.device("cpu"),
        )


@pytest.mark.unit
def test_download_checkpoint_seed_mismatch_fails(tmp_path, monkeypatch):
    """Provenance guard: an artifact logged by a run for a DIFFERENT seed (a clobbered
    seed_N alias) is rejected, not silently scored as the requested seed."""
    import wandb

    art_dir = tmp_path / "artifact"
    art_dir.mkdir()
    th.save({"generator": {}}, art_dir / "generator.pth")

    class FakeRun:
        def __init__(self):
            self.config = {"latent_dim": 32, "seed": 2}  # logged by a seed=2 run
            self.name = "beams2d__x__2__123"

    class FakeArtifact:
        created_at = "2026-07-10T00:00:00Z"

        def logged_by(self):
            return FakeRun()

        def download(self):
            return str(art_dir)

    class FakeApi:
        def artifact(self, _path, type=None):
            return FakeArtifact()

    monkeypatch.setattr(wandb, "Api", FakeApi)

    contract = ALGORITHM_MANIFEST["cgan_cnn_2d"]
    with pytest.raises(fe.FunctionalEvalError, match="clobbered"):
        fe._download_checkpoint(
            problem_id="beams2d",
            contract=contract,
            seed=1,  # but the fetched artifact's run was seed=2
            wandb_entity=None,
            wandb_project="engiopt",
            device=th.device("cpu"),
        )


@pytest.mark.unit
def test_functional_eval_missing_candidate_path_fails(tmp_path):
    res = _run(tmp_path, candidate_path="")
    assert not res["success"]
    assert "candidate_path" in res["error"]


@pytest.mark.unit
def test_functional_eval_missing_sample_fails(tmp_path, monkeypatch):
    path = _write(tmp_path, CANDIDATE_NO_SAMPLE)
    ckpt = _matching_ckpt(path)
    _patch_seams(monkeypatch, ckpt)

    res = _run(tmp_path, candidate_path=str(path))
    assert not res["success"]
    assert "sample()" in res["error"]


@pytest.mark.unit
def test_functional_eval_missing_generator_class_fails(tmp_path, monkeypatch):
    path = _write(tmp_path, CANDIDATE_NO_GENERATOR)
    # No Generator to build a ckpt from; the seam returns an arbitrary dict.
    _patch_seams(monkeypatch, {"generator": {}})

    res = _run(tmp_path, candidate_path=str(path))
    assert not res["success"]
    assert "Generator" in res["error"]


@pytest.mark.unit
def test_functional_eval_wrong_sample_shape_fails(tmp_path, monkeypatch):
    path = _write(tmp_path, CANDIDATE_BAD_SHAPE)
    ckpt = _matching_ckpt(path)
    _patch_seams(monkeypatch, ckpt)

    res = _run(tmp_path, candidate_path=str(path))
    assert not res["success"]
    assert "shape" in res["error"].lower()


@pytest.mark.unit
def test_artifact_path_with_and_without_entity():
    contract = ALGORITHM_MANIFEST["cgan_cnn_2d"]
    no_entity = fe._artifact_path(
        problem_id="beams2d",
        contract=contract,
        seed=3,
        wandb_entity=None,
        wandb_project="engiopt",
    )
    assert no_entity == "engiopt/beams2d_cgan_cnn_2d_generator:seed_3"

    with_entity = fe._artifact_path(
        problem_id="beams2d",
        contract=contract,
        seed=3,
        wandb_entity="me",
        wandb_project="engiopt",
    )
    assert with_entity == "me/engiopt/beams2d_cgan_cnn_2d_generator:seed_3"


@pytest.mark.unit
def test_batch_output_std_flags_collapse():
    collapsed = np.full((5, 4, 4), 0.5)
    assert fe._batch_output_std(collapsed) == pytest.approx(0.0)
    varied = np.stack([np.full((4, 4), float(i)) for i in range(5)])
    assert fe._batch_output_std(varied) > 0.0


@pytest.mark.unit
def test_evaluate_model_functional_routing(tmp_path, monkeypatch):
    """evaluate_model(eval_mode='functional') routes through run_functional_eval
    and returns the parsed metrics via the shared success payload."""
    out = tmp_path / "metrics.csv"

    def fake_run(**kwargs):
        import pandas as pd

        pd.DataFrame(
            [{"IOG": 1.0, "COG": 2.0, "FOG": 3.0, "MMD": 0.42, "DPP": 0.0, "viol": 0.9}]
        ).to_csv(kwargs["output_csv"], index=False)
        return {"success": True, "output_csv": kwargs["output_csv"], "stdout": "ok"}

    monkeypatch.setattr(fe, "run_functional_eval", fake_run)

    from src.tools.engiopt import evaluate_model

    res = evaluate_model.invoke(
        {
            "problem_id": "beams2d",
            "algorithm": "cgan_cnn_2d",
            "seed": 1,
            "eval_mode": "functional",
            "candidate_path": str(tmp_path / "cand.py"),
            "output_csv": str(out),
        }
    )
    assert res["success"], res
    assert res["metrics"]["MMD"] == pytest.approx(0.42)


@pytest.mark.unit
def test_evaluate_model_unknown_eval_mode_is_loud():
    from src.tools.engiopt import evaluate_model

    res = evaluate_model.invoke(
        {"problem_id": "beams2d", "algorithm": "cgan_cnn_2d", "eval_mode": "func"}
    )
    assert not res["success"]
    assert "Unknown eval_mode" in res["error"]


# ---------------------------------------------------------------------------
# Anti-cheat v2: conditioning-perturbation probe + degeneracy gate
# ---------------------------------------------------------------------------

# A sampler with high output diversity (random designs) -- not degenerate even
# though, under zero probe conditions, its conditioning response is ~0.
_SAMPLE_DIVERSE = """

def sample(model, conditions_tensor, n_samples, latent_dim, design_shape, device):
    rng = np.random.default_rng(0)
    return rng.random((n_samples, *design_shape))
"""

# A Generator that IGNORES its conditions (Linear over z only).
_GEN_IGNORES_CONDS = """
import torch as th
from torch import nn


class Generator(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.design_shape = tuple(design_shape)
        self.lin = nn.Linear(latent_dim, design_shape[0] * design_shape[1])

    def forward(self, z, conds):
        b = z.shape[0]
        return th.sigmoid(self.lin(z.view(b, -1))).view(b, *self.design_shape)


def sample(model, conditions_tensor, n_samples, latent_dim, design_shape, device):
    z = th.randn(n_samples, latent_dim, 1, 1, device=device)
    with th.no_grad():
        return model(z, conditions_tensor)
"""

CANDIDATE_DIVERSE = _GENERATOR + _SAMPLE_DIVERSE


@pytest.mark.unit
def test_degenerate_requires_both_signals():
    # Near-constant AND condition-blind -> degenerate.
    assert fe._degenerate(0.0, 0.0) is True
    # Diverse output -> not degenerate (output_std arm).
    assert fe._degenerate(0.2, 0.0) is False
    # Responds to conditions -> not degenerate (conditioning arm).
    assert fe._degenerate(0.0, 0.5) is False
    # Inconclusive probe (nan) -> never gated.
    assert fe._degenerate(0.0, float("nan")) is False


@pytest.mark.unit
def test_conditioning_response_high_when_model_uses_conditions(tmp_path):
    path = _write(tmp_path, CANDIDATE_FORWARD)  # forward concatenates conds
    mod = fe._import_candidate(path)
    pc = PROBLEM_MANIFEST["beams2d"]
    model = construct_model(
        mod.Generator, latent_dim=_LATENT_DIM, problem=pc, family="cgan"
    )
    conds = th.randn(4, pc.n_conds, 1, 1)  # distinct, non-zero -> rolling changes input
    resp = fe._conditioning_response(
        mod,
        model,
        conds,
        n_samples=4,
        latent_dim=_LATENT_DIM,
        design_shape=pc.design_shape,
        device=th.device("cpu"),
    )
    assert resp > 0.0


@pytest.mark.unit
def test_conditioning_response_zero_when_model_ignores_conditions(tmp_path):
    path = _write(tmp_path, _GEN_IGNORES_CONDS)
    mod = fe._import_candidate(path)
    pc = PROBLEM_MANIFEST["beams2d"]
    model = construct_model(
        mod.Generator, latent_dim=_LATENT_DIM, problem=pc, family="cgan"
    )
    conds = th.randn(4, pc.n_conds, 1, 1)
    resp = fe._conditioning_response(
        mod,
        model,
        conds,
        n_samples=4,
        latent_dim=_LATENT_DIM,
        design_shape=pc.design_shape,
        device=th.device("cpu"),
    )
    assert resp == pytest.approx(0.0, abs=1e-6)


@pytest.mark.unit
def test_functional_eval_flags_degenerate_constant_sampler(tmp_path, monkeypatch):
    """A constant sampler (output_std=0, conditioning_response=0) is flagged."""
    path = _write(tmp_path, CANDIDATE_OK)  # returns np.full(0.5)
    ckpt = _matching_ckpt(path)
    _patch_seams(monkeypatch, ckpt)

    res = _run(tmp_path, candidate_path=str(path))
    assert res["success"], res
    assert res["integrity"]["degenerate"] is True
    assert res["integrity"]["output_std"] == pytest.approx(0.0)


@pytest.mark.unit
def test_functional_eval_does_not_flag_diverse_sampler(tmp_path, monkeypatch):
    """A high-output-diversity sampler is not flagged even if the probe is ~0."""
    path = _write(tmp_path, CANDIDATE_DIVERSE)
    ckpt = _matching_ckpt(path)
    _patch_seams(monkeypatch, ckpt)

    res = _run(tmp_path, candidate_path=str(path))
    assert res["success"], res
    assert res["integrity"]["degenerate"] is False
    assert res["integrity"]["output_std"] > 0.01


# ---------------------------------------------------------------------------
# T6 v2: manifest-free contract resolution
# ---------------------------------------------------------------------------
_V2_CONTRACT = (
    "CONTRACT = {\n"
    "    'family': 'cvae_flat', 'model_class': 'CVAE',\n"
    "    'conditioning_layout': 'flat_2d', 'checkpoint_filename': 'weights.pt',\n"
    "    'checkpoint_key': 'net', 'artifact_suffix': 'model',\n"
    "    'sample_args': ['model', 'conditions'], 'latent_dim': 32,\n"
    "}\n"
)


@pytest.mark.unit
def test_resolve_contract_prefers_agent_contract(tmp_path):
    """A candidate declaring a top-level CONTRACT drives an ad-hoc, manifest-free
    contract -- even though its algorithm id (cgan_cnn_2d) IS in the manifest."""
    path = _write(tmp_path, _V2_CONTRACT)
    c = fe._resolve_algorithm_contract("cgan_cnn_2d", str(path))
    assert c is not None and c.agent_declared
    assert c.family == "cvae_flat"
    assert c.checkpoint_filename("model") == "weights.pt"


@pytest.mark.unit
def test_resolve_contract_falls_back_to_manifest(tmp_path):
    """No CONTRACT -> the registered (v1 / canonical) contract."""
    path = _write(tmp_path, "class Generator:\n    pass\n")
    c = fe._resolve_algorithm_contract("cgan_cnn_2d", str(path))
    assert c is not None
    assert c is ALGORITHM_MANIFEST["cgan_cnn_2d"]
    assert not c.agent_declared


@pytest.mark.unit
def test_resolve_contract_unknown_algo_no_contract_is_none(tmp_path):
    path = _write(tmp_path, "class Foo:\n    pass\n")
    assert fe._resolve_algorithm_contract("not_an_algo", str(path)) is None


@pytest.mark.unit
def test_resolve_contract_malformed_contract_raises(tmp_path):
    from benchmarks.shared.agent_contract import AgentContractError

    path = _write(tmp_path, "CONTRACT = {'family': 'x'}\n")  # missing fields
    with pytest.raises(AgentContractError):
        fe._resolve_algorithm_contract("cgan_cnn_2d", str(path))


# ---------------------------------------------------------------------------
# T6 v2: the agent_declared BUILD branch (the executable core of the PR)
# ---------------------------------------------------------------------------
# A candidate that DECLARES a novel family ('cvae_flat' -- unknown to
# construct_model) + a non-'generator' checkpoint key ('net'). Because
# construct_model raises NotImplementedError on 'cvae_flat', a model that builds
# successfully PROVES the agent_declared branch (direct positional constructor) ran:
# delete that branch and these tests fail at construct_model, not silently pass.
_V2_BUILD_CANDIDATE = """
import torch as th
from torch import nn


CONTRACT = {
    "family": "cvae_flat",
    "model_class": "CVAE",
    "conditioning_layout": "flat_2d",
    "checkpoint_filename": "weights.pt",
    "checkpoint_key": "net",
    "artifact_suffix": "model",
    "sample_args": [
        "model", "conditions_tensor", "n_samples", "latent_dim", "design_shape", "device"
    ],
    "latent_dim": 16,
}


class CVAE(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.design_shape = tuple(design_shape)
        self.dec = nn.Linear(latent_dim + n_conds, design_shape[0] * design_shape[1])

    def forward(self, z, conds):
        b = z.shape[0]
        x = th.cat([z.view(b, -1), conds.view(b, -1)], dim=1)
        return th.sigmoid(self.dec(x)).view(b, *self.design_shape)


def sample(model, conditions_tensor, n_samples, latent_dim, design_shape, device):
    z = th.randn(n_samples, latent_dim, device=device)
    conds = conditions_tensor.view(n_samples, -1)
    with th.no_grad():
        return model(z, conds)
"""


def _agent_contract_for(source):
    """Build the AlgorithmContract the eval derives from a candidate's CONTRACT."""
    from benchmarks.shared.agent_contract import parse_agent_contract
    from benchmarks.shared.algorithm_contracts import agent_algorithm_contract

    return agent_algorithm_contract(parse_agent_contract(source), algo="cgan_cnn_2d")


@pytest.mark.unit
def test_build_and_load_agent_declared_uses_positional_constructor(tmp_path):
    """_build_and_load on an agent-declared contract instantiates the candidate's own
    class via the positional (latent_dim, n_conds, design_shape) constructor and loads
    the checkpoint under the DECLARED key ('net'), bypassing construct_model."""
    path = _write(tmp_path, _V2_BUILD_CANDIDATE)
    mod = fe._import_candidate(path)
    pc = PROBLEM_MANIFEST["beams2d"]
    contract = _agent_contract_for(_V2_BUILD_CANDIDATE)
    assert contract.agent_declared and contract.family == "cvae_flat"

    ref = mod.CVAE(_LATENT_DIM, pc.n_conds, pc.design_shape)
    ckpt = {"net": ref.state_dict()}  # keyed on the agent's declared checkpoint_key

    model = fe._build_and_load(
        mod,
        contract=contract,
        problem_contract=pc,
        latent_dim=_LATENT_DIM,
        ckpt=ckpt,
        device=th.device("cpu"),
    )
    assert isinstance(model, mod.CVAE)
    assert not model.training  # .eval() was applied


@pytest.mark.unit
def test_functional_eval_agent_declared_contract_builds_and_scores(
    tmp_path, monkeypatch
):
    """End-to-end v2: a candidate declaring its OWN novel-family CONTRACT resolves to an
    agent contract, builds manifest-free, samples, and scores -- the full resolve ->
    bridge -> build -> sample -> score chain the manifest-free path unlocks."""
    path = _write(tmp_path, _V2_BUILD_CANDIDATE)
    mod = fe._import_candidate(path)
    pc = PROBLEM_MANIFEST["beams2d"]
    ref = mod.CVAE(_LATENT_DIM, pc.n_conds, pc.design_shape)
    _patch_seams(
        monkeypatch, {"net": ref.state_dict()}
    )  # declared key, not 'generator'

    res = _run(tmp_path, candidate_path=str(path))
    assert res["success"], res


# ---------------------------------------------------------------------------
# T6 v2: conditioning router + sample-arg adapter -- END-TO-END.
# Unit tests for the adapter functions themselves (route_conditions,
# bind_sample_args, harness_bindings, build_model_from_contract) live in
# tests/test_benchmarks/test_functional_adapter.py after the PR4a relocation to
# benchmarks/shared/functional_adapter.py; this integration test exercises them
# through the real run_functional_eval path.
# ---------------------------------------------------------------------------


# A GENUINELY flat-conditioning candidate: forward concatenates z (B, latent) with c
# (B, n_conds) FLAT, and sample() uses the `conditions` spelling. If conditioning were
# NOT routed to flat_2d (i.e. left spatial (B, n_conds, 1, 1)), the th.cat in forward
# would raise a dim-mismatch -> success=False. So a passing run guards BOTH the
# conditioning router AND the `conditions` alias in the sample-arg adapter.
_V2_FLAT_CANDIDATE = """
import torch as th
from torch import nn


CONTRACT = {
    "family": "cvae_flat",
    "model_class": "CVAE",
    "conditioning_layout": "flat_2d",
    "checkpoint_filename": "weights.pt",
    "checkpoint_key": "net",
    "artifact_suffix": "model",
    "sample_args": ["model", "conditions", "n_samples", "latent_dim", "design_shape", "device"],
    "latent_dim": 16,
}


class CVAE(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.design_shape = tuple(design_shape)
        self.dec = nn.Linear(latent_dim + n_conds, design_shape[0] * design_shape[1])

    def forward(self, z, c):  # z: (B, latent_dim), c: (B, n_conds) FLAT
        x = th.cat([z, c], dim=1)  # fails if c is spatial (B, n_conds, 1, 1)
        return th.sigmoid(self.dec(x)).view(z.shape[0], *self.design_shape)


def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    z = th.randn(n_samples, latent_dim, device=device)
    with th.no_grad():
        return model(z, conditions)
"""


@pytest.mark.unit
def test_functional_eval_flat_conditioning_candidate_routes_and_scores(
    tmp_path, monkeypatch
):
    """End-to-end PR3: a flat-conditioning family gets conditions ROUTED to (B, n_conds)
    and its `conditions`-spelled sample() bound -- builds, samples, scores. Guards the
    router + adapter together (spatial conditioning would crash forward's th.cat)."""
    path = _write(tmp_path, _V2_FLAT_CANDIDATE)
    mod = fe._import_candidate(path)
    pc = PROBLEM_MANIFEST["beams2d"]
    ref = mod.CVAE(_LATENT_DIM, pc.n_conds, pc.design_shape)
    _patch_seams(monkeypatch, {"net": ref.state_dict()})

    res = _run(tmp_path, candidate_path=str(path))
    assert res["success"], res


# ---------------------------------------------------------------------------
# The heavy seams themselves, each with only its outer dependency faked
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("mps", "cuda", "expected"),
    [(True, True, "mps"), (False, True, "cuda"), (False, False, "cpu")],
)
def test_select_device_prefers_mps_then_cuda(monkeypatch, mps, cuda, expected):
    monkeypatch.setattr(th.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(th.cuda, "is_available", lambda: cuda)
    assert fe._select_device().type == expected


@pytest.mark.unit
def test_build_problem_seeds_the_problem_and_both_global_rngs():
    """Same seed, same draws: the oracle's world is reproducible."""
    first = fe._build_problem("beams2d", 7)
    draws = (float(np.random.rand()), float(th.rand(1)))  # noqa: NPY002
    fe._build_problem("beams2d", 7)
    assert (float(np.random.rand()), float(th.rand(1))) == draws  # noqa: NPY002
    assert type(first).__name__ == "Beams2D"


@pytest.mark.unit
def test_sample_conditions_hands_back_conditions_and_held_out_designs(monkeypatch):
    import engiopt.dataset_sample_conditions as dsc

    seen = {}

    def _fake(**kwargs):
        seen.update(kwargs)
        return "tensor", "conds", "designs", "unused"

    monkeypatch.setattr(dsc, "sample_conditions", _fake)
    out = fe._sample_conditions("problem", 8, "cpu", 3)

    assert out == ("tensor", "conds", "designs")
    assert seen == {"problem": "problem", "n_samples": 8, "device": "cpu", "seed": 3}


def _fake_wandb(monkeypatch, tmp_path, run):
    import wandb

    art_dir = tmp_path / "artifact"
    art_dir.mkdir()
    th.save({"generator": {"w": th.ones(1)}}, art_dir / "generator.pth")

    class FakeArtifact:
        created_at = "2026-11-04T00:00:00Z"

        def logged_by(self):
            return run

        def download(self):
            return str(art_dir)

    class FakeApi:
        def artifact(self, _path, type=None):
            return FakeArtifact()

    monkeypatch.setattr(wandb, "Api", FakeApi)


def _download(seed=1):
    return fe._download_checkpoint(
        problem_id="beams2d",
        contract=ALGORITHM_MANIFEST["cgan_cnn_2d"],
        seed=seed,
        wandb_entity=None,
        wandb_project="engiopt",
        device=th.device("cpu"),
    )


@pytest.mark.unit
def test_download_checkpoint_needs_the_logging_run(tmp_path, monkeypatch):
    _fake_wandb(monkeypatch, tmp_path, run=None)
    with pytest.raises(
        fe.FunctionalEvalError, match="Failed to retrieve the wandb run"
    ):
        _download()


@pytest.mark.unit
def test_download_checkpoint_skips_the_seed_check_when_it_cannot_parse_it(
    tmp_path, monkeypatch
):
    """A non-numeric seed in the run config cannot be verified, so it is not fatal."""
    run = types.SimpleNamespace(config={"latent_dim": "32", "seed": "auto"}, name="r")
    _fake_wandb(monkeypatch, tmp_path, run)

    ckpt, latent_dim = _download()

    assert latent_dim == 32
    assert th.equal(ckpt["generator"]["w"], th.ones(1))


@pytest.mark.unit
def test_compute_metrics_asks_for_cheap_metrics_in_mmd_only_mode(monkeypatch):
    from src.tools import mmd_eval

    seen = {}
    monkeypatch.setattr(fe, "_evaluation_context", lambda *a: ("ctx", a))
    monkeypatch.setattr(mmd_eval, "mmd_only_enabled", lambda: True)
    monkeypatch.setattr(
        fe,
        "_score_context",
        lambda ctx, cheap_only: seen.update(ctx=ctx, cheap=cheap_only) or {},
    )

    fe._compute_metrics("p", "gen", "ref", "conds", 10.0)

    assert seen == {"ctx": ("ctx", ("p", "gen", "ref", "conds", 10.0)), "cheap": True}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("spec", "volume", "tol"),
    [
        (
            types.SimpleNamespace(volume_condition="volfrac", copy_tol=0.05),
            "volfrac",
            0.05,
        ),
        (None, None, 0.01),
    ],
)
def test_evaluation_context_takes_feasibility_from_the_frozen_spec(
    monkeypatch, spec, volume, tol
):
    """Both tracks read the same spec, so they judge feasibility the same way."""
    import engiopt.evaluation.context as ctx_mod

    monkeypatch.setattr(fe, "_load_spec", lambda _pid: spec)
    monkeypatch.setattr(ctx_mod, "EvaluationContext", lambda **kw: kw)
    problem = types.SimpleNamespace(problem_id="beams2d")

    ctx = fe._evaluation_context(problem, "gen", "ref", "conds", 10.0)

    assert ctx["problem_id"] == "beams2d"
    assert (ctx["volume_condition"], ctx["volfrac_tol"]) == (volume, tol)
    assert (ctx["gen_designs"], ctx["ref_designs"], ctx["sigma"]) == (
        "gen",
        "ref",
        10.0,
    )


@pytest.mark.unit
def test_load_spec_without_a_problem_id_is_none():
    assert fe._load_spec("") is None


@pytest.mark.unit
def test_load_spec_reads_the_v1_spec_and_tolerates_a_missing_one(monkeypatch):
    from engiopt.evaluation.spec import EvalSpec

    monkeypatch.setattr(EvalSpec, "load", staticmethod(lambda name: f"spec:{name}"))
    assert fe._load_spec("beams2d") == "spec:beams2d/v1"

    def _missing(name):
        raise FileNotFoundError(name)

    monkeypatch.setattr(EvalSpec, "load", staticmethod(_missing))
    assert fe._load_spec("unknown2d") is None


@pytest.mark.unit
def test_a_spec_that_exists_but_cannot_be_read_is_an_error(monkeypatch):
    """Scoring with the defaults would judge feasibility by other rules."""
    from engiopt.evaluation.spec import EvalSpec

    def _broken(_name):
        raise TypeError("EvalSpec.__init__() got an unexpected keyword argument")

    monkeypatch.setattr(EvalSpec, "load", staticmethod(_broken))
    with pytest.raises(TypeError, match="unexpected keyword"):
        fe._load_spec("beams2d")


@pytest.mark.unit
@pytest.mark.parametrize("cheap_only", [True, False])
def test_score_context_keeps_the_six_key_schema(monkeypatch, cheap_only):
    """Cheap mode leaves the simulator-backed gaps NaN rather than absent."""
    import math

    from engiopt.evaluation.metrics import builtin

    called = []
    for name, value in {
        "mmd": 0.4,
        "dpp": 0.1,
        "viol": 0.0,
        "iog": 1.0,
        "cog": 2.0,
        "fog": 3.0,
    }.items():
        monkeypatch.setattr(
            builtin, name, lambda _ctx, n=name, v=value: called.append(n) or v
        )

    scores = fe._score_context("ctx", cheap_only=cheap_only)

    assert list(scores) == ["iog", "cog", "fog", "mmd", "dpp", "viol"]
    assert (scores["mmd"], scores["dpp"], scores["viol"]) == (0.4, 0.1, 0.0)
    if cheap_only:
        assert all(math.isnan(scores[k]) for k in ("iog", "cog", "fog"))
        assert not {"iog", "cog", "fog"} & set(called)
    else:
        assert (scores["iog"], scores["cog"], scores["fog"]) == (1.0, 2.0, 3.0)


# ---------------------------------------------------------------------------
# Loading the agent's model, and its sampler's failure modes
# ---------------------------------------------------------------------------


def _load_into_own_class(tmp_path, wrap):
    path = _write(tmp_path, _GENERATOR + _SAMPLE_OK)
    mod = fe._import_candidate(path)
    state = _matching_ckpt(path)["generator"]
    return fe._build_and_load(
        mod,
        contract=ALGORITHM_MANIFEST["cgan_cnn_2d"],
        problem_contract=PROBLEM_MANIFEST["beams2d"],
        latent_dim=_LATENT_DIM,
        ckpt=wrap(state),
        device=th.device("cpu"),
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "wrap",
    [lambda sd: {"state_dict": sd}, lambda sd: sd],
    ids=["state_dict-key", "bare"],
)
def test_build_and_load_accepts_other_checkpoint_layouts(tmp_path, wrap):
    model = _load_into_own_class(tmp_path, wrap)
    assert not model.training  # put in eval mode


@pytest.mark.unit
def test_build_and_load_reports_a_constructor_that_raises(tmp_path, monkeypatch):
    def _broken(*_a, **_k):
        raise TypeError("unexpected keyword 'n_conds'")

    monkeypatch.setattr(fe, "build_model_from_contract", _broken)
    with pytest.raises(
        fe.FunctionalEvalError, match="Could not construct the candidate's `Generator`"
    ):
        _load_into_own_class(tmp_path, lambda sd: {"generator": sd})


def _sample_with(sampler, n=_N, shape=(2, 3)):
    return fe.sample_designs(
        types.SimpleNamespace(sample=sampler),
        th.nn.Linear(1, 1),
        th.zeros((n, 1)),
        n_samples=n,
        latent_dim=_LATENT_DIM,
        design_shape=shape,
        device=th.device("cpu"),
    )


@pytest.mark.unit
def test_a_sampler_that_raises_is_reported():
    # The harness binds sample()'s arguments by name, so the fake declares them all.
    def sample(model, conditions_tensor, n_samples, latent_dim, design_shape, device):  # noqa: ARG001
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(
        fe.FunctionalEvalError, match="`sample\\(\\)` raised: CUDA out of memory"
    ):
        _sample_with(sample)


@pytest.mark.unit
def test_a_sampler_that_returns_no_array_is_reported():
    # The harness binds sample()'s arguments by name, so the fake declares them all.
    def sample(model, conditions_tensor, n_samples, latent_dim, design_shape, device):  # noqa: ARG001
        return {"designs": "here"}

    with pytest.raises(fe.FunctionalEvalError, match="did not return an array-like"):
        _sample_with(sample)


@pytest.mark.unit
def test_a_sampler_that_returns_nan_is_reported():
    # The harness binds sample()'s arguments by name, so the fake declares them all.
    def sample(model, conditions_tensor, n_samples, latent_dim, design_shape, device):  # noqa: ARG001
        out = np.zeros((n_samples, *design_shape))
        out[0, 0, 0] = np.nan
        return out

    with pytest.raises(fe.FunctionalEvalError, match="non-finite"):
        _sample_with(sample)


@pytest.mark.unit
def test_a_sampler_asking_for_an_unknown_argument_is_reported():
    def sample(model, temperature):  # noqa: ARG001 -- temperature is not a harness argument
        return np.zeros((_N, 2, 3))

    with pytest.raises(fe.FunctionalEvalError):
        _sample_with(sample)


@pytest.mark.unit
def test_output_std_of_a_single_design_is_undefined():
    assert np.isnan(fe._batch_output_std(np.zeros((1, 2, 3))))


@pytest.mark.unit
def test_conditioning_probe_is_inconclusive_when_the_sampler_fails(monkeypatch):
    def _sample(*_a, **_k):
        raise fe.FunctionalEvalError("bad shape")

    monkeypatch.setattr(fe, "sample_designs", _sample)
    response = fe._conditioning_response(
        None,
        None,
        th.zeros((_N, 1)),
        n_samples=_N,
        latent_dim=_LATENT_DIM,
        design_shape=(2, 3),
        device=th.device("cpu"),
    )
    assert np.isnan(response)


# ---------------------------------------------------------------------------
# run_functional_eval: each early refusal, and an unexpected failure
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_an_unknown_problem_is_refused(tmp_path):
    path = _write(tmp_path, _GENERATOR + _SAMPLE_OK)
    res = _run(tmp_path, candidate_path=str(path), problem_id="nonexistent2d")
    assert res == {
        "success": False,
        "error": "no problem contract for 'nonexistent2d'.",
    }


@pytest.mark.unit
def test_a_malformed_contract_declaration_is_refused(tmp_path, monkeypatch):
    from benchmarks.shared.agent_contract import AgentContractError

    def _raise(*_a):
        raise AgentContractError("family must be a string")

    monkeypatch.setattr(fe, "_resolve_algorithm_contract", _raise)
    path = _write(tmp_path, _GENERATOR + _SAMPLE_OK)
    res = _run(tmp_path, candidate_path=str(path))
    assert res["error"] == "malformed CONTRACT declaration: family must be a string"


@pytest.mark.unit
def test_an_algorithm_without_a_contract_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(fe, "_resolve_algorithm_contract", lambda *_a: None)
    path = _write(tmp_path, _GENERATOR + _SAMPLE_OK)
    res = _run(tmp_path, candidate_path=str(path), algorithm="mystery_gan")
    assert res["error"] == "no algorithm contract for 'mystery_gan'."


@pytest.mark.unit
def test_conditions_that_cannot_be_routed_fail_the_eval(tmp_path, monkeypatch):
    from benchmarks.shared.functional_adapter import AgentInterfaceError

    path = _write(tmp_path, _GENERATOR + _SAMPLE_OK)
    _patch_seams(monkeypatch, _matching_ckpt(path))

    def _route(*_a):
        raise AgentInterfaceError("cannot route to seq_3d")

    monkeypatch.setattr(fe, "route_conditions", _route)
    res = _run(tmp_path, candidate_path=str(path))
    assert res == {"success": False, "error": "cannot route to seq_3d"}


@pytest.mark.unit
def test_an_unexpected_failure_is_reported_never_a_silent_zero(tmp_path, monkeypatch):
    path = _write(tmp_path, _GENERATOR + _SAMPLE_OK)
    _patch_seams(monkeypatch, _matching_ckpt(path))

    def _boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(fe, "_compute_metrics", _boom)
    res = _run(tmp_path, candidate_path=str(path))
    assert res == {"success": False, "error": "functional eval failed: disk full"}


@pytest.mark.unit
def test_a_candidate_path_that_does_not_exist_is_refused(tmp_path):
    missing = tmp_path / "never_written.py"
    res = _run(tmp_path, candidate_path=str(missing))
    assert res == {
        "success": False,
        "error": f"candidate_path does not exist: {missing}",
    }


@pytest.mark.unit
def test_a_built_problem_reaches_the_metrics_with_its_frozen_spec(monkeypatch):
    """Regression: EngiBench problems carry no problem_id, so the context was
    built with none, found no spec, and beams2d's volume budget never reached
    the viol metric."""
    import engiopt.evaluation.context as ctx_mod

    monkeypatch.setattr(ctx_mod, "EvaluationContext", lambda **kw: kw)
    problem = fe._build_problem("beams2d", 1)

    ctx = fe._evaluation_context(problem, "gen", "ref", "conds", 10.0)

    assert ctx["problem_id"] == "beams2d"
    assert ctx["volume_condition"] == "volfrac"
