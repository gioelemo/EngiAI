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
# T6 v2 (PR3): conditioning router + sample() signature adapter
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_route_conditions_layouts():
    """Each declared layout reshapes raw (B, n_conds) to the model's expected shape."""
    raw = th.zeros(3, 4)  # (B=3, n_conds=4)
    assert tuple(fe._route_conditions(raw, "spatial_4d").shape) == (3, 4, 1, 1)
    assert tuple(fe._route_conditions(raw, "flat_2d").shape) == (3, 4)
    assert tuple(fe._route_conditions(raw, "seq_3d").shape) == (3, 1, 4)
    assert tuple(fe._route_conditions(raw, "none").shape) == (3, 4)  # unchanged


@pytest.mark.unit
def test_route_conditions_robust_to_spatial_input():
    """Routing keys off total element count, so a spatial (B, n, 1, 1) input routes the
    same as a flat (B, n) input -- v1's mock feeds 4d, real sampling feeds 2d."""
    spatial = th.zeros(3, 4, 1, 1)
    assert tuple(fe._route_conditions(spatial, "flat_2d").shape) == (3, 4)
    assert tuple(fe._route_conditions(spatial, "spatial_4d").shape) == (3, 4, 1, 1)


@pytest.mark.unit
def test_route_conditions_unknown_layout_raises():
    with pytest.raises(fe.FunctionalEvalError, match="conditioning_layout"):
        fe._route_conditions(th.zeros(2, 4), "spatial_9d")


@pytest.mark.unit
def test_bind_sample_args_binds_subset_and_reorder():
    """Binds by name, so a reordered subset of the harness values works."""

    def s(design_shape, model, conditions):  # noqa: ARG001  -- signature probe
        return None

    avail = fe._harness_bindings(
        "M", "C", n_samples=5, latent_dim=8, design_shape=(2, 2), device="cpu"
    )
    bound = fe._bind_sample_args(s, avail)
    assert bound == {"design_shape": (2, 2), "model": "M", "conditions": "C"}


@pytest.mark.unit
def test_bind_sample_args_conditions_tensor_alias():
    """Both the `conditions` and canonical `conditions_tensor` spellings bind."""

    def s(model, conditions_tensor):  # noqa: ARG001  -- signature probe
        return None

    bound = fe._bind_sample_args(
        s, {"model": "M", "conditions": "C", "conditions_tensor": "C"}
    )
    assert bound == {"model": "M", "conditions_tensor": "C"}


@pytest.mark.unit
def test_bind_sample_args_unbindable_param_raises():
    """A required param the harness has no value for fails loudly, not with a cryptic
    TypeError at call time."""

    def s(model, mystery):  # noqa: ARG001  -- signature probe
        return None

    with pytest.raises(fe.FunctionalEvalError, match="cannot bind"):
        fe._bind_sample_args(s, {"model": "M"})


@pytest.mark.unit
def test_bind_sample_args_default_param_tolerated():
    """An unknown param WITH a default is left to its default (not an error)."""

    def s(model, temperature=1.0):  # noqa: ARG001  -- signature probe
        return None

    assert fe._bind_sample_args(s, {"model": "M"}) == {"model": "M"}


@pytest.mark.unit
def test_bind_sample_args_varargs_skipped():
    """*args / **kwargs absorb nothing the harness must supply."""

    def s(model, *args, **kwargs):  # noqa: ARG001  -- signature probe
        return None

    assert fe._bind_sample_args(s, {"model": "M", "device": "cpu"}) == {"model": "M"}


@pytest.mark.unit
def test_bind_sample_args_positional_only_raises():
    """A positional-only param (via `/`) can't be keyword-bound; the adapter rejects it
    with a clear message instead of a cryptic TypeError at sampler(**bound) time."""

    def s(model, /, conditions):  # noqa: ARG001  -- signature probe
        return None

    with pytest.raises(fe.FunctionalEvalError, match="positional-only"):
        fe._bind_sample_args(s, {"model": "M", "conditions": "C"})


@pytest.mark.unit
def test_harness_bindings_keys_match_sample_bindings():
    """DRIFT GUARD: the eval-time bindable names must equal the set the parser
    validates declared sample_args against, or the two layers disagree."""
    from benchmarks.shared.agent_contract import SAMPLE_BINDINGS

    b = fe._harness_bindings(
        "m", "c", n_samples=1, latent_dim=1, design_shape=(1, 1), device="cpu"
    )
    assert set(b) == set(SAMPLE_BINDINGS)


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
