"""Getting a trained model out of W&B: download, load, and staging for evaluation.

A small fake replaces ``wandb.Api``: its artifacts exist only for the versions
a test gives it, their run's ``config`` takes each shape W&B hands back, and a
download writes the files a real checkpoint directory would hold. Nothing
reaches the network.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch as th
import wandb.apis.public

from src.tools import engiopt


class _Run:
    def __init__(self, config: Any) -> None:
        self.config = config
        self.name = "beams2d__cgan_cnn_2d__1__1700000000"


class _Artifact:
    def __init__(
        self, files: dict[str, bytes], run: Any, *, download_error=None
    ) -> None:
        self.files = files
        self.run = run
        self.download_error = download_error

    def logged_by(self):
        if isinstance(self.run, Exception):
            raise self.run
        return self.run

    def download(self, root=None):
        if self.download_error:
            raise self.download_error
        target = Path(root)
        target.mkdir(parents=True, exist_ok=True)
        for name, data in self.files.items():
            (target / name).write_bytes(data)
        return str(target)


class _Api:
    """Serves artifacts by their full path; anything else is 'not found'."""

    def __init__(self, artifacts: dict[str, Any]) -> None:
        self.artifacts = artifacts
        self.requested: list[str] = []

    def artifact(self, path, type=None):
        self.requested.append(path)
        if isinstance(self.artifacts.get(path), Exception):
            raise self.artifacts[path]
        if path not in self.artifacts:
            raise ValueError(f"artifact {path} not found")
        return self.artifacts[path]


def _install(monkeypatch, artifacts):
    api = _Api(artifacts)
    monkeypatch.setattr(wandb.apis.public, "Api", lambda: api)
    monkeypatch.setattr(wandb, "Api", lambda: api)
    return api


def _artifact_path(version, project="engiopt"):
    name = engiopt._get_artifact_info("beams2d", "cgan_cnn_2d", "generator")[
        "artifact_name"
    ]
    return f"{project}/{name}:{version}"


def _download(tmp_path, seed=1):
    return engiopt._download_from_wandb(
        problem_id="beams2d",
        algorithm="cgan_cnn_2d",
        seed=seed,
        model_type="generator",
        wandb_project="engiopt",
        download_dir=str(tmp_path / "dl"),
    )


_CKPT = {"generator.pth": b"weights"}


# --- _download_from_wandb ---------------------------------------------------------


@pytest.mark.unit
def test_the_seed_alias_is_downloaded_with_its_json_config(tmp_path, monkeypatch):
    """W&B can hand config back as a JSON string of {"value": ...} wrappers."""
    raw = json.dumps(
        {"latent_dim": {"value": 32}, "seed": {"value": 1}, "_wandb": {"x": 1}}
    )
    _install(monkeypatch, {_artifact_path("seed_1"): _Artifact(_CKPT, _Run(raw))})

    result = _download(tmp_path)

    assert result["success"], result.get("error")
    assert result["run_config"] == {
        "latent_dim": 32,
        "seed": 1,
    }  # unwrapped, _wandb dropped
    assert Path(result["checkpoint_path"]).read_bytes() == b"weights"
    assert Path(result["download_path"]) == tmp_path / "dl"
    assert "SEED MISMATCH" not in result["message"]


@pytest.mark.unit
def test_a_missing_seed_alias_falls_back_to_its_version_and_flags_the_seed(
    tmp_path, monkeypatch
):
    api = _install(
        monkeypatch, {_artifact_path("v3"): _Artifact(_CKPT, _Run({"seed": 7}))}
    )

    result = _download(tmp_path, seed=3)

    assert result["success"]
    assert api.requested == [_artifact_path("seed_3"), _artifact_path("v3")]
    assert "SEED MISMATCH DETECTED" in result["message"]
    assert "- Actual: seed 7" in result["message"]


@pytest.mark.unit
def test_with_neither_it_takes_latest(tmp_path, monkeypatch):
    api = _install(monkeypatch, {_artifact_path("latest"): _Artifact(_CKPT, _Run({}))})

    result = _download(tmp_path, seed=9)

    assert result["success"]
    assert api.requested[-1] == _artifact_path("latest")
    assert result["artifact_path"].endswith(":latest")
    assert result["requested_version"] == "seed_9"
    assert result["artifact_version"] == "latest"
    assert result["version_fallback"] is True
    assert (
        "`seed_9` does not exist in this project; `latest` was downloaded"
        in (result["message"])
    )


@pytest.mark.unit
def test_the_requested_seed_is_not_reported_as_a_fallback(tmp_path, monkeypatch):
    _install(monkeypatch, {_artifact_path("seed_1"): _Artifact(_CKPT, _Run({}))})

    result = _download(tmp_path)

    assert result["version_fallback"] is False
    assert result["artifact_version"] == result["requested_version"] == "seed_1"
    assert "was downloaded instead" not in result["message"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "error",
    [
        ConnectionError("connection reset by peer"),
        wandb.errors.CommError("HTTP 500: internal server error"),
        wandb.errors.AuthenticationError("API key rejected"),
        ValueError("Could not determine entity."),
    ],
    ids=["network", "server", "login", "other-value-error"],
)
def test_a_failed_lookup_is_an_error_not_a_reason_to_take_another_model(
    tmp_path, monkeypatch, error
):
    """Only "not found" moves on. `latest` exists here and must stay untouched."""
    api = _install(
        monkeypatch,
        {
            _artifact_path("seed_3"): error,
            _artifact_path("v3"): _Artifact(_CKPT, _Run({"seed": 7})),
            _artifact_path("latest"): _Artifact(_CKPT, _Run({"seed": 8})),
        },
    )

    result = _download(tmp_path, seed=3)

    assert result["success"] is False
    assert str(error) in result["error"]
    assert api.requested == [_artifact_path("seed_3")]
    assert not (tmp_path / "dl").exists()


@pytest.mark.unit
def test_an_older_wandb_says_not_found_with_a_comm_error(tmp_path, monkeypatch):
    api = _install(
        monkeypatch,
        {
            _artifact_path("seed_3"): wandb.errors.CommError("artifact not found"),
            _artifact_path("v3"): _Artifact(_CKPT, _Run({"seed": 3})),
        },
    )

    result = _download(tmp_path, seed=3)

    assert result["success"]
    assert api.requested == [_artifact_path("seed_3"), _artifact_path("v3")]
    assert result["version_fallback"] is True


@pytest.mark.unit
@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ([("latent_dim", 8)], {"latent_dim": 8}),  # no .items(), but dict() can read it
        (5, {}),  # cannot be read as a mapping at all
    ],
    ids=["pairs", "unreadable"],
)
def test_other_config_shapes_are_read_or_dropped(
    tmp_path, monkeypatch, config, expected
):
    _install(monkeypatch, {_artifact_path("seed_1"): _Artifact(_CKPT, _Run(config))})
    assert _download(tmp_path)["run_config"] == expected


@pytest.mark.unit
def test_an_unreachable_run_still_downloads_the_checkpoint(tmp_path, monkeypatch):
    run = ConnectionError("run deleted")
    _install(monkeypatch, {_artifact_path("seed_1"): _Artifact(_CKPT, run)})

    result = _download(tmp_path)
    assert result["success"] and result["run_config"] == {}
    # Without the config, later tools assume default hyperparameters, so the
    # result has to say that it is missing, and why.
    assert result["run_config_error"] == "run deleted"
    assert "configuration could not be read (run deleted)" in result["message"]


@pytest.mark.unit
def test_a_readable_run_reports_no_config_error(tmp_path, monkeypatch):
    run = _Run({"latent_dim": 8})
    _install(monkeypatch, {_artifact_path("seed_1"): _Artifact(_CKPT, run)})

    result = _download(tmp_path)
    assert result["run_config"] == {"latent_dim": 8}
    assert result["run_config_error"] is None
    assert "could not be read" not in result["message"]


@pytest.mark.unit
def test_an_artifact_without_the_checkpoint_file_is_reported(tmp_path, monkeypatch):
    other = {"discriminator.pth": b"x"}
    _install(monkeypatch, {_artifact_path("seed_1"): _Artifact(other, _Run({}))})

    result = _download(tmp_path)
    assert not result["success"]
    assert result["error"].startswith("Checkpoint file not found at ")


@pytest.mark.unit
def test_no_artifact_at_all_is_reported(tmp_path, monkeypatch):
    _install(monkeypatch, {})

    result = _download(tmp_path)
    assert result["error"].startswith("Failed to download model from WandB:")


@pytest.mark.unit
def test_a_wandb_without_its_api_is_reported(tmp_path, monkeypatch):
    monkeypatch.delattr(wandb.apis.public, "Api")
    assert _download(tmp_path)["error"].startswith("Failed to import wandb Api:")


# --- load_wandb_model -----------------------------------------------------------------


def _load(path, **kwargs):
    args = {"checkpoint_path": str(path), "device": "cpu", **kwargs}
    return engiopt.load_wandb_model.invoke(args)


@pytest.mark.unit
def test_a_checkpoint_loads_with_the_runs_latent_size(tmp_path):
    path = tmp_path / "generator.pth"
    th.save({"generator": {}, "optimizer": {}}, path)

    result = _load(path, model_type="generator", run_config={"latent_dim": 16})

    assert result["success"]
    assert result["model_info"]["latent_dim"] == 16
    assert result["model_info"]["checkpoint_keys"] == ["generator", "optimizer"]


@pytest.mark.unit
def test_without_a_run_config_the_default_latent_size_is_assumed(tmp_path):
    path = tmp_path / "generator.pth"
    th.save({"generator": {}}, path)
    assert _load(path)["model_info"]["latent_dim"] == 32


@pytest.mark.unit
def test_load_refuses_an_unknown_device_and_an_unreadable_file(tmp_path):
    path = tmp_path / "generator.pth"
    th.save({"generator": {}}, path)
    assert not _load(path, device="tpu")["success"]

    path.write_bytes(b"not torch")
    assert _load(path)["error"].startswith("Failed to load model checkpoint:")


# --- _stage_local_model_package -------------------------------------------------------


def _stage(**kwargs):
    args = {
        "problem_id": "beams2d",
        "algorithm": "cgan_cnn_2d",
        "seed": 2,
        "wandb_entity": "lab",
        "wandb_project": "engiopt",
    }
    args.update(kwargs)
    return engiopt._stage_local_model_package(**args)


def _staged_path(entity="lab"):
    from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST

    contract = ALGORITHM_MANIFEST["cgan_cnn_2d"]
    name = contract.artifact_name("beams2d", contract.primary_model_type)
    prefix = f"{entity}/engiopt" if entity else "engiopt"
    return f"{prefix}/{name}:seed_2"


@pytest.mark.unit
@pytest.mark.parametrize("entity", ["lab", None])
def test_staging_writes_the_files_and_the_run_config_engiopt_needs(monkeypatch, entity):
    config = {"latent_dim": 32, "generator_output_activation": "tanh"}
    artifact = _Artifact(_CKPT, _Run(config))
    _install(monkeypatch, {_staged_path(entity): artifact})

    package = _stage(wandb_entity=entity)
    try:
        assert (package / "generator.pth").read_bytes() == b"weights"
        assert json.loads((package / "run_config.json").read_text()) == config
    finally:
        engiopt._discard_staged(package, None)
    assert not package.exists()


@pytest.mark.unit
def test_staging_an_algorithm_without_a_contract_is_refused():
    with pytest.raises(RuntimeError, match="No algorithm contract for 'mystery_gan'"):
        _stage(algorithm="mystery_gan")


@pytest.mark.unit
def test_staging_needs_the_run_that_logged_the_artifact(monkeypatch):
    _install(monkeypatch, {_staged_path(): _Artifact(_CKPT, None)})
    with pytest.raises(RuntimeError, match="no originating run"):
        _stage()


@pytest.mark.unit
def test_a_failed_download_leaves_no_package_behind(monkeypatch, tmp_path):
    """Each package is a full checkpoint; a half-staged one would fill the host."""
    artifact = _Artifact(_CKPT, _Run({}), download_error=OSError("disk full"))
    _install(monkeypatch, {_staged_path(): artifact})
    import tempfile

    made: list[str] = []
    real_mkdtemp = tempfile.mkdtemp
    monkeypatch.setattr(
        tempfile,
        "mkdtemp",
        lambda **kw: made.append(real_mkdtemp(dir=tmp_path, **kw)) or made[-1],
    )

    with pytest.raises(OSError, match="disk full"):
        _stage()
    assert made and not Path(made[0]).exists()
