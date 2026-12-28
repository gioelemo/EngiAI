"""Sampling designs from a trained model: the ``ml_gan_inference`` tool.

The GAN path runs for real. Each test builds engiopt's own ``cgan_cnn_2d``
Generator, saves its checkpoint, and samples from it on CPU, so the
checkpoint-to-design pipeline is exercised end to end: config-driven latent
size, the conditioning-width check, post-processing, and the saved .npy and
.png files. The diffusion branch's model loading and denoising loop are
replaced at their two boundaries; the rest of that branch runs as is.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
import torch as th

from src.tools import engiopt
from src.tools.engiopt import sample_designs_from_model

_LATENT = 8  # deliberately not the tool's default of 32


def _problem(problem_id="beams2d"):
    problem = engiopt.PROBLEM_CLASSES[problem_id]()
    problem.problem_id = problem_id  # as the tool sets it
    return problem


def _checkpoint(
    tmp_path, *, n_conds=None, config=True, name="generator.pth", problem_id="beams2d"
):
    """A real cGAN checkpoint, as the training script saves it."""
    generator_class, error = engiopt._import_generator_class("cgan_cnn_2d")
    assert error is None
    assert generator_class is not None
    problem = _problem(problem_id)
    model = generator_class(
        latent_dim=_LATENT,
        n_conds=engiopt._model_n_conds(problem) if n_conds is None else n_conds,
        design_shape=problem.design_space.shape,
    )
    ckpt = {"generator": model.state_dict()}
    if config:
        ckpt["config"] = {"latent_dim": _LATENT, "n_epochs": 1}
    path = tmp_path / name
    th.save(ckpt, path)
    return path


def _sample(path, tmp_path, **kwargs):
    args = {
        "checkpoint_path": str(path),
        "problem_id": "beams2d",
        "algorithm": "cgan_cnn_2d",
        "n_samples": 2,
        "device": "cpu",
        "output_dir": str(tmp_path / "out"),
    }
    args.update(kwargs)
    return sample_designs_from_model.invoke(args)


# --- The GAN path, end to end ----------------------------------------------------


@pytest.mark.unit
def test_designs_are_sampled_saved_and_rendered(tmp_path):
    result = _sample(_checkpoint(tmp_path), tmp_path)

    assert result["success"], result.get("error")
    assert (result["n_samples"], result["device"]) == (2, "cpu")
    shape = _problem().design_space.shape
    for npy, png in zip(result["design_files"], result["render_files"], strict=True):
        design = np.load(npy)
        assert design.shape == shape
        assert design.min() >= 0.0 and design.max() <= 1.0  # clipped
        assert Path(png).is_file()
    assert "**Design 0:**" in result["message"] and "- Render:" in result["message"]


@pytest.mark.unit
def test_latent_size_comes_from_the_checkpoint_config(tmp_path):
    """Built at the default 32, the 8-wide checkpoint would not load."""
    result = _sample(_checkpoint(tmp_path), tmp_path, latent_dim=32)
    assert result["success"], result.get("error")


@pytest.mark.unit
def test_without_a_config_the_requested_latent_size_is_used(tmp_path):
    path = _checkpoint(tmp_path, config=False)

    assert _sample(path, tmp_path, latent_dim=_LATENT)["success"]
    failed = _sample(path, tmp_path, latent_dim=32)
    assert not failed["success"]
    assert failed["error"].startswith("Failed to generate designs:")


@pytest.mark.unit
def test_given_conditions_are_used_as_they_are(tmp_path):
    defaults = dataclasses.asdict(_problem().conditions)
    keys = _problem().conditions_keys
    conditions = [{k: defaults[k] for k in keys}]

    result = _sample(
        _checkpoint(tmp_path), tmp_path, n_samples=1, conditions=conditions
    )

    assert result["success"], result.get("error")
    assert result["conditions_used"] == conditions
    assert len(result["design_files"]) == 1  # a single design keeps its batch axis


@pytest.mark.unit
def test_default_conditions_vary_within_their_valid_ranges(tmp_path):
    result = _sample(_checkpoint(tmp_path), tmp_path, n_samples=3)

    assert result["success"], result.get("error")
    used = result["conditions_used"]
    assert len(used) == 3
    for cond in used:
        if "volfrac" in cond:
            assert 0.1 <= cond["volfrac"] <= 0.8
        if "rmin" in cond:
            assert 0.5 <= cond["rmin"] <= 5.0
        if "forcedist" in cond:
            assert 0.0 <= cond["forcedist"] <= 1.0


@pytest.mark.unit
def test_a_checkpoint_conditioned_on_other_inputs_is_explained(tmp_path):
    """The strict load would fail with a bare shape error; say what is wrong instead."""
    n_conds = engiopt._model_n_conds(_problem())
    result = _sample(_checkpoint(tmp_path, n_conds=n_conds + 2), tmp_path)

    assert not result["success"]
    assert str(n_conds + 2) in result["error"] and str(n_conds) in result["error"]


@pytest.mark.unit
def test_an_unreadable_checkpoint_is_reported(tmp_path):
    bad = tmp_path / "generator.pth"
    bad.write_bytes(b"not a torch file")

    result = _sample(bad, tmp_path)
    assert not result["success"]
    assert result["error"].startswith("Failed to generate designs:")


@pytest.mark.unit
def test_an_unknown_device_is_refused_before_anything_loads(tmp_path):
    result = _sample(tmp_path / "unused.pth", tmp_path, device="tpu")
    assert not result["success"]


# --- The diffusion branch ----------------------------------------------------------


@pytest.mark.unit
def test_the_diffusion_branch_denoises_and_saves(tmp_path, monkeypatch):
    shape = _problem().design_space.shape
    seen = {}

    def _load(path, device, _problem):
        seen["load"] = (path, device)
        return "model", "sampler", 5, None

    def _denoise(_model, _sampler, config):
        seen["config"] = config
        return th.full((config["n_samples"], 1, *shape), 0.5)

    monkeypatch.setattr(engiopt, "_load_diffusion_model", _load)
    monkeypatch.setattr(engiopt, "_generate_designs_diffusion", _denoise)
    ckpt = tmp_path / "model.pth"
    ckpt.write_bytes(b"x")

    result = _sample(ckpt, tmp_path, algorithm="diffusion_2d_cond")

    assert result["success"], result.get("error")
    assert seen["load"] == (str(ckpt), "cpu")
    assert seen["config"]["num_timesteps"] == 5
    assert seen["config"]["conditions_tensor"].shape[:2] == (2, 1)
    assert np.load(result["design_files"][0]).shape == shape


@pytest.mark.unit
def test_a_diffusion_model_that_will_not_load_returns_its_error(tmp_path, monkeypatch):
    error = {"success": False, "error": "no UNet weights"}
    monkeypatch.setattr(
        engiopt, "_load_diffusion_model", lambda *_a: (None, None, 0, error)
    )
    ckpt = tmp_path / "model.pth"
    ckpt.write_bytes(b"x")

    assert _sample(ckpt, tmp_path, algorithm="diffusion_2d_cond") == error


# --- Conditioning width for problems without a registered contract ------------------


@dataclasses.dataclass
class _Conditions:
    volfrac: float = 0.3
    rmin: float = 2.0
    nelx: int = 100


@pytest.mark.unit
def test_n_conds_counts_only_the_conditions_the_dataset_has():
    """Solver settings declared as conditions are not model inputs."""
    problem = SimpleNamespace(
        problem_id="unregistered2d",
        conditions=_Conditions(),
        conditions_keys=["volfrac", "rmin", "nelx"],
        dataset={
            "train": SimpleNamespace(column_names=["volfrac", "rmin", "optimal_design"])
        },
    )
    assert engiopt._model_n_conds(problem) == 2


@pytest.mark.unit
def test_n_conds_falls_back_to_every_condition_without_a_dataset(caplog):
    class _NoDataset:
        problem_id = "unregistered2d"
        conditions = _Conditions()
        conditions_keys = ("volfrac", "rmin", "nelx")

        @property
        def dataset(self):
            raise ConnectionError("offline")

    with caplog.at_level(logging.WARNING, logger="src.tools.engiopt"):
        assert engiopt._model_n_conds(_NoDataset()) == 3
    # A guess, so it is said: the count is wrong for a problem whose declared
    # conditions include solver settings.
    (record,) = caplog.records
    assert "assuming all 3 declared ones are model inputs" in record.getMessage()
    assert record.exc_info is not None

    caplog.clear()
    plain = SimpleNamespace(problem_id="unregistered2d", conditions=_Conditions())
    assert engiopt._model_n_conds(plain) == 3
    assert not caplog.records


# --- A design is never drawn under conditions it was not generated for ---------------


class _Renders:
    """A problem that draws a blank figure and records the conditions it had."""

    drawn: ClassVar[list] = []

    def __init__(self, seed=0, config=None):
        if config and config.get("volfrac", 0) > 1:
            raise ValueError("volfrac must be at most 1")
        self.config = config

    def render(self, design):
        import matplotlib.pyplot as plt

        type(self).drawn.append(self.config)
        return plt.figure()


@pytest.mark.unit
def test_a_design_whose_conditions_cannot_be_applied_is_not_rendered(
    tmp_path, monkeypatch
):
    _Renders.drawn = []
    monkeypatch.setattr(engiopt, "PROBLEM_CLASSES", {"beams2d": _Renders})
    designs = np.zeros((2, 4, 4))
    conditions = [{"volfrac": 0.3}, {"volfrac": 7.0}]

    design_files, render_files = engiopt._save_designs(
        designs, 2, tmp_path, _Renders(), "beams2d", conditions
    )

    # Both designs are saved; only the first has a picture.
    assert len(design_files) == 2
    assert Path(render_files[0]).is_file()
    assert render_files[1] == (
        "ERROR: Not rendered, its conditions could not be applied: "
        "volfrac must be at most 1"
    )
    # The default-condition problem was never used to draw the second one.
    assert _Renders.drawn == [{"volfrac": 0.3}]


# --- Regression: the conditioning width comes from the registered contract -----------


@pytest.mark.unit
def test_photonics_samples_without_reaching_the_dataset(tmp_path, monkeypatch):
    """EngiBench problems carry no problem_id, so the contract lookup in
    _model_n_conds always missed: it loaded the dataset, and offline counted
    every declared condition -- 6 for photonics2d v1, whose models take 3 --
    and refused a correct checkpoint as a conditioning mismatch."""
    problem = _problem("photonics2d")
    assert len(dataclasses.fields(problem.conditions)) != engiopt._model_n_conds(
        problem
    )

    def _offline(_self):
        raise ConnectionError("no network")

    monkeypatch.setattr(type(problem), "dataset", property(_offline))
    ckpt = _checkpoint(tmp_path, problem_id="photonics2d")

    result = _sample(ckpt, tmp_path, problem_id="photonics2d", n_samples=1)

    assert result["success"], result.get("error")


@pytest.mark.unit
def test_photonics_default_conditions_are_only_the_models_inputs(tmp_path):
    """Its solver settings are declared conditions too, and a 6-wide tensor
    broke a 3-wide model even when the width was right."""
    ckpt = _checkpoint(tmp_path, problem_id="photonics2d")
    result = _sample(ckpt, tmp_path, problem_id="photonics2d", n_samples=1)

    assert result["success"], result.get("error")
    assert list(result["conditions_used"][0]) == ["lambda1", "lambda2", "blur_radius"]


@pytest.mark.unit
def test_extra_condition_keys_are_ignored_by_the_model(tmp_path):
    defaults = dataclasses.asdict(_problem().conditions)
    keys = engiopt._model_condition_keys(_problem())
    condition = {k: defaults[k] for k in keys} | {"nelx": 100}

    result = _sample(
        _checkpoint(tmp_path), tmp_path, n_samples=1, conditions=[condition]
    )
    assert result["success"], result.get("error")


@pytest.mark.unit
def test_a_condition_missing_a_model_input_is_explained(tmp_path):
    result = _sample(
        _checkpoint(tmp_path), tmp_path, n_samples=1, conditions=[{"volfrac": 0.3}]
    )

    assert not result["success"]
    assert result["error"].startswith("conditions are missing ")
    assert "is conditioned on: volfrac," in result["error"]


# --- The diffusion path, end to end ------------------------------------------------


def _diffusion_checkpoint(tmp_path, *, n_conds=None, schedule="cosine"):
    """A real diffusion_2d_cond checkpoint, two timesteps and one layer per block.

    The architecture below is _load_diffusion_model's own; it is repeated here
    on purpose, so a change to it fails this test instead of every checkpoint.
    """
    from diffusers import (
        UNet2DConditionModel,  # pyright: ignore[reportPrivateImportUsage]
    )

    problem = _problem()
    model = UNet2DConditionModel(
        sample_size=problem.design_space.shape,
        in_channels=1,
        out_channels=1,
        cross_attention_dim=64,
        block_out_channels=(32, 64, 128, 256),
        down_block_types=(
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "DownBlock2D",
        ),
        up_block_types=(
            "UpBlock2D",
            "CrossAttnUpBlock2D",
            "CrossAttnUpBlock2D",
            "CrossAttnUpBlock2D",
        ),
        layers_per_block=1,
        transformer_layers_per_block=1,
        encoder_hid_dim=engiopt._model_n_conds(problem) if n_conds is None else n_conds,
        only_cross_attention=True,
    )
    path = tmp_path / "model.pth"
    th.save(
        {
            "model": model.state_dict(),
            "config": {
                "layers_per_block": 1,
                "num_timesteps": 2,
                "noise_schedule": schedule,
            },
        },
        path,
    )
    return path


@pytest.mark.unit
@pytest.mark.parametrize("schedule", ["cosine", "exp", "linear"])
def test_designs_are_denoised_from_a_real_diffusion_model(tmp_path, schedule):
    ckpt = _diffusion_checkpoint(tmp_path, schedule=schedule)

    result = _sample(ckpt, tmp_path, algorithm="diffusion_2d_cond", n_samples=1)

    assert result["success"], result.get("error")
    design = np.load(result["design_files"][0])
    assert design.shape == _problem().design_space.shape
    assert design.min() >= 0.0 and design.max() <= 1.0


@pytest.mark.unit
def test_a_diffusion_checkpoint_conditioned_on_other_inputs_is_explained(tmp_path):
    n_conds = engiopt._model_n_conds(_problem())
    ckpt = _diffusion_checkpoint(tmp_path, n_conds=n_conds + 1)

    model, sampler, steps, error = engiopt._load_diffusion_model(
        str(ckpt), "cpu", _problem()
    )

    assert (model, sampler, steps) == (None, None, 0)
    assert error is not None
    assert str(n_conds + 1) in error["error"] and str(n_conds) in error["error"]


@pytest.mark.unit
def test_an_unreadable_diffusion_checkpoint_is_reported(tmp_path):
    bad = tmp_path / "model.pth"
    bad.write_bytes(b"not a torch file")

    _, _, _, error = engiopt._load_diffusion_model(str(bad), "cpu", _problem())
    assert error is not None
    assert error["error"].startswith("Failed to load diffusion model:")


@pytest.mark.unit
def test_diffusion_without_its_libraries_says_what_to_install(tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "diffusers", None)  # makes the import fail

    _, _, _, error = engiopt._load_diffusion_model(
        str(tmp_path / "x"), "cpu", _problem()
    )
    assert error is not None
    assert "pip install diffusers engiopt" in error["error"]
