"""
Tests for engiopt tools.

These tests focus on the WandB model download and management functionality.
Most tests are unit tests that don't require actual WandB authentication or model files.
"""

import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from src.tools.engiopt import (
    SUPPORTED_ALGORITHMS,
    SUPPORTED_PROBLEMS,
    HPCContext,
    HPCInputs,
    TrainingConfig,
    _api_status_message,
    _build_slurm_script,
    _check_algorithm_recommendations,
    _check_contextual_recommendations,
    _check_general_recommendations,
    _check_hard_limits,
    _checkpoint_n_conds,
    _conditioning_mismatch_error,
    _download_from_wandb,
    _find_or_download_model,
    _get_artifact_info,
    _import_generator_class,
    _parse_hpc_inputs,
    _reference_template,
    _resolve_inference_device,
    _resolve_slurm_config,
    _validate_download_inputs,
    _validate_hpc_resources,
    _validate_sampling_inputs,
    download_wandb_model,
    generate_training_command,
    list_available_algorithms,
    load_wandb_model,
)

# ============================================================================
# UNIT TESTS - Fast tests without external dependencies
# ============================================================================


@pytest.mark.unit
def test_supported_algorithms_structure():
    """Test that SUPPORTED_ALGORITHMS has correct structure."""
    assert isinstance(SUPPORTED_ALGORITHMS, dict)
    assert len(SUPPORTED_ALGORITHMS) > 0

    # Check each algorithm has required fields
    for algo_info in SUPPORTED_ALGORITHMS.values():
        assert "class" in algo_info
        assert "dimensions" in algo_info
        assert "conditional" in algo_info
        assert "model" in algo_info
        assert "model_types" in algo_info
        assert isinstance(algo_info["model_types"], list)


@pytest.mark.unit
def test_supported_algorithms_contains_expected():
    """Test that expected algorithms are present."""
    assert "cgan_cnn_2d" in SUPPORTED_ALGORITHMS
    assert "diffusion_2d_cond" in SUPPORTED_ALGORITHMS


@pytest.mark.unit
def test_hpc_inputs_dataclass():
    """Test HPCInputs dataclass instantiation."""
    inputs = HPCInputs(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=200,
        slurm_gpus="1",
        slurm_time="24:00:00",
        slurm_cpus_per_task="8",
        slurm_mem_per_cpu="2G",
    )

    assert inputs.algorithm == "cgan_cnn_2d"
    assert inputs.problem_id == "beams2d"
    assert inputs.epochs == 200
    assert inputs.slurm_gpus == "1"


@pytest.mark.unit
def test_hpc_context_dataclass():
    """Test HPCContext dataclass instantiation."""
    context = HPCContext(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=200,
        gpu_count=1,
        total_hours=24.0,
        cpu_count=8,
        mem_value=2.0,
    )

    assert context.algorithm == "cgan_cnn_2d"
    assert context.gpu_count == 1
    assert context.total_hours == 24.0


@pytest.mark.unit
def test_training_config_defaults():
    """Test TrainingConfig dataclass default values."""
    config = TrainingConfig()

    assert config.algorithm == "cgan_cnn_2d"
    assert config.epochs == 200
    assert config.seed == 1
    assert config.wandb_entity is None
    assert config.problem_id == "beams2d"
    assert config.gpus is None
    assert config.time_hours is None


@pytest.mark.unit
def test_training_config_custom_values():
    """Test TrainingConfig with custom values."""
    config = TrainingConfig(
        algorithm="diffusion_2d_cond",
        epochs=100,
        seed=42,
        wandb_entity="test-entity",
        gpus=2,
        time_hours=48.0,
    )

    assert config.algorithm == "diffusion_2d_cond"
    assert config.epochs == 100
    assert config.seed == 42
    assert config.wandb_entity == "test-entity"
    assert config.gpus == 2
    assert config.time_hours == 48.0


@pytest.mark.unit
def test_get_artifact_info_cgan():
    """Test artifact info for cGAN models."""
    # Generator
    result = _get_artifact_info("beams2d", "cgan_cnn_2d", "generator")
    assert result["artifact_name"] == "beams2d_cgan_cnn_2d_generator"
    assert result["checkpoint_filename"] == "generator.pth"

    # Discriminator
    result = _get_artifact_info("beams2d", "cgan_cnn_2d", "discriminator")
    assert result["artifact_name"] == "beams2d_cgan_cnn_2d_discriminator"
    assert result["checkpoint_filename"] == "discriminator.pth"


@pytest.mark.unit
def test_get_artifact_info_diffusion():
    """Test artifact info for diffusion models."""
    # Diffusion always uses "model" nomenclature
    result = _get_artifact_info("beams2d", "diffusion_2d_cond", "generator")
    assert result["artifact_name"] == "beams2d_diffusion_2d_cond_model"
    assert result["checkpoint_filename"] == "model.pth"

    # Same for any model_type with diffusion
    result = _get_artifact_info("beams2d", "diffusion_2d_cond", "discriminator")
    assert result["artifact_name"] == "beams2d_diffusion_2d_cond_model"
    assert result["checkpoint_filename"] == "model.pth"


@pytest.mark.unit
def test_validate_download_inputs_wandb_disabled(monkeypatch):
    """Test validation when WandB is disabled."""
    monkeypatch.setenv("USE_WANDB", "False")

    result = _validate_download_inputs("beams2d", "cgan_cnn_2d")

    assert result is not None
    assert result["success"] is False
    assert "not enabled" in result["error"].lower()


@pytest.mark.unit
def test_validate_download_inputs_unsupported_algorithm(monkeypatch):
    """Test validation with unsupported algorithm."""
    monkeypatch.setenv("USE_WANDB", "True")

    result = _validate_download_inputs("beams2d", "invalid_algorithm")

    assert result is not None
    assert result["success"] is False
    assert "unsupported algorithm" in result["error"].lower()


@pytest.mark.unit
def test_validate_download_inputs_unsupported_problem(monkeypatch):
    """Test validation with unsupported problem."""
    monkeypatch.setenv("USE_WANDB", "True")

    result = _validate_download_inputs("invalid_problem", "cgan_cnn_2d")

    assert result is not None
    assert result["success"] is False
    assert "unsupported problem_id" in result["error"].lower()


@pytest.mark.unit
def test_validate_download_inputs_success(monkeypatch):
    """Test validation with valid inputs."""
    monkeypatch.setenv("USE_WANDB", "True")

    result = _validate_download_inputs("beams2d", "cgan_cnn_2d")

    assert result is None  # None means validation passed


@pytest.mark.unit
def test_list_available_algorithms():
    """Test listing available algorithms."""
    result = list_available_algorithms.invoke({})

    assert "algorithms" in result
    assert "details" in result
    assert "message" in result

    assert isinstance(result["algorithms"], list)
    assert isinstance(result["details"], dict)

    # Check we have the expected algorithms
    assert "cgan_cnn_2d" in result["algorithms"]
    assert "diffusion_2d_cond" in result["algorithms"]

    # Check details match SUPPORTED_ALGORITHMS
    assert result["details"] == SUPPORTED_ALGORITHMS


@pytest.mark.unit
def test_download_wandb_model_wandb_disabled(monkeypatch):
    """Test download when WandB is disabled."""
    monkeypatch.setenv("USE_WANDB", "False")

    result = download_wandb_model.invoke(
        {"problem_id": "beams2d", "algorithm": "cgan_cnn_2d"}
    )

    assert result["success"] is False
    assert "not enabled" in result["error"].lower()


@pytest.mark.unit
def test_download_wandb_model_invalid_algorithm(monkeypatch):
    """Test download with invalid algorithm."""
    monkeypatch.setenv("USE_WANDB", "True")

    result = download_wandb_model.invoke(
        {"problem_id": "beams2d", "algorithm": "invalid_algo"}
    )

    assert result["success"] is False
    assert "unsupported algorithm" in result["error"].lower()


@pytest.mark.unit
def test_algorithm_properties_cgan():
    """Test properties of cGAN algorithm."""
    algo = SUPPORTED_ALGORITHMS["cgan_cnn_2d"]

    assert algo["class"] == "Inverse Design"
    assert algo["dimensions"] == "2D"
    assert algo["conditional"] is True
    assert "GAN" in algo["model"]
    assert "generator" in algo["model_types"]
    assert "discriminator" in algo["model_types"]


@pytest.mark.unit
def test_algorithm_properties_diffusion():
    """Test properties of diffusion algorithm."""
    algo = SUPPORTED_ALGORITHMS["diffusion_2d_cond"]

    assert algo["class"] == "Inverse Design"
    assert algo["dimensions"] == "2D"
    assert algo["conditional"] is True
    assert "Diffusion" in algo["model"]
    assert "model" in algo["model_types"]


@pytest.mark.unit
def test_artifact_naming_consistency():
    """Test that artifact naming is consistent across model types."""
    # For same algorithm and problem, artifact name should be consistent
    gen_info = _get_artifact_info("beams2d", "cgan_cnn_2d", "generator")
    disc_info = _get_artifact_info("beams2d", "cgan_cnn_2d", "discriminator")

    # Should have same prefix but different suffix
    assert gen_info["artifact_name"].startswith("beams2d_cgan_cnn_2d")
    assert disc_info["artifact_name"].startswith("beams2d_cgan_cnn_2d")
    assert gen_info["artifact_name"] != disc_info["artifact_name"]


@pytest.mark.unit
def test_checkpoint_filename_extensions():
    """Test that checkpoint filenames have .pth extension."""
    for algo in SUPPORTED_ALGORITHMS:
        for model_type in ["generator", "discriminator"]:
            info = _get_artifact_info("beams2d", algo, model_type)
            assert info["checkpoint_filename"].endswith(".pth")


@pytest.mark.unit
def test_download_wandb_model_default_parameters(monkeypatch):
    """Test that download_wandb_model has sensible defaults."""
    monkeypatch.setenv("USE_WANDB", "False")  # To avoid actual download

    # Call with minimal parameters
    result = download_wandb_model.invoke({})

    # Should fail due to disabled WandB, but parameters were accepted
    assert result["success"] is False
    assert "error" in result


@pytest.mark.unit
def test_training_config_problem_id_literal():
    """Test that problem_id is restricted to valid values."""
    config = TrainingConfig(problem_id="beams2d")
    assert config.problem_id == "beams2d"

    # Type hints should restrict to "beams2d" only
    # (runtime check would require Pydantic or similar)


# ============================================================================
# INTEGRATION TESTS - Require mocking WandB
# ============================================================================


@pytest.mark.unit
def test_download_from_wandb_success(monkeypatch, tmp_path):
    """Test successful download from WandB with mocked API."""
    monkeypatch.setenv("USE_WANDB", "True")

    # Setup mocks
    mock_api = Mock()
    mock_artifact = Mock()
    mock_run = Mock()

    # Mock artifact download
    checkpoint_path = tmp_path / "generator.pth"
    checkpoint_path.touch()
    mock_artifact.download.return_value = str(tmp_path)

    # Mock run config
    mock_run.config = {"epochs": 200, "batch_size": 32}
    mock_artifact.logged_by.return_value = mock_run

    mock_api.artifact.return_value = mock_artifact

    # Mock wandb module with nested structure for wandb.apis.public
    mock_wandb_apis = Mock()
    mock_wandb_apis_public = Mock()
    mock_wandb_apis_public.Api = Mock(return_value=mock_api)
    mock_wandb_apis.public = mock_wandb_apis_public

    mock_wandb = Mock()
    mock_wandb.apis = mock_wandb_apis

    # Patch wandb import
    with patch.dict(
        "sys.modules",
        {
            "wandb": mock_wandb,
            "wandb.apis": mock_wandb_apis,
            "wandb.apis.public": mock_wandb_apis_public,
        },
    ):
        result = _download_from_wandb(
            problem_id="beams2d",
            algorithm="cgan_cnn_2d",
            seed=1,
            model_type="generator",
            wandb_project="test/project",
            download_dir=None,
        )

    assert result["success"] is True
    assert "checkpoint_path" in result
    assert result["model_type"] == "generator"
    assert "run_config" in result


@pytest.mark.unit
def test_download_from_wandb_checkpoint_not_found(monkeypatch, tmp_path):
    """Test download when checkpoint file is missing."""
    monkeypatch.setenv("USE_WANDB", "True")

    # Setup mocks - artifact downloads but checkpoint doesn't exist
    mock_api = Mock()
    mock_artifact = Mock()
    mock_artifact.download.return_value = str(tmp_path)  # Returns dir without file

    mock_api.artifact.return_value = mock_artifact

    # Mock wandb module with nested structure for wandb.apis.public
    mock_wandb_apis = Mock()
    mock_wandb_apis_public = Mock()
    mock_wandb_apis_public.Api = Mock(return_value=mock_api)
    mock_wandb_apis.public = mock_wandb_apis_public

    mock_wandb = Mock()
    mock_wandb.apis = mock_wandb_apis

    # Patch wandb import
    with patch.dict(
        "sys.modules",
        {
            "wandb": mock_wandb,
            "wandb.apis": mock_wandb_apis,
            "wandb.apis.public": mock_wandb_apis_public,
        },
    ):
        result = _download_from_wandb(
            problem_id="beams2d",
            algorithm="cgan_cnn_2d",
            seed=1,
            model_type="generator",
            wandb_project="test/project",
            download_dir=None,
        )

    assert result["success"] is False
    assert "not found" in result["error"].lower()


@pytest.mark.unit
def test_download_from_wandb_api_error(monkeypatch):
    """Test download when WandB API raises an error."""
    monkeypatch.setenv("USE_WANDB", "True")

    # Setup mocks to raise an exception
    mock_api = Mock()
    mock_api.artifact.side_effect = RuntimeError("WandB API error")

    # Mock wandb module with nested structure for wandb.apis.public
    mock_wandb_apis = Mock()
    mock_wandb_apis_public = Mock()
    mock_wandb_apis_public.Api = Mock(return_value=mock_api)
    mock_wandb_apis.public = mock_wandb_apis_public

    mock_wandb = Mock()
    mock_wandb.apis = mock_wandb_apis

    # Patch wandb import
    with patch.dict(
        "sys.modules",
        {
            "wandb": mock_wandb,
            "wandb.apis": mock_wandb_apis,
            "wandb.apis.public": mock_wandb_apis_public,
        },
    ):
        result = _download_from_wandb(
            problem_id="beams2d",
            algorithm="cgan_cnn_2d",
            seed=1,
            model_type="generator",
            wandb_project="test/project",
            download_dir=None,
        )

    assert result["success"] is False
    assert "failed" in result["error"].lower()


@pytest.mark.unit
def test_download_wandb_model_multi_project_fallback(monkeypatch, tmp_path):
    """Test download fallback to multiple projects."""
    monkeypatch.setenv("USE_WANDB", "True")

    # Personal project is now built from Settings page values; official is hardcoded.
    def fake_get_setting(key, default=""):
        return {
            "slurm_wandb_entity": "personal",
            "slurm_wandb_project": "project",
        }.get(key, default)

    monkeypatch.setattr("config.get_setting_from_db", fake_get_setting)

    # Setup mocks - first project fails, second succeeds
    mock_api = Mock()
    checkpoint_path = tmp_path / "generator.pth"
    checkpoint_path.touch()

    not_found_error = "Not found"

    def artifact_side_effect(path, type=None):  # noqa: ARG001
        if "personal" in path:
            raise RuntimeError(not_found_error)
        # Second project succeeds
        mock_artifact = Mock()
        mock_artifact.download.return_value = str(tmp_path)
        mock_artifact.logged_by.return_value = None
        return mock_artifact

    mock_api.artifact.side_effect = artifact_side_effect

    # Mock wandb module with nested structure for wandb.apis.public
    mock_wandb_apis = Mock()
    mock_wandb_apis_public = Mock()
    mock_wandb_apis_public.Api = Mock(return_value=mock_api)
    mock_wandb_apis.public = mock_wandb_apis_public

    mock_wandb = Mock()
    mock_wandb.apis = mock_wandb_apis

    # Patch wandb import
    with patch.dict(
        "sys.modules",
        {
            "wandb": mock_wandb,
            "wandb.apis": mock_wandb_apis,
            "wandb.apis.public": mock_wandb_apis_public,
        },
    ):
        result = download_wandb_model.invoke(
            {
                "problem_id": "beams2d",
                "algorithm": "cgan_cnn_2d",
                "seed": 1,
                "model_type": "generator",
                "wandb_project": None,  # Trigger multi-project search
            }
        )

    assert result["success"] is True
    assert "checkpoint_path" in result


# ============================================================================
# EDGE CASES
# ============================================================================


@pytest.mark.unit
def test_artifact_info_with_different_problems():
    """Test artifact naming for different problem IDs."""
    result1 = _get_artifact_info("beams2d", "cgan_cnn_2d", "generator")
    result2 = _get_artifact_info("other_problem", "cgan_cnn_2d", "generator")

    assert "beams2d" in result1["artifact_name"]
    assert "other_problem" in result2["artifact_name"]
    assert result1["artifact_name"] != result2["artifact_name"]


@pytest.mark.unit
def test_validate_all_supported_algorithms(monkeypatch):
    """Test validation passes for all supported algorithms."""
    monkeypatch.setenv("USE_WANDB", "True")

    for algorithm in SUPPORTED_ALGORITHMS:
        result = _validate_download_inputs("beams2d", algorithm)
        assert result is None, f"Validation failed for {algorithm}"


@pytest.mark.unit
def test_model_types_consistency():
    """Test that model_types are consistent with algorithm requirements."""
    # GAN should have both generator and discriminator
    gan_types = SUPPORTED_ALGORITHMS["cgan_cnn_2d"]["model_types"]
    assert "generator" in gan_types
    assert "discriminator" in gan_types

    # Diffusion should have model
    diff_types = SUPPORTED_ALGORITHMS["diffusion_2d_cond"]["model_types"]
    assert "model" in diff_types


# ============================================================================
# HPC RESOURCE VALIDATION TESTS
# ============================================================================


@pytest.mark.unit
def test_parse_hpc_inputs_valid():
    """Test parsing valid HPC input strings."""
    cfg = HPCInputs(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=200,
        slurm_gpus="2",
        slurm_time="12:30:00",
        slurm_cpus_per_task="8",
        slurm_mem_per_cpu="4G",
    )

    gpu_count, total_hours, hours, cpu_count, mem_value, errors = _parse_hpc_inputs(cfg)

    assert gpu_count == 2
    assert hours == 12
    assert total_hours == 12.5  # 12 hours + 30 minutes
    assert cpu_count == 8
    assert mem_value == 4.0
    assert len(errors) == 0


@pytest.mark.unit
def test_parse_hpc_inputs_gpu_with_type():
    """Test parsing GPU specification with type (e.g., 'gpu:2')."""
    cfg = HPCInputs(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=200,
        slurm_gpus="gpu:4",
        slurm_time="24:00:00",
        slurm_cpus_per_task="8",
        slurm_mem_per_cpu="2G",
    )

    gpu_count, _, _, _, _, errors = _parse_hpc_inputs(cfg)

    assert gpu_count == 4
    assert len(errors) == 0


@pytest.mark.unit
def test_parse_hpc_inputs_memory_megabytes():
    """Test parsing memory in megabytes."""
    cfg = HPCInputs(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=200,
        slurm_gpus="1",
        slurm_time="10:00:00",
        slurm_cpus_per_task="4",
        slurm_mem_per_cpu="2048M",  # 2GB in MB
    )

    _, _, _, _, mem_value, errors = _parse_hpc_inputs(cfg)

    assert mem_value == 2.0  # Should convert to GB
    assert len(errors) == 0


@pytest.mark.unit
def test_parse_hpc_inputs_invalid_gpu():
    """Test parsing with invalid GPU specification."""
    cfg = HPCInputs(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=200,
        slurm_gpus="invalid",
        slurm_time="10:00:00",
        slurm_cpus_per_task="4",
        slurm_mem_per_cpu="2G",
    )

    gpu_count, _, _, _, _, errors = _parse_hpc_inputs(cfg)

    assert gpu_count == 1  # Default fallback
    assert len(errors) > 0
    assert any("GPU" in err for err in errors)


@pytest.mark.unit
def test_parse_hpc_inputs_invalid_time():
    """Test parsing with invalid time format."""
    cfg = HPCInputs(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=200,
        slurm_gpus="1",
        slurm_time="invalid",
        slurm_cpus_per_task="4",
        slurm_mem_per_cpu="2G",
    )

    _, total_hours, hours, _, _, errors = _parse_hpc_inputs(cfg)

    assert hours == 0  # Default fallback
    assert total_hours == 0.0
    assert len(errors) > 0
    assert any("time" in err.lower() for err in errors)


@pytest.mark.unit
def test_parse_hpc_inputs_invalid_cpu():
    """Test parsing with invalid CPU count."""
    cfg = HPCInputs(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=200,
        slurm_gpus="1",
        slurm_time="10:00:00",
        slurm_cpus_per_task="invalid",
        slurm_mem_per_cpu="2G",
    )

    _, _, _, cpu_count, _, errors = _parse_hpc_inputs(cfg)

    assert cpu_count == 4  # Default fallback
    assert len(errors) > 0
    assert any("CPU" in err for err in errors)


@pytest.mark.unit
def test_parse_hpc_inputs_invalid_memory():
    """Test parsing with invalid memory specification."""
    cfg = HPCInputs(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=200,
        slurm_gpus="1",
        slurm_time="10:00:00",
        slurm_cpus_per_task="4",
        slurm_mem_per_cpu="invalid",
    )

    _, _, _, _, mem_value, errors = _parse_hpc_inputs(cfg)

    assert mem_value == 7.0  # Default fallback
    assert len(errors) > 0
    assert any("memory" in err.lower() for err in errors)


@pytest.mark.unit
def test_check_hard_limits_within_bounds(monkeypatch):
    """Test validation when all resources are within limits."""
    # Set environment limits
    monkeypatch.setenv("SLURM_MAX_GPUS", "4")
    monkeypatch.setenv("SLURM_MAX_TIME_HOURS", "24")
    monkeypatch.setenv("SLURM_MAX_CPUS", "16")
    monkeypatch.setenv("SLURM_MAX_MEM_PER_CPU_GB", "16")

    errors = _check_hard_limits(gpu_count=2, hours=12, cpu_count=8, mem_value=8.0)

    assert len(errors) == 0


@pytest.mark.unit
def test_check_hard_limits_gpu_exceeded(monkeypatch):
    """Test validation when GPU count exceeds limit."""
    monkeypatch.setenv("SLURM_MAX_GPUS", "4")
    monkeypatch.setenv("SLURM_MAX_TIME_HOURS", "24")
    monkeypatch.setenv("SLURM_MAX_CPUS", "16")
    monkeypatch.setenv("SLURM_MAX_MEM_PER_CPU_GB", "16")

    errors = _check_hard_limits(gpu_count=8, hours=12, cpu_count=8, mem_value=8.0)

    assert len(errors) > 0
    assert any("GPU" in err for err in errors)
    assert any("exceeds maximum" in err for err in errors)


@pytest.mark.unit
def test_check_hard_limits_time_exceeded(monkeypatch):
    """Test validation when time limit exceeds maximum."""
    monkeypatch.setenv("SLURM_MAX_GPUS", "4")
    monkeypatch.setenv("SLURM_MAX_TIME_HOURS", "24")
    monkeypatch.setenv("SLURM_MAX_CPUS", "16")
    monkeypatch.setenv("SLURM_MAX_MEM_PER_CPU_GB", "16")

    errors = _check_hard_limits(gpu_count=2, hours=48, cpu_count=8, mem_value=8.0)

    assert len(errors) > 0
    assert any("Time" in err for err in errors)


@pytest.mark.unit
def test_check_hard_limits_cpu_exceeded(monkeypatch):
    """Test validation when CPU count exceeds limit."""
    monkeypatch.setenv("SLURM_MAX_GPUS", "4")
    monkeypatch.setenv("SLURM_MAX_TIME_HOURS", "24")
    monkeypatch.setenv("SLURM_MAX_CPUS", "16")
    monkeypatch.setenv("SLURM_MAX_MEM_PER_CPU_GB", "16")

    errors = _check_hard_limits(gpu_count=2, hours=12, cpu_count=32, mem_value=8.0)

    assert len(errors) > 0
    assert any("CPU" in err for err in errors)


@pytest.mark.unit
def test_check_hard_limits_memory_exceeded(monkeypatch):
    """Test validation when memory exceeds limit."""
    monkeypatch.setenv("SLURM_MAX_GPUS", "4")
    monkeypatch.setenv("SLURM_MAX_TIME_HOURS", "24")
    monkeypatch.setenv("SLURM_MAX_CPUS", "16")
    monkeypatch.setenv("SLURM_MAX_MEM_PER_CPU_GB", "16")

    errors = _check_hard_limits(gpu_count=2, hours=12, cpu_count=8, mem_value=32.0)

    assert len(errors) > 0
    assert any("Memory" in err for err in errors)


@pytest.mark.unit
def test_check_hard_limits_multiple_violations(monkeypatch):
    """Test validation when multiple resources exceed limits."""
    monkeypatch.setenv("SLURM_MAX_GPUS", "4")
    monkeypatch.setenv("SLURM_MAX_TIME_HOURS", "24")
    monkeypatch.setenv("SLURM_MAX_CPUS", "16")
    monkeypatch.setenv("SLURM_MAX_MEM_PER_CPU_GB", "16")

    errors = _check_hard_limits(gpu_count=8, hours=48, cpu_count=32, mem_value=32.0)

    assert len(errors) == 4  # All four limits exceeded
    assert any("GPU" in err for err in errors)
    assert any("Time" in err for err in errors)
    assert any("CPU" in err for err in errors)
    assert any("Memory" in err for err in errors)


@pytest.mark.unit
def test_check_hard_limits_default_env_values(monkeypatch):
    """Test that default environment values are used when not set."""
    # Clear all env vars to use defaults
    monkeypatch.delenv("SLURM_MAX_GPUS", raising=False)
    monkeypatch.delenv("SLURM_MAX_TIME_HOURS", raising=False)
    monkeypatch.delenv("SLURM_MAX_CPUS", raising=False)
    monkeypatch.delenv("SLURM_MAX_MEM_PER_CPU_GB", raising=False)

    # These should use defaults: 4 GPUs, 24h, 16 CPUs, 16GB
    errors = _check_hard_limits(gpu_count=2, hours=12, cpu_count=8, mem_value=8.0)

    assert len(errors) == 0


@pytest.mark.unit
def test_check_algorithm_recommendations():
    """Test algorithm-specific recommendations."""
    ctx = HPCContext(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=100,
        gpu_count=1,
        total_hours=12.0,
        cpu_count=4,
        mem_value=4.0,
    )

    warnings, recommendations = _check_algorithm_recommendations(ctx)

    # Should return two lists
    assert isinstance(warnings, list)
    assert isinstance(recommendations, list)


@pytest.mark.unit
def test_check_general_recommendations_low_epochs():
    """Test recommendations for low epoch count."""
    ctx = HPCContext(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=30,  # Low (< 50 threshold)
        gpu_count=1,
        total_hours=12.0,
        cpu_count=4,
        mem_value=4.0,
    )

    warnings, recommendations = _check_general_recommendations(ctx)

    # Should return two lists
    assert isinstance(warnings, list)
    assert isinstance(recommendations, list)
    # Low epochs should trigger a warning
    assert any("epoch" in warn.lower() for warn in warnings)
    assert any("epoch" in rec.lower() for rec in recommendations)


@pytest.mark.unit
def test_check_general_recommendations_high_epochs():
    """Test recommendations for high epoch count."""
    ctx = HPCContext(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=1000,  # High
        gpu_count=1,
        total_hours=12.0,
        cpu_count=4,
        mem_value=4.0,
    )

    warnings, recommendations = _check_general_recommendations(ctx)

    # Should return two lists
    assert isinstance(warnings, list)
    assert isinstance(recommendations, list)
    # High epochs should trigger a warning
    assert any("epoch" in warn.lower() for warn in warnings)


@pytest.mark.unit
def test_check_contextual_recommendations_low_cpu():
    """Test contextual recommendations for low CPU count."""
    ctx = HPCContext(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=200,
        gpu_count=2,
        total_hours=24.0,
        cpu_count=2,  # Low for 2 GPUs
        mem_value=4.0,
    )

    warnings, recommendations = _check_contextual_recommendations(ctx)

    # Should return two lists
    assert isinstance(warnings, list)
    assert isinstance(recommendations, list)


@pytest.mark.unit
def test_check_contextual_recommendations_low_memory():
    """Test contextual recommendations for low memory."""
    ctx = HPCContext(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=200,
        gpu_count=2,
        total_hours=24.0,
        cpu_count=8,
        mem_value=1.0,  # Low memory
    )

    warnings, recommendations = _check_contextual_recommendations(ctx)

    # Should return two lists
    assert isinstance(warnings, list)
    assert isinstance(recommendations, list)


@pytest.mark.unit
def test_hpc_inputs_all_fields_required():
    """Test that HPCInputs requires all fields."""
    # This should work
    inputs = HPCInputs(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=200,
        slurm_gpus="2",
        slurm_time="12:00:00",
        slurm_cpus_per_task="8",
        slurm_mem_per_cpu="4G",
    )

    assert inputs.algorithm == "cgan_cnn_2d"
    assert inputs.slurm_gpus == "2"


@pytest.mark.unit
def test_hpc_context_numeric_types():
    """Test that HPCContext stores numeric types correctly."""
    context = HPCContext(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=200,
        gpu_count=2,
        total_hours=24.5,
        cpu_count=8,
        mem_value=4.5,
    )

    assert isinstance(context.gpu_count, int)
    assert isinstance(context.total_hours, float)
    assert isinstance(context.cpu_count, int)
    assert isinstance(context.mem_value, float)


# ============================================================================
# ADDITIONAL TESTS FOR UNCOVERED FUNCTIONS
# ============================================================================


@pytest.mark.unit
def test_validate_hpc_resources_valid(monkeypatch):
    """Test _validate_hpc_resources with valid inputs."""
    monkeypatch.setenv("SLURM_MAX_GPUS", "4")
    monkeypatch.setenv("SLURM_MAX_TIME_HOURS", "24")
    monkeypatch.setenv("SLURM_MAX_CPUS", "16")
    monkeypatch.setenv("SLURM_MAX_MEM_PER_CPU_GB", "16")

    cfg = HPCInputs(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=200,
        slurm_gpus="1",
        slurm_time="04:00:00",
        slurm_cpus_per_task="4",
        slurm_mem_per_cpu="4G",
    )

    result = _validate_hpc_resources(cfg)

    assert "has_errors" in result
    assert "has_warnings" in result
    assert "errors" in result
    assert "warnings" in result
    assert "recommendations" in result


@pytest.mark.unit
def test_validate_hpc_resources_with_errors(monkeypatch):
    """Test _validate_hpc_resources with resources exceeding limits."""
    monkeypatch.setenv("SLURM_MAX_GPUS", "2")
    monkeypatch.setenv("SLURM_MAX_TIME_HOURS", "8")
    monkeypatch.setenv("SLURM_MAX_CPUS", "8")
    monkeypatch.setenv("SLURM_MAX_MEM_PER_CPU_GB", "8")

    cfg = HPCInputs(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=200,
        slurm_gpus="4",  # Exceeds limit
        slurm_time="24:00:00",  # Exceeds limit
        slurm_cpus_per_task="16",  # Exceeds limit
        slurm_mem_per_cpu="16G",  # Exceeds limit
    )

    result = _validate_hpc_resources(cfg)

    assert result["has_errors"] is True
    assert len(result["errors"]) > 0


@pytest.mark.unit
def test_resolve_slurm_config_defaults():
    """Test _resolve_slurm_config with default values."""
    cfg = TrainingConfig()

    result = _resolve_slurm_config(cfg)

    assert "ntasks" in result
    assert "cpus_per_task" in result
    assert "mem_per_cpu" in result
    assert "gpus" in result
    assert "time" in result


@pytest.mark.unit
def test_resolve_slurm_config_custom_gpus():
    """Test _resolve_slurm_config with custom GPU count."""
    cfg = TrainingConfig(gpus=2)

    result = _resolve_slurm_config(cfg)

    assert ":2" in result["gpus"]


@pytest.mark.unit
def test_resolve_slurm_config_custom_time():
    """Test _resolve_slurm_config with custom time."""
    cfg = TrainingConfig(time_hours=4.5)

    result = _resolve_slurm_config(cfg)

    assert result["time"] == "04:30:00"


@pytest.mark.unit
def test_build_slurm_script():
    """Test _build_slurm_script generates valid script."""
    cfg = TrainingConfig(algorithm="cgan_cnn_2d", problem_id="beams2d", seed=42)
    slurm = {
        "ntasks": "1",
        "cpus_per_task": "4",
        "mem_per_cpu": "7GB",
        "gpus": "rtx_4090:1",
        "time": "04:00:00",
        "email_user": "test@test.com",
    }
    command = "python train.py"

    result = _build_slurm_script(cfg, slurm, command)

    assert "#!/bin/bash" in result
    assert "#SBATCH --job-name=" in result
    assert "cgan_cnn_2d" in result
    assert "beams2d" in result
    assert "python train.py" in result
    assert "#SBATCH --gpus=" in result


@pytest.mark.unit
def test_build_slurm_script_omits_mail_without_an_address(monkeypatch):
    """No configured address means no mail directives, never a fallback address.

    The script used to fall back to a hard-coded third-party address, so every
    job submitted without a configured email notified a stranger.
    """
    monkeypatch.delenv("SKIP_SLURM_EMAIL", raising=False)
    cfg = TrainingConfig(algorithm="cgan_cnn_2d", problem_id="beams2d", seed=42)
    slurm = {
        "ntasks": "1",
        "cpus_per_task": "4",
        "mem_per_cpu": "7GB",
        "gpus": "rtx_4090:1",
        "time": "04:00:00",
        "email_user": "",
    }

    result = _build_slurm_script(cfg, slurm, "python train.py")

    assert "--mail-user" not in result
    assert "--mail-type" not in result
    assert "no SLURM email address configured" in result


@pytest.mark.unit
def test_build_slurm_script_keeps_a_configured_address(monkeypatch):
    """A configured address still gets END,FAIL notifications."""
    monkeypatch.delenv("SKIP_SLURM_EMAIL", raising=False)
    cfg = TrainingConfig(algorithm="cgan_cnn_2d", problem_id="beams2d", seed=42)
    slurm = {
        "ntasks": "1",
        "cpus_per_task": "4",
        "mem_per_cpu": "7GB",
        "gpus": "rtx_4090:1",
        "time": "04:00:00",
        "email_user": "someone@example.org",
    }

    result = _build_slurm_script(cfg, slurm, "python train.py")

    assert "#SBATCH --mail-type=END,FAIL" in result
    assert "#SBATCH --mail-user=someone@example.org" in result


@pytest.mark.unit
def test_resolve_slurm_config_has_no_fallback_address(monkeypatch):
    """Without a stored setting the resolved address is empty."""
    monkeypatch.setattr(
        "config.get_setting_from_db", lambda _key, default=None: default
    )

    result = _resolve_slurm_config(TrainingConfig())

    assert result["email_user"] == ""


@pytest.mark.unit
def test_build_slurm_script_propagates_training_exit_code():
    """The job's exit code must reflect the training command, not a trailing echo.

    Regression: the script used to end with a bare ``echo "Training complete!"``,
    so a crashed training run still exited 0 and SLURM reported COMPLETED -- the
    scorer then falsely credited ``job_completed``/``dryrun_passed`` and the agent
    never saw the failure to self-correct. The body must capture ``$?`` right after
    the training command and ``exit`` with it, so the echo can't mask a crash.
    """
    cfg = TrainingConfig(algorithm="cgan_cnn_2d", problem_id="beams2d", seed=42)
    slurm = {
        "ntasks": "1",
        "cpus_per_task": "4",
        "mem_per_cpu": "7GB",
        "gpus": "rtx_4090:1",
        "time": "04:00:00",
        "email_user": "test@test.com",
    }
    command = "python train.py --n-epochs 200"

    result = _build_slurm_script(cfg, slurm, command)

    # exit code captured immediately after the training command, then propagated
    assert f"{command}\ntraining_exit_code=$?" in result
    assert "exit $training_exit_code" in result
    # the echo must not be the final command (it would reset the exit status)
    last_line = result.strip().splitlines()[-1]
    assert last_line == "exit $training_exit_code"
    assert not last_line.startswith("echo")


@pytest.mark.unit
def test_api_status_message_with_keys():
    """Test _api_status_message with API keys present."""
    result = _api_status_message("wandb_key_12345", "hf_token_67890")

    assert "WandB" in result
    assert "2345" in result  # Last 4 chars
    assert "HuggingFace" in result
    assert "7890" in result


@pytest.mark.unit
def test_api_status_message_without_keys():
    """Test _api_status_message without API keys."""
    result = _api_status_message("", "")

    assert "not found" in result.lower()


@pytest.mark.unit
def test_validate_sampling_inputs_valid():
    """Test _validate_sampling_inputs with valid inputs."""
    result = _validate_sampling_inputs(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        conditions=[{"volfrac": 0.5}],
        n_samples=1,
    )

    assert result is None  # None means valid


@pytest.mark.unit
def test_validate_sampling_inputs_invalid_algorithm():
    """Test _validate_sampling_inputs with invalid algorithm."""
    result = _validate_sampling_inputs(
        algorithm="invalid",
        problem_id="beams2d",
        conditions=None,
        n_samples=1,
    )

    assert result is not None
    assert result["success"] is False
    assert "unsupported algorithm" in result["error"].lower()


@pytest.mark.unit
def test_validate_sampling_inputs_invalid_problem():
    """Test _validate_sampling_inputs with invalid problem."""
    result = _validate_sampling_inputs(
        algorithm="cgan_cnn_2d",
        problem_id="invalid",
        conditions=None,
        n_samples=1,
    )

    assert result is not None
    assert result["success"] is False
    assert "unsupported problem_id" in result["error"].lower()


@pytest.mark.unit
def test_validate_sampling_inputs_conditions_mismatch():
    """Test _validate_sampling_inputs with mismatched conditions count."""
    result = _validate_sampling_inputs(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        conditions=[{"volfrac": 0.5}],  # 1 condition
        n_samples=3,  # 3 samples
    )

    assert result is not None
    assert result["success"] is False
    assert "must match" in result["error"].lower()


@pytest.mark.unit
def test_generate_training_command_success(monkeypatch, tmp_path):
    """Test generate_training_command with valid config."""
    monkeypatch.setenv("USE_WANDB", "True")
    monkeypatch.chdir(tmp_path)

    cfg = TrainingConfig(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=100,
        seed=42,
    )

    result = generate_training_command.invoke({"cfg": cfg})

    assert result["success"] is True
    assert "command" in result
    assert "slurm_script" in result
    assert "slurm_file" in result
    assert "cgan_cnn_2d" in result["command"]
    assert "beams2d" in result["command"]


@pytest.mark.unit
def test_generate_training_command_invalid_algorithm():
    """Test generate_training_command with invalid algorithm."""
    cfg = TrainingConfig(algorithm="invalid_algo")

    result = generate_training_command.invoke({"cfg": cfg})

    assert result["success"] is False
    assert "unsupported algorithm" in result["error"].lower()


@pytest.mark.unit
@pytest.mark.parametrize("problem_id", sorted(SUPPORTED_PROBLEMS))
@pytest.mark.parametrize("algorithm", sorted(SUPPORTED_ALGORITHMS))
def test_every_supported_pair_has_a_reference_template(problem_id, algorithm):
    """Every (problem, algorithm) the tool accepts has a script for the job to run."""
    assert _reference_template(problem_id, algorithm).is_file()


@pytest.mark.unit
def test_generate_training_command_embeds_reference_template(monkeypatch, tmp_path):
    """The job writes the reference template verbatim, then runs it.

    engiopt's own training scripts (since PR #75) publish to HuggingFace and log no
    W&B artifact, so the job must run the in-repo template -- with ``--algo`` pinned
    so its artifact is the ``{problem}_{algo}_<type>`` name evaluate_model resolves.
    """
    monkeypatch.setenv("USE_WANDB", "True")
    monkeypatch.chdir(tmp_path)
    cfg = TrainingConfig(
        algorithm="diffusion_2d_cond", problem_id="photonics2d", epochs=3, seed=7
    )

    result = generate_training_command.invoke({"cfg": cfg})

    assert result["success"] is True
    template = _reference_template("photonics2d", "diffusion_2d_cond")
    assert result["training_script"] == str(
        Path("benchmarks/problems/training_code_photonics2d/templates")
        / "diffusion_2d_cond/diffusion_2d_cond.py"
    )
    script = Path(result["slurm_file"]).read_text()
    source = template.read_text().rstrip("\n")
    assert f"<<'ENGIAI_REFERENCE_TEMPLATE'\n{source}\nENGIAI_REFERENCE_TEMPLATE\n" in (
        script
    )
    assert (
        'python diffusion_2d_cond.py --problem-id "photonics2d" '
        "--algo diffusion_2d_cond --track --save-model --n-epochs 3 --seed 7"
    ) in script
    assert "${SLURM_JOB_ID}" in script  # a per-job run dir
    assert "engiopt/diffusion_2d_cond/" not in script
    # The caller sees the script with the embedded source elided.
    assert source not in result["slurm_script"]
    assert len(result["slurm_script"]) * 5 < len(script)


@pytest.mark.unit
@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("problem_id", sorted(SUPPORTED_PROBLEMS))
@pytest.mark.parametrize("algorithm", sorted(SUPPORTED_ALGORITHMS))
def test_generated_training_job_is_valid_bash(
    monkeypatch, tmp_path, problem_id, algorithm
):
    """The heredoc must close cleanly around every template's source."""
    monkeypatch.setenv("USE_WANDB", "True")
    monkeypatch.chdir(tmp_path)
    cfg = TrainingConfig(algorithm=algorithm, problem_id=problem_id)

    result = generate_training_command.invoke({"cfg": cfg})

    assert result["success"] is True
    subprocess.run(["bash", "-n", result["slurm_file"]], check=True)


@pytest.mark.unit
def test_template_containing_the_heredoc_delimiter_raises(monkeypatch, tmp_path):
    """A template that would end the heredoc early is a repo bug, not bad input.

    Every other failure returns ``success: False`` for the agent to act on; this
    one raises, because no argument the agent could change would fix it -- and a
    job built from it would run the rest of the template as bash.
    """
    monkeypatch.setenv("USE_WANDB", "True")
    monkeypatch.chdir(tmp_path)
    bad = tmp_path / "cgan_cnn_2d.py"
    bad.write_text("print('a')\nENGIAI_REFERENCE_TEMPLATE\nrm -rf ~\n")
    monkeypatch.setattr(
        "src.tools.engiopt._reference_template", lambda _problem, _algo: bad
    )

    with pytest.raises(RuntimeError, match="heredoc delimiter"):
        generate_training_command.invoke({"cfg": TrainingConfig()})
    assert not (tmp_path / "outputs").exists()


@pytest.mark.unit
def test_generate_training_command_rejects_unsafe_wandb_entity(monkeypatch, tmp_path):
    """wandb_entity lands in a shell command on the cluster."""
    monkeypatch.chdir(tmp_path)
    cfg = TrainingConfig(wandb_entity="me; rm -rf ~")

    result = generate_training_command.invoke({"cfg": cfg})

    assert result["success"] is False
    assert "wandb_entity" in result["error"]
    assert not (tmp_path / "outputs").exists()


@pytest.mark.unit
def test_load_wandb_model_missing_file():
    """Test load_wandb_model with missing checkpoint file."""
    result = load_wandb_model.invoke(
        {
            "checkpoint_path": "/nonexistent/path.pth",
            "problem_id": "beams2d",
            "algorithm": "cgan_cnn_2d",
        }
    )

    assert result["success"] is False
    assert "not found" in result["error"].lower()


@pytest.mark.unit
def test_load_wandb_model_invalid_algorithm(tmp_path):
    """Test load_wandb_model with invalid algorithm."""
    # Create a fake checkpoint file so file check passes
    fake_checkpoint = tmp_path / "fake.pth"
    fake_checkpoint.touch()

    result = load_wandb_model.invoke(
        {
            "checkpoint_path": str(fake_checkpoint),
            "problem_id": "beams2d",
            "algorithm": "invalid_algo",
        }
    )

    assert result["success"] is False
    assert "unsupported algorithm" in result["error"].lower()


@pytest.mark.unit
def test_resolve_inference_device_auto_prefers_cuda():
    """Auto device selection should prefer CUDA when available."""
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.backends.mps.is_available", return_value=False),
    ):
        device, error = _resolve_inference_device("auto")

    assert error is None
    assert device == "cuda"


@pytest.mark.unit
def test_resolve_inference_device_auto_falls_back_to_cpu():
    """Auto device selection should fall back to CPU when no accelerator exists."""
    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("torch.backends.mps.is_available", return_value=False),
    ):
        device, error = _resolve_inference_device("auto")

    assert error is None
    assert device == "cpu"


@pytest.mark.unit
def test_resolve_inference_device_env_override(monkeypatch):
    """ML_INFERENCE_DEVICE should override auto mode when set."""
    monkeypatch.setenv("ML_INFERENCE_DEVICE", "cpu")
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.backends.mps.is_available", return_value=True),
    ):
        device, error = _resolve_inference_device("auto")

    assert error is None
    assert device == "cpu"


@pytest.mark.unit
def test_resolve_inference_device_explicit_cuda_requires_runtime():
    """Requesting CUDA explicitly should fail fast when unavailable."""
    with patch("torch.cuda.is_available", return_value=False):
        device, error = _resolve_inference_device("cuda")

    assert device == ""
    assert error is not None
    assert "cuda" in error.lower()


@pytest.mark.unit
def test_check_algorithm_recommendations_cgan_beams2d_many_gpus():
    """Test recommendations for cGAN with too many GPUs."""
    ctx = HPCContext(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=200,
        gpu_count=4,  # Too many
        total_hours=2.0,
        cpu_count=4,
        mem_value=4.0,
    )

    warnings, _recommendations = _check_algorithm_recommendations(ctx)

    assert len(warnings) > 0
    assert any("gpu" in w.lower() for w in warnings)


@pytest.mark.unit
def test_check_algorithm_recommendations_cgan_beams2d_long_time():
    """Test recommendations for cGAN with too much time."""
    ctx = HPCContext(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=200,
        gpu_count=1,
        total_hours=8.0,  # Too long
        cpu_count=4,
        mem_value=4.0,
    )

    warnings, _recommendations = _check_algorithm_recommendations(ctx)

    assert len(warnings) > 0


@pytest.mark.unit
def test_check_algorithm_recommendations_cgan_beams2d_short_time():
    """Test recommendations for cGAN with very short time."""
    ctx = HPCContext(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=200,
        gpu_count=1,
        total_hours=0.25,  # Very short
        cpu_count=4,
        mem_value=4.0,
    )

    warnings, _recommendations = _check_algorithm_recommendations(ctx)

    assert len(warnings) > 0


@pytest.mark.unit
def test_check_algorithm_recommendations_diffusion_beams2d():
    """Test recommendations for diffusion model."""
    ctx = HPCContext(
        algorithm="diffusion_2d_cond",
        problem_id="beams2d",
        epochs=200,
        gpu_count=4,  # Too many for diffusion
        total_hours=1.0,  # Too short
        cpu_count=4,
        mem_value=4.0,
    )

    warnings, _recommendations = _check_algorithm_recommendations(ctx)

    # Should have warnings for both GPU count and time
    assert len(warnings) >= 1


@pytest.mark.unit
def test_check_general_recommendations_high_cpu():
    """Test recommendations for high CPU count."""
    ctx = HPCContext(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=200,
        gpu_count=1,
        total_hours=4.0,
        cpu_count=16,  # High
        mem_value=4.0,
    )

    warnings, _recommendations = _check_general_recommendations(ctx)

    assert any("cpu" in w.lower() for w in warnings)


# ============================================================================
# ADDITIONAL TESTS FROM test_engiopt_additional.py
# ============================================================================


@pytest.mark.unit
def test_list_available_algorithms_structure():
    """Test that list_available_algorithms returns proper structure."""
    result = list_available_algorithms.invoke({})

    assert "algorithms" in result
    assert isinstance(result["algorithms"], list)
    assert len(result["algorithms"]) > 0


@pytest.mark.unit
def test_list_available_algorithms_details():
    """Test that algorithm details are provided."""
    result = list_available_algorithms.invoke({})

    assert "details" in result
    for algo in result["algorithms"]:
        assert algo in result["details"]


@pytest.mark.unit
def test_check_hard_limits_too_many_gpus():
    """Test hard limits with excessive GPUs."""
    errors = _check_hard_limits(
        gpu_count=16,  # Way too many
        hours=4.0,
        cpu_count=4,
        mem_value=2.0,
    )

    assert len(errors) > 0
    assert any("gpu" in e.lower() for e in errors)


@pytest.mark.unit
def test_check_hard_limits_too_much_memory():
    """Test hard limits with excessive memory."""
    errors = _check_hard_limits(
        gpu_count=1,
        hours=4.0,
        cpu_count=4,
        mem_value=500.0,  # Way too much
    )

    assert len(errors) > 0
    assert any("mem" in e.lower() for e in errors)


@pytest.mark.unit
def test_check_general_recommendations_basic():
    """Test general recommendations with typical values."""
    context = HPCContext(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=200,
        gpu_count=1,
        total_hours=4.0,
        cpu_count=4,
        mem_value=2.0,
    )

    warnings, recommendations = _check_general_recommendations(context)

    # Should return lists (empty or not)
    assert isinstance(warnings, list)
    assert isinstance(recommendations, list)


@pytest.mark.unit
def test_generate_training_command_wandb_disabled():
    """Test generating command when WandB is disabled."""
    with patch.dict(os.environ, {"USE_WANDB": "False"}):
        cfg = TrainingConfig(
            algorithm="cgan_cnn_2d",
            problem_id="beams2d",
            epochs=200,
            wandb_entity="test",
        )

        result = generate_training_command.invoke({"cfg": cfg})

        # Should succeed even with WandB disabled
        assert "slurm_script" in result or "success" in result


@pytest.mark.unit
def test_check_hard_limits_high_values():
    """Test hard limits with high resource values."""
    errors = _check_hard_limits(
        gpu_count=8,
        hours=24.0,
        cpu_count=16,
        mem_value=64.0,
    )

    # Should pass or warn depending on limits
    assert isinstance(errors, list)


@pytest.mark.unit
def test_hpc_inputs_str_fields():
    """Test HPCInputs with string fields."""
    inputs = HPCInputs(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=100,
        slurm_gpus="2",
        slurm_time="2:00:00",
        slurm_cpus_per_task="8",
        slurm_mem_per_cpu="4G",
    )

    assert inputs.slurm_gpus == "2"
    assert inputs.slurm_time == "2:00:00"
    assert inputs.slurm_cpus_per_task == "8"
    assert inputs.slurm_mem_per_cpu == "4G"


@pytest.mark.unit
def test_hpc_inputs_numeric_epochs():
    """Test HPCInputs with numeric epoch values."""
    for epochs in [100, 200, 500]:
        inputs = HPCInputs(
            algorithm="cgan_cnn_2d",
            problem_id="beams2d",
            epochs=epochs,
            slurm_gpus="1",
            slurm_time="4:00:00",
            slurm_cpus_per_task="4",
            slurm_mem_per_cpu="2G",
        )

        assert inputs.epochs == epochs


@pytest.mark.unit
def test_training_config_custom():
    """Test TrainingConfig with custom values."""
    cfg = TrainingConfig(
        algorithm="diffusion_2d_cond",
        problem_id="beams2d",
        epochs=100,
        seed=42,
        gpus=2,
        time_hours=3.5,
    )

    assert cfg.algorithm == "diffusion_2d_cond"
    assert cfg.epochs == 100
    assert cfg.seed == 42
    assert cfg.gpus == 2
    assert cfg.time_hours == 3.5


@pytest.mark.unit
def test_check_hard_limits_valid():
    """Test hard limits check with valid values."""
    errors = _check_hard_limits(
        gpu_count=1,
        hours=4.0,
        cpu_count=4,
        mem_value=2.0,
    )

    assert len(errors) == 0


@pytest.mark.unit
def test_generate_training_command_basic(monkeypatch):
    """Test generating training command."""
    monkeypatch.setenv("USE_WANDB", "True")

    cfg = TrainingConfig(
        algorithm="cgan_cnn_2d",
        problem_id="beams2d",
        epochs=200,
        seed=1,
        wandb_entity="test-user",
        gpus=1,
        time_hours=4.0,
    )

    result = generate_training_command.invoke({"cfg": cfg})

    assert "slurm_script" in result or "error" in result


# ============================================================================
# _find_or_download_model TESTS
# ============================================================================


@pytest.mark.unit
def test_find_or_download_model_with_valid_path(tmp_path):
    """Providing a path to an existing checkpoint returns that path."""
    ckpt = tmp_path / "model.pth"
    ckpt.write_bytes(b"fake")
    path, err = _find_or_download_model(str(ckpt), "beams2d", "cgan_cnn_2d")
    assert err is None
    assert path == str(ckpt)


@pytest.mark.unit
def test_find_or_download_model_missing_path():
    """Non-existent checkpoint path returns error dict."""
    path, err = _find_or_download_model("/no/such/file.pth", "beams2d", "cgan_cnn_2d")
    assert path is None
    assert err is not None
    assert err["success"] is False
    assert "not found" in err["error"]


@pytest.mark.unit
@pytest.mark.parametrize("checkpoint_path", [None, "", "None", "null", " NULL "])
def test_find_or_download_model_artifacts_dir(tmp_path, monkeypatch, checkpoint_path):
    """Omitted and text-null paths reuse cached models without W&B access."""
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    model_dir = artifacts / "beams2d_cgan_cnn_2d_generator:v1"
    model_dir.mkdir()
    (model_dir / "generator.pth").write_bytes(b"fake")

    monkeypatch.chdir(tmp_path)
    with patch("src.tools.engiopt.download_wandb_model") as download:
        path, err = _find_or_download_model(checkpoint_path, "beams2d", "cgan_cnn_2d")
    download.invoke.assert_not_called()
    assert err is None
    assert path is not None
    assert "generator.pth" in path


@pytest.mark.unit
def test_find_or_download_model_downloads(tmp_path, monkeypatch):
    """When no local model, falls back to download_wandb_model."""
    monkeypatch.chdir(tmp_path)  # no artifacts/ dir here

    mock_tool = Mock()
    mock_tool.invoke.return_value = {
        "success": True,
        "checkpoint_path": "/dl/model.pth",
    }
    with patch("src.tools.engiopt.download_wandb_model", mock_tool):
        path, err = _find_or_download_model(None, "beams2d", "cgan_cnn_2d")
    assert err is None
    assert path == "/dl/model.pth"


@pytest.mark.unit
def test_find_or_download_model_download_fails(tmp_path, monkeypatch):
    """Failed download returns error dict."""
    monkeypatch.chdir(tmp_path)

    mock_tool = Mock()
    mock_tool.invoke.return_value = {"success": False, "error": "no artifact"}
    with patch("src.tools.engiopt.download_wandb_model", mock_tool):
        path, err = _find_or_download_model(None, "beams2d", "cgan_cnn_2d")
    assert path is None
    assert err is not None
    assert "Failed to download" in err["error"]


# ============================================================================
# _import_generator_class TESTS
# ============================================================================


@pytest.mark.unit
def test_import_generator_class_unsupported_algo():
    """Unsupported algorithm returns (None, error_dict)."""
    cls, err = _import_generator_class("unknown_algo")
    assert cls is None
    assert err is not None
    assert "not applicable" in err["error"]


@pytest.mark.unit
def test_import_generator_class_import_error():
    """ImportError for cgan_cnn_2d returns (None, error_dict)."""
    with patch.dict(
        "sys.modules",
        {"engiopt.generators.cgan_cnn_2d.cgan_cnn_2d": None},
    ):
        cls, err = _import_generator_class("cgan_cnn_2d")
    assert cls is None
    assert err is not None
    assert "Failed to import" in err["error"]


# ============================================================================
# CONDITIONING-WIDTH GUARD
#
# A checkpoint is built at n_conds taken from the *installed* problem, then
# loaded strictly. When engibench bumps a problem version the two can diverge
# (photonics2d v0 -> v1 went 3 -> 6 conditions), so the width is read back off
# the weights and a mismatch is reported instead of surfacing as a shape error.
# ============================================================================


class _FakeTensor:
    """Minimal stand-in for a torch tensor: only ``.shape`` is read."""

    def __init__(self, *shape):
        self.shape = shape


@pytest.mark.unit
def test_checkpoint_n_conds_reads_gan_generator_width():
    """cGAN: ``c_path.0`` is a ConvTranspose2d, so n_conds is axis 0.

    Built from a real ``Generator`` rather than a hand-written shape, because
    the ConvTranspose2d weight layout is (in, out, kH, kW) -- the reverse of a
    Conv2d -- and asserting against a guessed shape would just re-encode the
    guess. n_conds=3 and num_filters[0]//2=128 are distinguishable on purpose.
    """
    from engiopt.generators.cgan_cnn_2d.cgan_cnn_2d import Generator

    gen = Generator(latent_dim=32, n_conds=3, design_shape=(120, 120))
    assert _checkpoint_n_conds(gen.state_dict()) == 3


@pytest.mark.unit
def test_checkpoint_n_conds_reads_diffusion_width():
    """Diffusion: n_conds is axis 1 of ``encoder_hid_proj.weight``."""
    assert _checkpoint_n_conds({"encoder_hid_proj.weight": _FakeTensor(64, 4)}) == 4


@pytest.mark.unit
@pytest.mark.parametrize(
    "state_dict",
    [
        {},  # unconditional / unrecognised architecture
        {"conv_in.weight": _FakeTensor(32, 1, 3, 3)},  # no conditioning tensor
        {"c_path.0.weight": _FakeTensor()},  # no axes to carry n_conds
        None,  # a checkpoint with no such key at all
    ],
)
def test_checkpoint_n_conds_unknown_is_none(state_dict):
    """Unrecoverable width -> None, so the caller skips the check rather than
    rejecting a model this does not recognise."""
    assert _checkpoint_n_conds(state_dict) is None


@pytest.mark.unit
def test_conditioning_mismatch_error_names_both_widths():
    """The error says what the checkpoint has, what the problem wants, and why."""
    problem = Mock()
    problem.conditions_keys = ["lambda1", "lambda2", "blur_radius"]
    err = _conditioning_mismatch_error(problem, "/tmp/generator.pth", 3, 6)
    assert err["success"] is False
    msg = err["error"]
    assert "/tmp/generator.pth" in msg
    assert "3 conditions" in msg and "6" in msg
    assert "lambda1" in msg
    assert "Retrain" in msg
