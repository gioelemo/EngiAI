"""Tests for the training-run preflight in evaluate_agent.py.

The preflight is a scoring-integrity guard: training-code / HPC runs bake the
LOCAL ``WANDB_API_KEY`` / ``HF_TOKEN`` into the SLURM script and download the
trained artifact afterwards, none of which errors loudly when missing — instead
``model_quality`` (0.55) silently reads 0.0 on every trial. These tests pin the
fail-fast behaviour so a misconfigured grid aborts before burning compute.
"""

import pytest


@pytest.fixture
def ea(monkeypatch):
    """The evaluate_agent module with deterministic wandb-settings resolution.

    Stub get_setting_from_db so it always returns the supplied default (no DB
    rows), making the entity/project resolution purely env-driven in tests.
    """
    import benchmarks.evaluations.evaluate_agent as mod

    monkeypatch.setattr(mod, "get_setting_from_db", lambda _key, default=None: default)
    return mod


def _set_full_env(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "fake-wandb")
    monkeypatch.setenv("HF_TOKEN", "fake-hf")
    monkeypatch.setenv("WANDB_ENTITY", "myentity")
    monkeypatch.setenv("WANDB_PROJECT", "engiopt")


class TestPreflight:
    def test_passes_with_full_env(self, ea, monkeypatch):
        _set_full_env(monkeypatch)
        monkeypatch.setattr(ea.config, "openai_api_key", "sk-x")
        assert ea._preflight_training_run("openai:gpt-5-mini") is True

    def test_fails_without_wandb_key(self, ea, monkeypatch):
        _set_full_env(monkeypatch)
        monkeypatch.delenv("WANDB_API_KEY", raising=False)
        monkeypatch.setattr(ea.config, "openai_api_key", "sk-x")
        assert ea._preflight_training_run("openai:gpt-5-mini") is False

    def test_fails_without_hf_token(self, ea, monkeypatch):
        _set_full_env(monkeypatch)
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.setattr(ea.config, "openai_api_key", "sk-x")
        assert ea._preflight_training_run("openai:gpt-5-mini") is False

    def test_fails_without_entity(self, ea, monkeypatch):
        _set_full_env(monkeypatch)
        monkeypatch.delenv("WANDB_ENTITY", raising=False)
        monkeypatch.setattr(ea.config, "openai_api_key", "sk-x")
        assert ea._preflight_training_run("openai:gpt-5-mini") is False

    def test_fails_without_openai_key_for_openai_model(self, ea, monkeypatch):
        _set_full_env(monkeypatch)
        monkeypatch.setattr(ea.config, "openai_api_key", "")
        assert ea._preflight_training_run("openai:gpt-5-mini") is False

    def test_fails_without_google_key_for_gemini_model(self, ea, monkeypatch):
        _set_full_env(monkeypatch)
        monkeypatch.setattr(ea.config, "google_api_key", "")
        assert (
            ea._preflight_training_run("google_genai:gemini-3-flash-preview") is False
        )

    def test_nondefault_slurm_project_does_not_fail(self, ea, monkeypatch):
        """slurm_wandb_project is not checked: training + evaluate_model both pin
        'engiopt' regardless, so a non-default WANDB_PROJECT must not block the run."""
        _set_full_env(monkeypatch)
        monkeypatch.setenv("WANDB_PROJECT", "some_other_project")
        monkeypatch.setattr(ea.config, "openai_api_key", "sk-x")
        assert ea._preflight_training_run("openai:gpt-5-mini") is True
