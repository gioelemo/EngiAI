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


class TestBaselineCoveragePreflight:
    """Pins the baseline-coverage preflight added alongside the fail-closed scorer.

    Its whole product is aborting BEFORE a grid runs, and a message someone can
    act on -- so both are asserted, not just the boolean.
    """

    @staticmethod
    def _prompts(*cells):
        return [{"conditions": {"algorithm": a, "seed": s}} for a, s in cells]

    def test_passes_when_every_cell_has_a_committed_baseline(self, ea):
        prompts = self._prompts(("cgan_cnn_2d", 1), ("cgan_cnn_2d", 2))
        assert (
            ea._preflight_baseline_coverage("training_code_beams2d", prompts, 2) is True
        )

    def test_aborts_on_a_missing_baseline(self, ea, capsys):
        prompts = self._prompts(("cgan_cnn_2d", 1), ("no_such_algo", 3))
        ok = ea._preflight_baseline_coverage("training_code_beams2d", prompts, 2)
        assert ok is False
        out = capsys.readouterr().out
        # The message must name the cell AND the exact file to create.
        assert "no_such_algo" in out
        assert "no_such_algo_seed3_metrics.csv" in out

    def test_only_checks_the_cells_actually_being_run(self, ea):
        """n_eval caps the run, so a missing baseline beyond it must not abort."""
        prompts = self._prompts(("cgan_cnn_2d", 1), ("no_such_algo", 3))
        assert (
            ea._preflight_baseline_coverage("training_code_beams2d", prompts, 1) is True
        )

    def test_non_training_code_problems_are_skipped(self, ea):
        """Only training_code_* grades model_quality against a per-seed baseline."""
        assert ea._preflight_baseline_coverage("beams2d", self._prompts(), 0) is True

    def test_a_prompt_without_conditions_is_reported_not_crashed(self, ea, capsys):
        """The scorer resolves None here and marks the trial unscorable, so the
        preflight must catch it rather than substituting a CLI default and
        green-lighting the grid."""
        ok = ea._preflight_baseline_coverage("training_code_beams2d", [{}], 1)
        assert ok is False
        out = capsys.readouterr().out
        assert "conditions" in out
        # Must NOT invent an unactionable path from the missing values.
        assert "seedNone" not in out

    def test_a_non_numeric_seed_is_reported_not_crashed(self, ea, capsys):
        """baseline_mmd tolerates a malformed seed by returning None; the preflight
        must not turn that into a traceback while sorting."""
        prompts = self._prompts(("cgan_cnn_2d", "not-a-number"))
        assert (
            ea._preflight_baseline_coverage("training_code_beams2d", prompts, 1)
            is False
        )
        assert "not-a-number" in capsys.readouterr().out
