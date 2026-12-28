"""
Tests for config module.

Tests configuration loading and validation.
"""

import importlib
import logging
import os
from unittest.mock import patch

import pytest

import config as config_module
from config import Config, get_setting_from_db


@pytest.fixture(autouse=True)
def _restore_config_singleton():
    """Rebuild `config.config` from the real environment after every test here.

    `importlib.reload(config_module)` below runs inside a `patch.dict` on the
    environment, but reload rebinds the module-level `config` singleton for the
    whole session while the patch only restores `os.environ`. The mocked values
    therefore outlived the test that set them: anything later in the session
    reading `config.search_provider` saw `"tavily"` rather than the real
    default, which is how a settings test asserting the keyless provider failed
    in the full suite while passing on its own.

    Reloading once more after the patch has exited puts the singleton back.
    """
    yield
    importlib.reload(config_module)


@pytest.mark.unit
def test_config_loads_from_env():
    """Test that config loads from environment variables."""
    with patch.dict(
        "os.environ",
        {
            "OPENAI_API_KEY": "test-key-123",
            "TAVILY_API_KEY": "test-tavily-key",
            "GOOGLE_API_KEY": "test-google-key",
            "HPC_HOST_ALIAS": "test-cluster",
            "SEARCH_PROVIDER": "tavily",
        },
    ):
        # Reload config to pick up mocked env vars
        importlib.reload(config_module)
        # Access the config object from the reloaded module
        config = config_module.config

        assert config.openai_api_key == "test-key-123"
        assert config.tavily_api_key == "test-tavily-key"
        assert config.google_api_key == "test-google-key"
        assert config.hpc_host_alias == "test-cluster"
        assert config.search_provider == "tavily"


@pytest.mark.unit
def test_config_has_required_attributes():
    """Test that config object has all required attributes."""
    config = config_module.config

    # Test that required attributes exist (may be empty strings)
    assert hasattr(config, "openai_api_key")
    assert hasattr(config, "tavily_api_key")
    assert hasattr(config, "google_api_key")
    assert hasattr(config, "hpc_host_alias")
    assert hasattr(config, "search_provider")
    assert hasattr(config, "search_available")
    assert hasattr(config, "llm_model")
    assert hasattr(config, "llm_model_labels")
    assert hasattr(config, "llm_router_temperature")
    assert hasattr(config, "llm_temperature")
    assert isinstance(config.llm_model, str)
    assert isinstance(config.llm_model_labels, dict)
    assert isinstance(config.llm_router_temperature, float)
    assert isinstance(config.llm_temperature, float)


@pytest.mark.unit
def test_config_llm_defaults():
    """Test that LLM config has sensible defaults."""
    config = config_module.config

    # Model should be a string
    assert isinstance(config.llm_model, str)
    assert len(config.llm_model) > 0
    assert config.llm_model_options[0] == config.llm_model

    # Temperature should be a float
    assert isinstance(config.llm_temperature, float)
    assert 0.0 <= config.llm_temperature <= 2.0
    assert isinstance(config.llm_router_temperature, float)
    assert 0.0 <= config.llm_router_temperature <= 2.0

    # HPC host should have a default
    assert isinstance(config.hpc_host_alias, str)


@pytest.mark.unit
def test_config_parses_llm_model_options_with_default_first():
    """The UI allow-list is ordered, deduplicated, and includes the default."""
    with patch("config.load_dotenv"):
        with patch.dict(
            "os.environ",
            {
                "LLM_MODEL": "ollama:fast",
                "LLM_MODEL_OPTIONS": "ollama:balanced, ollama:fast, ollama:complex",
            },
            clear=True,
        ):
            cfg = Config()

    assert cfg.llm_model_options == [
        "ollama:fast",
        "ollama:balanced",
        "ollama:complex",
    ]


@pytest.mark.unit
def test_config_parses_optional_router_model():
    """A dedicated router model is optional and whitespace-normalized."""
    with patch("config.load_dotenv"):
        with patch.dict(
            "os.environ", {"LLM_ROUTER_MODEL": " ollama:fast "}, clear=True
        ):
            cfg = Config()

    assert cfg.llm_router_model == "ollama:fast"


@pytest.mark.unit
def test_config_parses_model_labels_and_router_temperature():
    """Deployment labels and routing temperature are configurable."""
    with patch("config.load_dotenv"):
        with patch.dict(
            "os.environ",
            {
                "LLM_MODEL_LABELS": '{"ollama:fast":"Fast", "openai:gpt":"Cloud"}',
                "LLM_ROUTER_TEMPERATURE": "0.2",
            },
            clear=True,
        ):
            cfg = Config()

    assert cfg.llm_model_labels == {
        "ollama:fast": "Fast",
        "openai:gpt": "Cloud",
    }
    assert cfg.llm_router_temperature == 0.2


@pytest.mark.unit
@pytest.mark.parametrize(
    "environment,message",
    [
        ({"LLM_MODEL_LABELS": "[]"}, "LLM_MODEL_LABELS"),
        ({"LLM_MODEL_LABELS": '{"ollama:fast":""}'}, "LLM_MODEL_LABELS"),
        ({"LLM_ROUTER_TEMPERATURE": "2.1"}, "LLM_ROUTER_TEMPERATURE"),
    ],
)
def test_config_rejects_invalid_model_ui_settings(environment, message):
    """Invalid deployment UI settings fail clearly during startup."""
    with patch("config.load_dotenv"):
        with patch.dict("os.environ", environment, clear=True):
            with pytest.raises(ValueError, match=message):
                Config()


@pytest.mark.unit
def test_config_validation_missing_llm_keys_warns(caplog):
    """Test that config logs a warning when neither OPENAI_API_KEY nor GOOGLE_API_KEY is set."""
    with patch("config.load_dotenv"):
        with patch.dict("os.environ", {"TAVILY_API_KEY": "test-key"}, clear=True):
            with caplog.at_level(logging.WARNING, logger="config"):
                cfg = Config()
    assert cfg.openai_api_key == ""
    assert cfg.google_api_key == ""
    assert any(
        "OPENAI_API_KEY" in msg or "GOOGLE_API_KEY" in msg for msg in caplog.messages
    )


@pytest.mark.unit
def test_config_validation_missing_tavily_key_warns(caplog):
    """Tavily opt-in warns when its API key is missing."""
    with patch("config.load_dotenv"):
        with patch.dict(
            "os.environ",
            {"OPENAI_API_KEY": "test-key", "SEARCH_PROVIDER": "tavily"},
            clear=True,
        ):
            with caplog.at_level(logging.WARNING, logger="config"):
                cfg = Config()
    assert cfg.tavily_api_key == ""
    assert any("TAVILY_API_KEY" in msg for msg in caplog.messages)


@pytest.mark.unit
def test_config_validation_missing_google_key_no_llm_warning(caplog):
    """Test that no LLM warning is emitted when at least one LLM key (Google) is present."""
    with patch("config.load_dotenv"):
        with patch.dict("os.environ", {"GOOGLE_API_KEY": "test-key"}, clear=True):
            with caplog.at_level(logging.WARNING, logger="config"):
                Config()
    assert not any(
        "OPENAI_API_KEY" in msg and "GOOGLE_API_KEY" in msg for msg in caplog.messages
    )


@pytest.mark.unit
def test_config_defaults_to_keyless_duckduckgo(caplog):
    """Missing Tavily credentials do not disable the default search provider."""
    with patch("config.load_dotenv"):
        with patch.dict("os.environ", {}, clear=True):
            with caplog.at_level(logging.WARNING, logger="config"):
                cfg = Config()
    assert cfg.search_provider == "duckduckgo"
    assert cfg.search_available is True
    assert any(
        "OPENAI_API_KEY" in msg or "GOOGLE_API_KEY" in msg for msg in caplog.messages
    )
    assert not any("TAVILY_API_KEY" in msg for msg in caplog.messages)


@pytest.mark.unit
def test_config_rejects_unknown_search_provider():
    """Search provider typos fail at startup instead of silently disabling search."""
    with patch("config.load_dotenv"):
        with patch.dict(
            "os.environ",
            {"LLM_MODEL": "ollama:test", "SEARCH_PROVIDER": "unknown"},
            clear=True,
        ):
            with pytest.raises(ValueError, match="SEARCH_PROVIDER"):
                Config()


@pytest.mark.unit
def test_config_tavily_is_unavailable_without_key():
    """The Tavily backend requires its API key."""
    with patch("config.load_dotenv"):
        with patch.dict(
            "os.environ",
            {"LLM_MODEL": "ollama:test", "SEARCH_PROVIDER": "tavily"},
            clear=True,
        ):
            cfg = Config()
    assert cfg.search_available is False


@pytest.mark.unit
def test_config_sets_environment_variables():
    """Test that config sets environment variables for compatibility."""
    with patch.dict(
        "os.environ",
        {
            "OPENAI_API_KEY": "test-openai",
            "TAVILY_API_KEY": "test-tavily",
            "GOOGLE_API_KEY": "test-google",
        },
        clear=True,
    ):
        config = Config()

        # Verify env vars are set
        assert os.environ["OPENAI_API_KEY"] == "test-openai"
        assert os.environ["TAVILY_API_KEY"] == "test-tavily"
        assert os.environ["GOOGLE_API_KEY"] == "test-google"


@pytest.mark.unit
def test_config_property_slurm_email_user():
    """Test slurm_email_user property with database fallback."""
    with patch.dict(
        "os.environ",
        {
            "OPENAI_API_KEY": "test-key",
            "TAVILY_API_KEY": "test-key",
            "GOOGLE_API_KEY": "test-key",
        },
        clear=True,
    ):
        config = Config()
        email = config.slurm_email_user

        assert isinstance(email, str)
        # Should get from database or use empty string default
        assert email == ""


@pytest.mark.unit
def test_config_property_slurm_project_path():
    """Test slurm_project_path property with database fallback."""
    with patch.dict(
        "os.environ",
        {
            "OPENAI_API_KEY": "test-key",
            "TAVILY_API_KEY": "test-key",
            "GOOGLE_API_KEY": "test-key",
        },
        clear=True,
    ):
        config = Config()
        project_path = config.slurm_project_path

        assert isinstance(project_path, str)
        assert len(project_path) > 0
        # Should use default value from database or hardcoded default
        assert project_path == "$HOME/EngiOpt"


@pytest.mark.unit
def test_config_property_hf_home_remote():
    """Test hf_home_remote property with database fallback."""
    with patch.dict(
        "os.environ",
        {
            "OPENAI_API_KEY": "test-key",
            "TAVILY_API_KEY": "test-key",
            "GOOGLE_API_KEY": "test-key",
        },
        clear=True,
    ):
        config = Config()
        hf_home = config.hf_home_remote

        assert isinstance(hf_home, str)
        assert len(hf_home) > 0
        # Should use default value from database or hardcoded default
        assert hf_home == "$SCRATCH/models"


@pytest.mark.unit
def test_config_property_hf_datasets_cache_remote():
    """Test hf_datasets_cache_remote property with database fallback."""
    with patch.dict(
        "os.environ",
        {
            "OPENAI_API_KEY": "test-key",
            "TAVILY_API_KEY": "test-key",
            "GOOGLE_API_KEY": "test-key",
        },
        clear=True,
    ):
        config = Config()
        datasets_cache = config.hf_datasets_cache_remote

        assert isinstance(datasets_cache, str)
        assert len(datasets_cache) > 0
        # Should use default value from database or hardcoded default
        assert datasets_cache == "$SCRATCH/datasets"


@pytest.mark.unit
def test_config_temperature_parsing():
    """Test that temperature is correctly parsed as float."""
    with patch.dict(
        "os.environ",
        {
            "OPENAI_API_KEY": "test-key",
            "TAVILY_API_KEY": "test-key",
            "GOOGLE_API_KEY": "test-key",
            "LLM_TEMPERATURE": "0.5",
        },
        clear=True,
    ):
        config = Config()

        assert config.llm_temperature == 0.5
        assert isinstance(config.llm_temperature, float)


@pytest.mark.unit
def test_config_seed_parsing():
    """Test that seed is correctly parsed as integer or None."""
    with patch.dict(
        "os.environ",
        {
            "OPENAI_API_KEY": "test-key",
            "TAVILY_API_KEY": "test-key",
            "GOOGLE_API_KEY": "test-key",
            "LLM_SEED": "42",
        },
        clear=True,
    ):
        config = Config()
        assert config.llm_seed == 42
        assert isinstance(config.llm_seed, int)


@pytest.mark.unit
def test_config_seed_none_when_unset():
    """Test that seed defaults to None when not set."""
    with patch("config.load_dotenv"):
        with patch.dict(
            "os.environ",
            {
                "OPENAI_API_KEY": "test-key",
                "TAVILY_API_KEY": "test-key",
                "GOOGLE_API_KEY": "test-key",
            },
            clear=True,
        ):
            config = Config()
            assert config.llm_seed is None


@pytest.mark.unit
def test_config_seed_validation_negative():
    """Test that config raises ValueError for negative seed."""
    with patch("config.load_dotenv"):
        with patch.dict(
            "os.environ",
            {
                "OPENAI_API_KEY": "test-key",
                "TAVILY_API_KEY": "test-key",
                "GOOGLE_API_KEY": "test-key",
                "LLM_SEED": "-1",
            },
            clear=True,
        ):
            with pytest.raises(ValueError, match="must be a non-negative integer"):
                Config()


@pytest.mark.unit
def test_config_seed_validation_invalid_string():
    """Test that config raises ValueError for invalid seed string."""
    with patch("config.load_dotenv"):
        with patch.dict(
            "os.environ",
            {
                "OPENAI_API_KEY": "test-key",
                "TAVILY_API_KEY": "test-key",
                "GOOGLE_API_KEY": "test-key",
                "LLM_SEED": "not-a-number",
            },
            clear=True,
        ):
            with pytest.raises(ValueError, match="must be an integer"):
                Config()


@pytest.mark.unit
def test_get_setting_from_db_fallback():
    """Test get_setting_from_db returns default when database fails."""
    # DatabaseManager is imported inside get_setting_from_db to avoid circular imports
    with patch("src.ui.database.DatabaseManager") as mock_db:
        # Simulate database error
        mock_db.return_value.get_setting.side_effect = Exception("DB error")

        result = get_setting_from_db("test_key", "default_value")

        assert result == "default_value"


@pytest.mark.unit
def test_config_wandb_configuration():
    """Test WandB configuration loading."""
    with patch.dict(
        "os.environ",
        {
            "OPENAI_API_KEY": "test-key",
            "TAVILY_API_KEY": "test-key",
            "GOOGLE_API_KEY": "test-key",
            "WANDB_ENTITY": "test-entity",
            "WANDB_REPORT_URL": "https://wandb.ai/test",
        },
        clear=True,
    ):
        config = Config()

        assert config.wandb_entity == "test-entity"
        assert config.wandb_report_url == "https://wandb.ai/test"


SKIP_FLAGS = {
    "skip_mcp": "SKIP_MCP",
    "skip_mmore": "SKIP_MMORE",
    "skip_search": "SKIP_SEARCH",
    "skip_arxiv": "SKIP_ARXIV",
    "skip_slurm_email": "SKIP_SLURM_EMAIL",
}


@pytest.mark.unit
@pytest.mark.parametrize(("attribute", "variable"), SKIP_FLAGS.items())
def test_skip_flags_follow_the_environment(monkeypatch, attribute, variable):
    """A SKIP_* property is read on every access, not stored at start-up.

    The eval harness sets these after the config singleton is built, and
    changes SKIP_ARXIV and SKIP_SEARCH between problems in one process.
    """
    config = Config()

    monkeypatch.delenv(variable, raising=False)
    assert getattr(config, attribute) is False
    monkeypatch.setenv(variable, "TRUE")
    assert getattr(config, attribute) is True
    monkeypatch.setenv(variable, "false")
    assert getattr(config, attribute) is False
    monkeypatch.setenv(variable, "1")
    assert getattr(config, attribute) is False


@pytest.mark.unit
def test_skip_flags_are_read_only_in_config():
    """Code asks ``config`` for a SKIP_* switch and never parses one itself.

    Each place used to repeat ``os.getenv(...).lower() == "true"``, so a new
    reader could spell the test differently and disagree with the others.
    Setting a switch (``os.environ[...] = ...``) is not a read.
    """
    import re
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    tracked = subprocess.run(
        ["git", "ls-files", "src", "benchmarks", "scripts"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\n")
    read = re.compile(r"""(getenv|environ\.get)\(\s*["']SKIP_""")

    offenders = [
        f"{name}:{number}"
        for name in tracked
        if name.endswith(".py")
        for number, line in enumerate(
            (root / name).read_text(encoding="utf-8").splitlines(), start=1
        )
        if read.search(line)
    ]

    assert offenders == []
