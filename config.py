"""
Configuration module inspired from https://github.com/SoheylM/agentic-eng-design.
Handles loading of environment variables and configuration settings.
"""

import json
import logging
import os
from typing import Any

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Constants for LLM configuration validation
MIN_TEMPERATURE = 0.0
MAX_TEMPERATURE = 2.0
MIN_SEED = 0
SUPPORTED_SEARCH_PROVIDERS = {"duckduckgo", "tavily"}

# HTTP status codes
HTTP_OK = 200


def get_setting_from_db(key: str, default: Any = None) -> Any:
    """
    Get a setting value from the database.

    Args:
        key: Setting key
        default: Default value if setting not found

    Returns:
        Setting value or default
    """
    try:
        # Import here to avoid circular dependency at runtime
        from src.ui.database import DatabaseManager  # noqa: PLC0415

        db = DatabaseManager()
        return db.get_setting(key, default)
    except Exception as e:
        logger.warning(f"Could not retrieve setting '{key}' from database: {e}")
        return default


class Config:
    """Configuration class for the agentic engineering design system."""

    def __init__(self, env_file: str | None = None):
        """
        Initialize the configuration.

        Args:
            env_file: Optional path to .env file. If None, will look for .env in current directory.
        """
        # Load environment variables
        if env_file:
            load_dotenv(env_file)
        else:
            load_dotenv()

        # MMORE health check cache
        self._mmore_enabled: bool | None = None

        # Required API keys
        self.openai_api_key: str = os.getenv("OPENAI_API_KEY") or ""
        self.tavily_api_key: str = os.getenv("TAVILY_API_KEY") or ""
        self.google_api_key: str = os.getenv("GOOGLE_API_KEY") or ""

        # Web search defaults to DuckDuckGo so a deployment does not require
        # paid search credits. Tavily remains available as an explicit opt-in.
        self.search_provider: str = (
            os.getenv("SEARCH_PROVIDER", "duckduckgo").strip().lower()
        )
        self.search_region: str = os.getenv("SEARCH_REGION", "us-en").strip() or "us-en"
        self.search_timeout_seconds: int = int(
            os.getenv("SEARCH_TIMEOUT_SECONDS", "10")
        )

        # Model configuration
        self.llm_model: str = os.getenv("LLM_MODEL", "openai:gpt-4.1")
        self.llm_model_options: list[str] = self._parse_model_options(
            os.getenv("LLM_MODEL_OPTIONS")
        )
        self.llm_model_labels: dict[str, str] = self._parse_model_labels(
            os.getenv("LLM_MODEL_LABELS")
        )
        router_model = os.getenv("LLM_ROUTER_MODEL", "").strip()
        self.llm_router_model: str | None = router_model or None
        self.llm_router_temperature: float = float(
            os.getenv("LLM_ROUTER_TEMPERATURE", "0.1")
        )
        self.llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.7"))
        self.llm_seed: int | None = self._parse_seed(os.getenv("LLM_SEED"))

        # Ollama-specific configuration
        # num_ctx controls the context window size for Ollama models (default: 32768)
        # Increase this for models that support larger contexts or if hitting context limits
        self.ollama_num_ctx: int = int(os.getenv("OLLAMA_NUM_CTX", "32768"))

        # Validate temperature is in valid range
        if not MIN_TEMPERATURE <= self.llm_temperature <= MAX_TEMPERATURE:
            raise ValueError(
                f"LLM_TEMPERATURE must be between {MIN_TEMPERATURE} and {MAX_TEMPERATURE}, "
                f"got {self.llm_temperature}"
            )
        if not MIN_TEMPERATURE <= self.llm_router_temperature <= MAX_TEMPERATURE:
            raise ValueError(
                "LLM_ROUTER_TEMPERATURE must be between "
                f"{MIN_TEMPERATURE} and {MAX_TEMPERATURE}, "
                f"got {self.llm_router_temperature}"
            )

        # Validate seed if provided
        if self.llm_seed is not None and self.llm_seed < MIN_SEED:
            raise ValueError(
                f"LLM_SEED must be a non-negative integer, got {self.llm_seed}"
            )

        logger.info(
            f"Loaded LLM configuration: model={self.llm_model}, "
            f"temperature={self.llm_temperature}, seed={self.llm_seed}"
        )

        # HPC/SLURM configuration
        self.hpc_host_alias: str = os.getenv("HPC_HOST_ALIAS", "")
        self.hpc_hostname: str = os.getenv("HPC_HOSTNAME", "")
        self.hpc_username: str = os.getenv("HPC_USERNAME", "")

        # Initialize with env vars - database lookups are deferred to avoid circular imports
        self._slurm_email_user: str | None = None
        self._slurm_venv_path: str | None = None
        self._slurm_project_path: str | None = None
        self._hf_home_remote: str | None = None
        self._hf_datasets_cache_remote: str | None = None

        # Weights & Biases configuration
        self.wandb_entity: str = os.getenv("WANDB_ENTITY", "")
        self.wandb_report_url: str = os.getenv("WANDB_REPORT_URL", "")
        self.wandb_personal_project: str = os.getenv("WANDB_PERSONAL_PROJECT", "")
        self.wandb_official_project: str = os.getenv("WANDB_OFFICIAL_PROJECT", "")

        # Weave configuration (for LLM tracing and benchmarking)
        self.use_weave: bool = os.getenv("USE_WEAVE", "false").lower() == "true"
        self.use_weave_chatbot: bool = (
            os.getenv("USE_WEAVE_CHATBOT", "false").lower() == "true"
        )
        self.weave_project: str = os.getenv("WEAVE_PROJECT", "")

        # Database configuration for persistent checkpointing
        self.database_url: str = os.getenv(
            "DATABASE_URL", "sqlite:///data/conversations.db"
        )

        # LangSmith configuration
        self.langchain_tracing = (
            os.getenv("LANGCHAIN_TRACING", "false").lower() == "true"
        )
        self.langchain_endpoint = os.getenv(
            "LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com"
        )
        self.langchain_project = os.getenv("LANGCHAIN_PROJECT")

        # Validate required configuration
        self._validate_config()

        # Set environment variables for compatibility
        self._set_env_vars()

    def _parse_seed(self, seed_str: str | None) -> int | None:
        """Parse seed from environment variable.

        Args:
            seed_str: Seed value from environment

        Returns:
            Integer seed or None if not set

        Raises:
            ValueError: If seed_str is not a valid integer
        """
        if seed_str is None or seed_str.strip() == "":
            return None

        try:
            return int(seed_str)
        except ValueError as e:
            raise ValueError(
                f"LLM_SEED must be an integer or empty, got '{seed_str}'"
            ) from e

    def _parse_model_options(self, options_str: str | None) -> list[str]:
        """Return the selectable model list, keeping the default first."""
        configured = [
            model.strip() for model in (options_str or "").split(",") if model.strip()
        ]
        return list(dict.fromkeys([self.llm_model, *configured]))

    def _parse_model_labels(self, labels_str: str | None) -> dict[str, str]:
        """Parse optional user-facing model labels from a JSON object."""
        if not labels_str or not labels_str.strip():
            return {}
        try:
            labels = json.loads(labels_str)
        except json.JSONDecodeError as exc:
            raise ValueError("LLM_MODEL_LABELS must be a JSON object") from exc
        if not isinstance(labels, dict) or not all(
            isinstance(model, str)
            and bool(model.strip())
            and isinstance(label, str)
            and bool(label.strip())
            for model, label in labels.items()
        ):
            raise ValueError(
                "LLM_MODEL_LABELS must map non-empty model names to non-empty labels"
            )
        return {model.strip(): label.strip() for model, label in labels.items()}

    def _validate_config(self) -> None:
        """Validate that all required configuration is present."""
        if self.search_provider not in SUPPORTED_SEARCH_PROVIDERS:
            supported = ", ".join(sorted(SUPPORTED_SEARCH_PROVIDERS))
            raise ValueError(
                f"SEARCH_PROVIDER must be one of: {supported}; "
                f"got '{self.search_provider}'"
            )
        if self.search_timeout_seconds <= 0:
            raise ValueError("SEARCH_TIMEOUT_SECONDS must be a positive integer")

        # Only warn about missing LLM keys for providers that actually need one.
        # Providers like Ollama run locally and don't require an API key.
        provider = (
            self.llm_model.split(":", 1)[0].lower() if ":" in self.llm_model else ""
        )
        keyed_providers = {"openai", "google_genai", "google", "anthropic"}
        if (
            provider in keyed_providers
            and not self.openai_api_key
            and not self.google_api_key
        ):
            logger.warning(
                "Neither OPENAI_API_KEY nor GOOGLE_API_KEY is set. "
                "At least one LLM provider key is required to run the chatbot "
                f"with LLM_MODEL='{self.llm_model}'. Please set one in your .env file."
            )

        skip_search = os.getenv("SKIP_SEARCH", "false").lower() == "true"
        if (
            self.search_provider == "tavily"
            and not self.tavily_api_key
            and not skip_search
        ):
            logger.warning(
                "SEARCH_PROVIDER is set to Tavily, but TAVILY_API_KEY is not set. "
                "Web search functionality will be unavailable."
            )

    @property
    def search_available(self) -> bool:
        """Whether the configured web-search provider can be used."""
        return self.search_provider == "duckduckgo" or bool(self.tavily_api_key)

    def _set_env_vars(self) -> None:
        """Set environment variables for compatibility with existing code."""
        os.environ["OPENAI_API_KEY"] = self.openai_api_key
        os.environ["TAVILY_API_KEY"] = self.tavily_api_key
        os.environ["GOOGLE_API_KEY"] = self.google_api_key

    @property
    def slurm_email_user(self) -> str:
        """Get SLURM email user from database or use default."""
        if self._slurm_email_user is None:
            self._slurm_email_user = get_setting_from_db("slurm_email_user", "")
        return self._slurm_email_user

    @property
    def slurm_venv_path(self) -> str:
        """Get SLURM venv path from database or use default."""
        if self._slurm_venv_path is None:
            self._slurm_venv_path = get_setting_from_db(
                "slurm_venv_path",
                "~/venvs/engiai",
            )
        return self._slurm_venv_path

    @property
    def slurm_project_path(self) -> str:
        """Get SLURM project path from database or use default."""
        if self._slurm_project_path is None:
            self._slurm_project_path = get_setting_from_db(
                "slurm_project_path", "$HOME/EngiOpt"
            )
        return self._slurm_project_path

    @property
    def hf_home_remote(self) -> str:
        """Get HuggingFace home remote path from database or use default."""
        if self._hf_home_remote is None:
            self._hf_home_remote = get_setting_from_db(
                "hf_home_remote",
                "$SCRATCH/models",
            )
        return self._hf_home_remote

    @property
    def hf_datasets_cache_remote(self) -> str:
        """Get HuggingFace datasets cache remote path from database or use default."""
        if self._hf_datasets_cache_remote is None:
            self._hf_datasets_cache_remote = get_setting_from_db(
                "hf_datasets_cache_remote",
                "$SCRATCH/datasets",
            )
        return self._hf_datasets_cache_remote

    @property
    def mmore_rag_url(self) -> str:
        """Base URL of the MMORE RAG service, without a trailing slash.

        Read from the environment on every access rather than cached in
        ``__init__``: evaluation harnesses mutate ``MMORE_RAG_URL`` after this
        module's singleton ``config`` has already been constructed.
        """
        return os.getenv("MMORE_RAG_URL", "http://localhost:8000").rstrip("/")

    @property
    def canvas_mcp_url(self) -> str:
        """Base URL of the canvas MCP server, without a trailing slash.

        A property rather than a value cached in ``__init__``, for the same
        reason as ``mmore_rag_url``: harnesses mutate the environment after
        this module's singleton ``config`` has been constructed.
        """
        return os.getenv("CANVAS_MCP_URL", "http://localhost:8766").rstrip("/")

    @property
    def cad_tools_enabled(self) -> bool:
        """Whether the engineering agent offers its chat-only CAD tools.

        EVAL_MODE counts as a master switch on top of SKIP_CAD_TOOLS: the
        benchmark harness sets it, and the benchmark must see the tools and
        prompts the paper's runs saw (tests/test_agents/
        test_engineering_tool_surface.py). Read on every access, as
        ``canvas_enabled`` is, because harnesses set the environment after
        this singleton is built.
        """
        return not (
            os.getenv("EVAL_MODE", "false").lower() == "true"
            or os.getenv("SKIP_CAD_TOOLS", "false").lower() == "true"
        )

    @property
    def canvas_enabled(self) -> bool:
        """Whether the whiteboard canvas agent should be wired up.

        SKIP_MCP counts as a master switch on top of SKIP_CANVAS. That is what
        keeps the eval harness, CI and the autouse test fixture working
        untouched -- they already set SKIP_MCP, and none of them wants an agent
        reaching for a canvas server that is not running.
        """
        return not (
            os.getenv("SKIP_CANVAS", "false").lower() == "true"
            or os.getenv("SKIP_MCP", "false").lower() == "true"
        )

    @property
    def mmore_enabled(self) -> bool:
        """Check if MMORE RAG system is enabled and running.

        Returns True only if:
        1. SKIP_MMORE env var is not "true"
        2. MMORE service is actually reachable (health check)

        The result is cached after the first check.
        """
        if self._mmore_enabled is not None:
            return self._mmore_enabled

        # Check if SKIP_MMORE is set to true
        skip_mmore = os.getenv("SKIP_MMORE", "false").lower() == "true"
        if skip_mmore:
            logger.info("MMORE disabled via SKIP_MMORE=true")
            self._mmore_enabled = False
            return False

        # Check if MMORE service is actually running
        try:
            import requests  # noqa: PLC0415

            mmore_url = self.mmore_rag_url
            # GET / is the health route on MMORE's live-retrieval app. Note it
            # does NOT expose /health -- that belongs to the separate `mmore
            # rag` generation server, which this project does not run.
            response = requests.get(f"{mmore_url}/", timeout=5)
            is_healthy = response.status_code == HTTP_OK
            if is_healthy:
                logger.info(f"MMORE service is running at {mmore_url}")
            else:
                logger.warning(
                    f"MMORE service returned status {response.status_code} at {mmore_url}"
                )
            self._mmore_enabled = is_healthy
        except requests.RequestException as e:
            # Only warn if MMORE was actually needed (not explicitly skipped)
            # This prevents noise when running evaluations without RAG
            if not skip_mmore:
                logger.warning(f"MMORE service not reachable: {e}")
            self._mmore_enabled = False
        except ImportError:
            logger.warning("requests library not installed, cannot check MMORE health")
            self._mmore_enabled = False

        return self._mmore_enabled

    def reset_mmore_cache(self) -> None:
        """Reset the MMORE enabled cache to force a fresh health check.

        Call this after changing SKIP_MMORE env var at runtime.
        """
        self._mmore_enabled = None

    def setup_langsmith_tracing(self, project_name: str) -> None:
        """
        Set up LangSmith tracing for a specific project.

        Args:
            project_name: Name of the project to trace in LangSmith
        """
        if not self.langchain_tracing:
            return

        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_ENDPOINT"] = self.langchain_endpoint
        os.environ["LANGCHAIN_PROJECT"] = project_name

    def setup_weave_tracing(self) -> bool:
        """
        Set up Weave tracing for LLM calls and benchmarking.

        Automatically instruments LangChain components for tracing.
        See: https://docs.wandb.ai/weave/guides/integrations/langchain

        Returns:
            True if Weave was successfully initialized, False otherwise.
        """
        if not self.use_weave:
            logger.info("Weave tracing is disabled (USE_WEAVE=false)")
            return False

        try:
            import weave  # noqa: PLC0415

            # Initialize Weave with the configured project
            # This automatically instruments LangChain - no decorators needed
            weave.init(self.weave_project)
            logger.info(
                f"Weave tracing initialized for project: {self.weave_project} "
                "(LangChain auto-instrumentation enabled)"
            )
        except ImportError:
            logger.warning("Weave is not installed. Install with: pip install weave")
            return False
        except Exception:
            logger.exception("Failed to initialize Weave tracing")
            return False
        else:
            return True


# Create a global config instance
config = Config()
