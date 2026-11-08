"""Parametric CAD agent: designs parts as specs that our builder turns into solids.

Chat only. The supervisor builds it only while ``cad_agent_enabled()``, which
is never in a benchmark run, and sets ``conversation_id`` before each
delegation, so its tools see only that conversation's parts.
"""

from __future__ import annotations

import importlib
import logging
import threading

from src.agents.base_agent import BaseAgent
from src.cad import EDIT_MODE_SETTING, edit_mode
from src.cad.store import PartStore
from src.tools.cad_tools import create_cad_tools
from src.tools.human_input import ask_human_for_clarification
from src.utils.prompts import get_cad_agent_system_prompt

logger = logging.getLogger(__name__)


def _warm_up() -> None:
    """Import build123d ahead of the first part, which would otherwise wait ~1.5 s for it."""
    try:
        importlib.import_module("build123d")
    except ImportError:
        logger.warning("build123d could not be imported", exc_info=True)


class CADAgent(BaseAgent):
    """Agent that creates and edits parametric parts."""

    def __init__(
        self,
        model_name: str | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        store: PartStore | None = None,
    ):
        """Initialize the CAD agent.

        Args:
            model_name: Name of the LLM model to use (defaults to config.llm_model)
            temperature: Model temperature (defaults to config.llm_temperature)
            seed: Random seed for model (defaults to config.llm_seed)
            store: Where parts are kept; the chat's database when left out.
        """
        # Both must exist before super().__init__, which calls _create_tools().
        self.conversation_id: str | None = None
        self._store = store
        super().__init__(model_name=model_name, temperature=temperature, seed=seed)
        threading.Thread(target=_warm_up, name="build123d-import", daemon=True).start()

    @property
    def store(self) -> PartStore:
        if self._store is None:
            from src.ui.database import DatabaseManager  # noqa: PLC0415

            self._store = PartStore(DatabaseManager())
        return self._store

    @property
    def edit_mode(self) -> str:
        """How the agent's edits land, "apply" or "propose": the user's setting.

        Read from the database on every edit, so a change on Settings applies to
        the agent's next call without rebuilding it.
        """
        return edit_mode(self.store.db.get_setting(EDIT_MODE_SETTING, "apply"))

    def _create_tools(self) -> list:
        return [*create_cad_tools(self), ask_human_for_clarification]

    def _get_system_prompt(self) -> str:
        return get_cad_agent_system_prompt()
