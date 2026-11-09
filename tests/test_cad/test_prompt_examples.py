"""The CAD agent's prompt examples: each is a spec the builder accepts, as written."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("build123d")

from src.cad.builder import build_part
from src.cad.store import PartStore
from src.ui.database import DatabaseManager
from src.utils import prompts

pytestmark = pytest.mark.unit

EXAMPLES = sorted(name for name in vars(prompts) if name.startswith("_CAD_EXAMPLE_"))


def _thin_beam():
    """A half beam with supports too thin for an M6, which the design example pads."""
    beam = np.zeros((50, 100))
    beam[:10, :] = 1
    beam[47:, :] = 1
    beam[:, :10] = 1
    beam[:, 95:] = 1
    return beam


@pytest.mark.parametrize("name", EXAMPLES)
def test_every_example_builds(name):
    store = PartStore(DatabaseManager(database_url="sqlite:///:memory:"))
    design = store.add_design("chat-1", _thin_beam(), "beams2d")
    spec = json.loads(getattr(prompts, name).replace("<id from import_design>", design))

    assert build_part(spec, store).metrics["volume_mm3"] > 0


def test_every_example_is_in_the_prompt():
    prompt = prompts.get_cad_agent_system_prompt()

    assert len(EXAMPLES) == 4
    assert all(getattr(prompts, name) in prompt for name in EXAMPLES)
