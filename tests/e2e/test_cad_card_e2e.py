"""The part card in a browser: change a dimension, Apply, and the card shows your version.

The one thing here AppTest cannot show: the form, its number input and the
3D viewer working together in the page, with the change rerunning the card's
fragment. Everything else about the card is in tests/test_ui/test_cad_card.py.
"""

from __future__ import annotations

import contextlib
import re
from pathlib import Path

import pytest

pytest.importorskip("build123d")

with contextlib.suppress(ImportError):
    from playwright.sync_api import Page, expect

from tests.e2e.conftest import wait_for_app_idle

_BUILD_TIMEOUT = 30_000  # ms


@pytest.fixture
def part_chat(_clean_app_state: None, e2e_db_path: Path):
    """A conversation whose answer made an L-bracket, stored before the page loads."""
    from src.cad.builder import build_part
    from src.cad.files import remove_part_files
    from src.cad.store import Built, By, PartStore
    from src.cad.templates import template_spec
    from src.ui.database import DatabaseManager

    db = DatabaseManager(database_url=f"sqlite:///{e2e_db_path}")
    chat = db.create_conversation("Bracket study")
    store = PartStore(db)
    built = Built.of(build_part(template_spec("l_bracket")))
    part, _ = store.create(chat, built, By("agent"))
    db.add_message(chat, "user", "Design an L-bracket")
    db.add_message(
        chat,
        "assistant",
        "Here is an L-bracket.",
        cad=[{"part_id": part.id, "version": 1}],
    )
    yield {"part": part.id, "store": store}
    remove_part_files([part.id])


@pytest.mark.e2e
def test_changing_a_dimension_in_the_card_makes_the_users_version(
    part_chat: dict, live_page: Page
) -> None:
    sidebar = live_page.locator("[data-testid='stSidebar']")
    sidebar.get_by_role("button", name="Bracket study", exact=True).click()
    wait_for_app_idle(live_page)
    card = live_page.locator(f".st-key-cad_part_{part_chat['part']}")
    # The first card imports build123d and meshes the part: seconds on a runner.
    expect(card.get_by_text("L-bracket · v1")).to_be_visible(timeout=_BUILD_TIMEOUT)

    card.get_by_label("Width (mm)").fill("90")
    card.get_by_role("button", name="Apply").click()
    wait_for_app_idle(live_page)

    expect(card.get_by_text("L-bracket · v2")).to_be_visible(timeout=_BUILD_TIMEOUT)
    expect(card.get_by_text(re.compile(r"^By you · 90 × 50 × 43 mm"))).to_be_visible()  # noqa: RUF001
    version = part_chat["store"].version(part_chat["part"])
    assert (version.version, version.actor) == (2, "user")
    assert version.spec["parameters"]["width"]["value"] == 90
    # Two meshes: the viewer was handed the new geometry's, not the old one again.
    assert len(list((Path("outputs/cad") / part_chat["part"]).glob("*.stl"))) == 2
