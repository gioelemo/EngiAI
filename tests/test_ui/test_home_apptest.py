"""Home-page content contracts, checked through Streamlit's AppTest harness.

Phase 2 of moving assertions off the browser; see
`test_settings_apptest.py` for why, and `tests/e2e/test_ui_e2e.py` for what
still genuinely needs Chromium.

The home page is a good fit because these tests assert its copy -- a section
heading, an agent card, a capability list -- and what clicking an example puts
in session state. A browser adds nothing to either and costs a page load each.
What does need one -- the page switch itself -- is in `tests/e2e/test_ui_e2e.py`.

**The chat page is deliberately absent.** It cannot be driven this way today,
and the reason is worth recording so nobody re-tries it blind:

* `AppTest.from_file("src/ui/chat.py")` raises `ImportError: cannot import name
  'add_job_to_monitor' from partially initialized module 'src.ui.streamlit_app'`.
  `chat` imports from `streamlit_app`, which imports `chat` back, so running
  `chat.py` *as the entry script* makes the cycle resolve in the wrong order.
  Under the real app `streamlit_app` is the entry point, so the cycle is benign.
* `AppTest.from_function(chat.render)` gets past that and then fails on
  `name 'adjustable_columns' is not defined`, because the function body relies
  on globals its own module does not own.

Both are fixable only by moving code in `src/ui/`, which is a refactor rather
than a test change. Until then the chat page stays in the browser suite.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_args

import pytest

from src.agents.supervisor_agent import RouteDecision
from src.ui.home import _AGENTS, _EXAMPLES

with contextlib.suppress(ImportError):
    from streamlit.testing.v1 import AppTest

if TYPE_CHECKING:
    from streamlit.testing.v1 import AppTest as AppTestType

_HOME_PAGE = Path(__file__).resolve().parents[2] / "src" / "ui" / "home.py"
_TIMEOUT = 120


@pytest.fixture
def home_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """An unrun AppTest for the home page, isolated from the developer's state.

    The page itself persists nothing, but it builds a `DatabaseManager`, which
    reads `DATABASE_URL` when constructed. Pointing it at a throwaway file keeps
    the test off whatever database happens to be configured.
    """
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'home.db'}")
    monkeypatch.setenv("SKIP_MCP", "true")
    monkeypatch.setenv("SKIP_MMORE", "true")
    monkeypatch.setenv("SKIP_CANVAS", "true")
    return AppTest.from_file(str(_HOME_PAGE), default_timeout=_TIMEOUT)


def _page_text(app: AppTestType) -> str:
    """Everything the page wrote, as one blob.

    The agent cards are `st.markdown` with embedded HTML rather than real
    headings, so there is no element type to query -- the browser tests matched
    them with `get_by_role("heading")` only because the markup renders as one.
    """
    return "\n".join(
        [m.value for m in app.markdown]
        + [c.value for c in app.caption]
        + [t.value for t in app.title]
        + [h.value for h in app.header]
        + [h.value for h in app.subheader]
    )


@pytest.mark.unit
def test_home_page_renders_without_error(home_app: AppTestType) -> None:
    """The page must render at all, and say what the app is.

    Replaces an e2e test that asserted only "the first heading is visible",
    which would have passed on a page consisting of the nav chrome alone.
    """
    app = home_app.run()

    assert not app.exception
    assert app.markdown, "home page produced no markdown at all"
    assert any("engineering design assistant" in c.value.lower() for c in app.caption)


@pytest.mark.unit
def test_home_page_explains_agent_routing(home_app: AppTestType) -> None:
    """The routing section must be present and name structured output."""
    app = home_app.run()

    assert "Intelligent LLM-based agent routing" in [s.value for s in app.subheader]
    text = _page_text(app)
    assert "structured LLM output" in text
    assert "capability questions" in text


@pytest.mark.unit
def test_home_page_has_a_card_per_routable_agent() -> None:
    """The cards must cover exactly the agents the supervisor can route to.

    The page lists them by hand, so it drifts when an agent is added: it said
    "7 specialized agents" and left out the whiteboard for as long as that agent
    existed. `RouteDecision` is what the supervisor actually routes with.
    """
    routable = get_args(RouteDecision.model_fields["agent"].annotation)
    agents = [a for a in routable if a.endswith("_agent")]

    assert len(_AGENTS) == len(agents), (
        f"supervisor routes to {len(agents)} agents ({agents}) but the home page "
        f"has {len(_AGENTS)} cards; add or remove one in src/ui/home.py"
    )


@pytest.mark.parametrize(
    ("agent", "blurb"),
    [
        ("Engineering", "topology design"),
        ("RAG", "MMORE multimodal RAG"),
        ("Search", "Web research"),
        ("ArXiv", "Scientific paper search"),
        ("Prusa", "Prusa Connect"),
        ("HPC", "SLURM job submission"),
        ("CLI", "PrusaSlicer"),
        ("Whiteboard", "chat whiteboard"),
    ],
)
@pytest.mark.unit
def test_home_page_advertises_each_agent(
    home_app: AppTestType, agent: str, blurb: str
) -> None:
    """Every routed agent must have a card, with its description intact.

    Asserts the blurb as well as the name, so dropping an agent's card or
    gutting its description both fail here.
    """
    app = home_app.run()

    text = _page_text(app)
    assert agent in text, f"no card for {agent}"
    assert blurb in text, f"{agent} card lost its description ({blurb!r})"
    assert f"{len(_AGENTS)} specialized agents" in text


@pytest.mark.unit
def test_home_page_offers_examples_as_buttons(home_app: AppTestType) -> None:
    """Each example must render as a button, in its tab, naming its agent."""
    app = home_app.run()

    assert "Getting started" in [h.value for h in app.header]
    assert [t.label for t in app.tabs] == list(_EXAMPLES)

    expected = [prompt for examples in _EXAMPLES.values() for prompt, _ in examples]
    buttons = [b for b in app.button if (b.key or "").startswith("example_")]
    assert [b.label for b in buttons] == expected
    for button, (_, agent) in zip(
        buttons,
        [pair for examples in _EXAMPLES.values() for pair in examples],
        strict=True,
    ):
        assert button.help == f"Routed to the {agent} agent"


@pytest.mark.unit
def test_clicking_an_example_starts_a_new_chat_with_it(
    home_app: AppTestType,
) -> None:
    """A click must open a fresh chat, queue the prompt, and ask for the chat page.

    The other half of the hand-off belongs to the entry script and the chat
    page -- `streamlit_app` switches page on `_switch_to_chat_page`, and the chat
    page sends `selected_suggestion` -- so this checks only what the home page
    owes them. The existing chat is a listed-but-unopened one (`hydrated` is
    false), which is a real state and keeps the test off the database.
    """
    home_app.session_state["chats"] = {
        "old": {"id": "old", "title": "Earlier chat", "messages": [], "hydrated": False}
    }
    home_app.session_state["active_chat_id"] = "old"
    home_app.session_state["chat_counter"] = 1
    app = home_app.run()

    button = app.button(key="example_0_0")
    prompt = button.label
    button.click().run()

    assert not app.exception
    assert app.session_state["selected_suggestion"] == prompt
    assert app.session_state["_switch_to_chat_page"] is True
    new_chat = app.session_state["active_chat_id"]
    assert new_chat != "old", "the prompt went into the existing chat"
    assert "old" in app.session_state["chats"], "the existing chat was dropped"
    assert app.session_state["chats"][new_chat]["messages"] == []


@pytest.mark.unit
def test_home_page_shows_system_information(home_app: AppTestType) -> None:
    """The architecture summary and capability list must both render."""
    app = home_app.run()

    assert "System information" in [h.value for h in app.header]
    text = _page_text(app)
    assert "multi-agent architecture" in text
    assert "Key capabilities" in text
