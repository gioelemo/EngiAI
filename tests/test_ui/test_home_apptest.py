"""Home-page content contracts, checked through Streamlit's AppTest harness.

Phase 2 of moving assertions off the browser; see
`test_settings_apptest.py` for why, and `tests/e2e/test_ui_e2e.py` for what
still genuinely needs Chromium.

The home page is a good fit because every one of these tests asserts *static
copy* -- a section heading, an agent card, a capability list. A browser adds
nothing to that and costs a page load each. Nine e2e tests become one run.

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
from typing import TYPE_CHECKING, Any

import pytest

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

    text = _page_text(app)
    assert "Intelligent LLM-Based Agent Routing" in text
    assert "structured LLM output" in text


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
        ("Supervisor", "capability questions"),
    ],
)
@pytest.mark.unit
def test_home_page_advertises_each_agent(
    home_app: AppTestType, agent: str, blurb: str
) -> None:
    """Every routed agent must have a card, with its description intact.

    The browser suite spot-checked three of the eight (Engineering, HPC, ArXiv),
    one page load apiece. Parametrising covers all eight, and asserts the blurb
    as well as the name -- so dropping an agent from the routing table, or
    gutting its description, both fail here. The agent list is the one thing on
    this page that tracks real behaviour, since it mirrors what the supervisor
    can route to.
    """
    app = home_app.run()

    text = _page_text(app)
    assert agent in text, f"no card for {agent}"
    assert blurb in text, f"{agent} card lost its description ({blurb!r})"


@pytest.mark.unit
def test_home_page_shows_getting_started_with_examples(
    home_app: AppTestType,
) -> None:
    """Getting Started must point at the Chat page and offer example queries."""
    app = home_app.run()

    text = _page_text(app)
    assert "Getting Started" in text
    assert "Chat" in text
    assert "Example queries" in text


@pytest.mark.unit
def test_home_page_shows_system_information(home_app: AppTestType) -> None:
    """The architecture summary and capability list must both render."""
    app = home_app.run()

    text = _page_text(app)
    assert "System Information" in text
    assert "Multi-Agent Architecture" in text
    assert "Key Capabilities" in text
