"""Settings-page contracts checked through Streamlit's own AppTest harness.

These assertions used to live only in `tests/e2e/`, where they were both wrong
and unstable, and the two problems were independent:

* Wrong, because #425 renamed the streaming widget and flipped two defaults
  without touching the suite. Nothing surfaced it for four months, since
  `e2e.yml` was `workflow_dispatch`-only and the suite is `slow`-marked, so the
  per-PR `pytest -m "not slow"` job deselects it. #454 fixed the assertions.
* Unstable, because driving Streamlit through a browser means waiting on a React
  tree that re-mounts. #455 removed one race (tests resuming mid-rerun on
  `networkidle`), but a swallowed sidebar click survives it: Playwright clicks a
  node Streamlit has replaced, the handler never fires, nothing starts, and the
  test asserts against the page it never left.

AppTest sidesteps the second class entirely rather than mitigating it. It runs
the page function in-process and hands back the element tree, so there is no DOM
to re-mount, no click to swallow and no idle state to poll; `set_value(...).run()`
is synchronous. The whole module runs in roughly the time one browser test needs
to boot, and it is `unit`-marked, so unlike the e2e suite it actually gates a PR.

It is a complement, not a replacement. AppTest never renders, so CSS, the
whiteboard's custom component and real navigation still need the browser suite —
see `tests/e2e/test_ui_e2e.py`.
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

_SETTINGS_PAGE = Path(__file__).resolve().parents[2] / "src" / "ui" / "settings.py"

# The page is a `st.Page(settings.render)` target rather than a standalone
# script, and `render()` runs on import under `__main__` -- which is the name
# AppTest executes it under, so pointing at the file is enough.
_TIMEOUT = 60

_TYPEWRITER_LABEL = "Enable typewriter animation"
_JOB_MONITOR_LABEL = "Job Monitor Refresh (seconds)"


@pytest.fixture
def settings_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """An unrun AppTest for the settings page, backed by a throwaway database.

    `_load_settings_from_db` seeds `st.session_state` from whatever rows exist,
    so a test asserting a *default* has to start from an empty database or it is
    really asserting whatever a previous run persisted. `DatabaseManager` reads
    `DATABASE_URL` when it is constructed, not at import, so redirecting the env
    var here is enough to isolate each test.
    """
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'settings.db'}")
    monkeypatch.setenv("SKIP_MCP", "true")
    monkeypatch.setenv("SKIP_MMORE", "true")
    return AppTest.from_file(str(_SETTINGS_PAGE), default_timeout=_TIMEOUT)


def _checkbox(app: AppTestType, label: str) -> Any:
    """The one checkbox carrying `label`, failing loudly when it is gone.

    Matching on the label is deliberate: the #425 regression was a *rename*, and
    a lookup that silently returned nothing would reproduce the original bug,
    where `/Enable streaming/i` matched no element and an assertion about its
    state passed or failed for the wrong reason.
    """
    matches = [c for c in app.checkbox if c.label == label]
    assert matches, (
        f"no checkbox labelled {label!r}; labels: {[c.label for c in app.checkbox]}"
    )
    return matches[0]


def _labels(elements: Any) -> list[str]:
    return [e.label for e in elements]


@pytest.mark.unit
def test_typewriter_animation_is_off_by_default(settings_app: AppTestType) -> None:
    """The typewriter toggle must start off.

    It replays an already-finished response rather than streaming the model, so
    `DEFAULT_SETTINGS["enable_streaming"]` is False and the feature is opt-in.
    """
    app = settings_app.run()

    assert not app.exception
    assert _checkbox(app, _TYPEWRITER_LABEL).value is False


@pytest.mark.unit
def test_typewriter_animation_can_be_enabled(settings_app: AppTestType) -> None:
    """Toggling the checkbox must take effect on the next run."""
    app = settings_app.run()

    _checkbox(app, _TYPEWRITER_LABEL).set_value(True).run()

    assert not app.exception
    assert _checkbox(app, _TYPEWRITER_LABEL).value is True


@pytest.mark.unit
def test_job_monitor_refresh_defaults_to_60_seconds(
    settings_app: AppTestType,
) -> None:
    """The job-monitor interval must default to 60s on an empty database."""
    app = settings_app.run()

    matches = [n for n in app.number_input if n.label == _JOB_MONITOR_LABEL]
    assert matches, f"number inputs: {_labels(app.number_input)}"
    assert matches[0].value == 60


@pytest.mark.unit
def test_api_usage_reports_the_keyless_search_provider(
    settings_app: AppTestType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the keyless provider the panel must report DuckDuckGo and no credits.

    `_render_search_usage` returns before `_render_tavily_usage` for the keyless
    provider, so "Refresh Usage Stats" is genuinely absent here. The e2e test
    asserted that button and so failed from #425 onward, when `duckduckgo`
    became the default.

    The provider is pinned rather than left to the ambient default on purpose.
    `config` is a session-wide singleton, and `tests/test_config` rebuilds it via
    `importlib.reload`; relying on the default made this test pass alone and fail
    in the full suite.
    """
    import config as config_module

    monkeypatch.setattr(config_module.config, "search_provider", "duckduckgo")

    app = settings_app.run()

    headings = [m.value for m in app.markdown if m.value.startswith("## ")]
    assert any("API Usage Monitor" in h for h in headings), headings
    assert any("Web Search" in h for h in headings), headings
    assert any("DuckDuckGo is enabled" in s.value for s in app.success)
    assert not any("Refresh Usage" in label for label in _labels(app.button))


@pytest.mark.unit
def test_api_usage_shows_tavily_panel_when_configured(
    settings_app: AppTestType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Selecting Tavily must surface its usage panel instead.

    This is the branch the browser suite cannot reach: the provider is fixed for
    the lifetime of the server process the e2e fixture starts, so testing both
    sides there would mean a second server. `config` is a module-level singleton
    built at import, so patch the attribute rather than the environment.
    """
    import config as config_module

    monkeypatch.setattr(config_module.config, "search_provider", "tavily")

    app = settings_app.run()

    assert not app.exception
    assert any("Refresh Usage" in label for label in _labels(app.button))
    assert not any("DuckDuckGo is enabled" in s.value for s in app.success)


@pytest.mark.unit
def test_export_buttons_are_disabled_without_messages(
    settings_app: AppTestType,
) -> None:
    """With no conversation the exports must render as disabled buttons.

    `_render_export_button` switches widget type on `has_messages`: a real
    `st.download_button` when there is something to export, and a disabled
    `st.button` otherwise. Asserting the type is sharper than the e2e check,
    which queried `role=button` and matched either one.
    """
    app = settings_app.run()

    disabled = [b for b in app.button if "Export JSON" in b.label]
    assert disabled, f"buttons: {_labels(app.button)}"
    assert disabled[0].disabled is True
    assert not app.download_button


@pytest.mark.unit
def test_export_buttons_become_downloads_with_messages(
    settings_app: AppTestType,
) -> None:
    """A conversation in session state must turn all three exports into downloads."""
    settings_app.session_state["messages"] = [
        {"role": "user", "content": "optimise a beam"},
        {"role": "assistant", "content": "done"},
    ]

    app = settings_app.run()

    labels = _labels(app.download_button)
    assert any("Export JSON" in label for label in labels), labels
    assert any("Export MD" in label for label in labels), labels
    assert any("Export PDF" in label for label in labels), labels
    assert not any("Export JSON" in label for label in _labels(app.button))
