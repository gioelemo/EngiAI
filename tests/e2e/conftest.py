"""
Pytest fixtures for Playwright e2e tests.

`streamlit_server` spawns a fresh Streamlit process on port 8502 (avoids
conflict with the Docker app on 8501), waits for it to be healthy, and tears
it down after the session.  `live_page` wraps pytest-playwright's `page`
fixture and navigates to the running server.

The server is session-scoped because a Streamlit cold start costs seconds and
57 of them would dominate the suite -- but that means every test shares one
database, and the app persists settings and conversations to it. Tests that
assert a default value therefore used to depend on execution order: a test that
toggled streaming, changed the 3D material or sent a message left that state
behind for whatever ran next. It stayed hidden because tests/conftest.py
auto-marks the suite `slow`, so the per-PR job deselects it, and
.github/workflows/e2e.yml was manual-dispatch only until #456.

`_clean_app_state` closes that: it truncates the app's mutable tables before
each test, so every test meets stored defaults regardless of what ran before it.
Resetting the data is enough -- the browser context is function-scoped, so each
test also gets a fresh Streamlit session, and `settings._load_settings_from_db`
seeds `st.session_state` from the database once per session.

Stored state was not the whole story, though. The remaining instability was a
race inside a single test, not leakage between two, so no amount of truncation
addressed it: tests resumed mid-rerun because they waited on `networkidle`,
which says nothing about a websocket-driven app. `wait_for_app_idle` is the
correct primitive and the suite uses it throughout; see its docstring.

An earlier version of this note blamed the shifting failures on
`pytest-randomly`'s seed. That plugin is not installed -- collection order here
is deterministic -- so identical code producing different failures was always
the timing race, never a reshuffle. Do not re-add that explanation.
"""

from __future__ import annotations

import contextlib
import os
import socket
import sqlite3
import subprocess
import time
from pathlib import Path

import pytest
import requests

with contextlib.suppress(ImportError):
    from playwright.sync_api import Page
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

# ── constants ──────────────────────────────────────────────────────────────────

# E2E_PORT moves it, for when something else is already listening on 8502.
_PORT = int(os.environ.get("E2E_PORT", "8502"))
_BASE_URL = f"http://localhost:{_PORT}"
_HEALTH_URL = f"{_BASE_URL}/_stcore/health"
_STARTUP_TIMEOUT = 60  # seconds — Streamlit cold-start can be slow
_SETTLE_TIMEOUT_MS = 5000  # how long wait_for_app_idle lets the network settle
_PROJECT_ROOT = Path(__file__).parent.parent.parent

# Everything the running app writes, children before parents so the delete holds
# whether or not SQLite is enforcing foreign keys. Anything not in this list
# leaks between tests; tests/test_ui/test_database.py checks it names every model.
_MUTABLE_TABLES = (
    "cad_designs",
    "cad_part_events",
    "cad_proposals",
    "cad_part_versions",
    "cad_parts",
    "messages",
    "conversation_states",
    "conversations",
    "settings",
)


# ── helpers ────────────────────────────────────────────────────────────────────


def _wait_for_streamlit(url: str, timeout: int) -> None:
    """Poll the Streamlit health endpoint until 200 OK or timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            resp = requests.get(url, timeout=2)
            if resp.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Streamlit did not become healthy at {url} within {timeout}s")


def wait_for_app_idle(page: Page, *, timeout: int = 30_000) -> None:
    """Block until Streamlit has finished the script run it is in the middle of.

    ``wait_for_load_state("networkidle")`` is the wrong primitive here. Streamlit
    drives reruns over an already-open websocket, so the network goes idle while
    the script is still executing, and a test that only waits on it resumes
    mid-rerun. Measured directly: immediately after the first
    ``stChatMessage`` becomes visible, ``data-test-script-state`` is still
    ``running``.

    That is what made the export assertions flaky rather than merely wrong. A
    chat turn that is still in flight writes its messages back into
    ``st.session_state`` *after* the test has clicked "Clear", so
    ``_render_export_buttons`` re-enables from a non-empty history and
    ``to_be_disabled`` never settles -- a longer timeout cannot help, because the
    end state really is enabled. Waiting on the script state instead removes the
    race at its source.

    Streamlit sets ``data-test-script-state`` to ``running`` or ``notRunning``;
    this waits for the latter, after letting the network settle first so a real
    page navigation is not mistaken for an idle app.

    The settling is capped. Playwright's network-idle event can fail to come back
    after a component's iframe is replaced, as the 3D viewer's is when a part
    changes, with no request left in flight. Uncapped, that hung the part card's
    test for the full 30 s about one run in three.
    """
    with contextlib.suppress(PlaywrightTimeoutError):
        page.wait_for_load_state("networkidle", timeout=_SETTLE_TIMEOUT_MS)
    page.wait_for_selector("[data-test-script-state='notRunning']", timeout=timeout)


def _truncate(db_path: Path, *, attempts: int = 5) -> None:
    """Delete every row the app may have written, retrying a locked database.

    The Streamlit process holds its own connections, so a write in flight can
    make this fail with "database is locked". Between tests the app is idle, so
    a short retry is enough; a persistent lock is a real problem and should
    surface rather than leave state behind.
    """
    if not db_path.exists():
        return  # first test: the app has not created the file yet
    for attempt in range(attempts):
        try:
            with contextlib.closing(sqlite3.connect(db_path, timeout=5)) as conn:
                existing = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    )
                }
                for table in _MUTABLE_TABLES:
                    if table in existing:
                        conn.execute(f"DELETE FROM {table}")
                conn.commit()
        except sqlite3.OperationalError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.2)
        else:
            return


# ── fixtures ───────────────────────────────────────────────────────────────────


@pytest.fixture(scope="session")
def e2e_db_path(tmp_path_factory) -> Path:
    """Path of the SQLite file the app writes to for this session.

    Its own fixture so `_clean_app_state` can reach the same file the server was
    started against, rather than the two agreeing by coincidence.
    """
    return tmp_path_factory.mktemp("e2e_db") / "conversations.db"


@pytest.fixture(scope="session")
def streamlit_server(e2e_db_path: Path):
    """Start a Streamlit process for the e2e session and yield its base URL.

    Uses a temporary SQLite database and fake API keys so the process starts
    without any external services.  LangChain only validates API keys on the
    first model call, not at init, so the UI renders normally.
    """
    tmp_db = e2e_db_path

    # Mirror pyproject.toml pythonpath = [".", "services"] for the subprocess.
    # Without this, `prusa_mcp_server` (in services/) is not importable.
    _services = str(_PROJECT_ROOT / "services")
    _existing = os.environ.get("PYTHONPATH", "")
    _pythonpath = os.pathsep.join(
        p for p in [str(_PROJECT_ROOT), _services, _existing] if p
    )

    env = {
        **os.environ,
        "PYTHONPATH": _pythonpath,
        # Disable optional external integrations
        "SKIP_MCP": "true",
        "SKIP_MMORE": "true",
        "TESTING": "true",
        # Real keys are used if available in the environment; otherwise placeholders
        "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY", "sk-e2e-placeholder"),
        "GOOGLE_API_KEY": os.environ.get("GOOGLE_API_KEY", "fake-google-key"),
        "TAVILY_API_KEY": os.environ.get("TAVILY_API_KEY", "tvly-e2e-placeholder"),
        # Use a temp SQLite file (app falls back to SQLite automatically anyway)
        "DATABASE_URL": f"sqlite:///{tmp_db}",
        # Disable Weave tracing to avoid auth errors with placeholder keys
        "USE_WEAVE": "false",
        "LANGCHAIN_TRACING_V2": "false",
    }

    # Streamlit only logs "Port 8502 is not available" and exits, and the health
    # check below then finds whatever IS listening there: the suite ran against a
    # developer's own app once, with its database and its code.
    with contextlib.closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as probe:
        if probe.connect_ex(("localhost", _PORT)) == 0:
            pytest.fail(
                f"port {_PORT} is already in use, so the e2e app cannot start there "
                "and the tests would run against whatever is listening. Stop it, or "
                "set E2E_PORT to a free port."
            )

    log_path = _PROJECT_ROOT / "streamlit_e2e.log"
    log_file = log_path.open("w")
    proc = subprocess.Popen(
        [
            "streamlit",
            "run",
            "src/ui/streamlit_app.py",
            f"--server.port={_PORT}",
            "--server.headless=true",
            "--server.runOnSave=false",
            "--global.developmentMode=false",
            # Streamlit's usage beacon is a request to an outside server on every
            # run. wait_for_app_idle waits for network idle, so a slow or blocked
            # connection to it timed tests out with nothing wrong in the app.
            "--browser.gatherUsageStats=false",
        ],
        env=env,
        cwd=str(_PROJECT_ROOT),
        stdout=log_file,
        stderr=log_file,
    )

    try:
        _wait_for_streamlit(_HEALTH_URL, timeout=_STARTUP_TIMEOUT)
    except TimeoutError:
        proc.terminate()
        log_file.flush()
        output = log_path.read_text(errors="replace")
        raise TimeoutError(
            f"Streamlit failed to start.\nOutput ({log_path}):\n{output}"
        ) from None

    yield _BASE_URL

    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    log_file.close()


@pytest.fixture
def _clean_app_state(
    streamlit_server: str,  # noqa: ARG001 -- ordering only: the server must have
    #                         started (and created the schema) before we truncate
    e2e_db_path: Path,
) -> None:
    """Clear stored settings and conversations before the test navigates.

    Ordering is the whole point: this must run BEFORE `page.goto`, or the app
    reads the previous test's state into `st.session_state` and the truncation
    has no effect on what is rendered. `live_page` therefore requests it
    explicitly rather than relying on it being autouse.
    """
    _truncate(e2e_db_path)


@pytest.fixture
def two_chats(_clean_app_state: None, e2e_db_path: Path) -> dict[str, str]:
    """Two conversations with a message each, stored before the page loads.

    Request it before ``live_page``: the app lists conversations once, when the
    browser session starts. Returns title -> conversation id.
    """
    from src.ui.database import DatabaseManager

    db = DatabaseManager(database_url=f"sqlite:///{e2e_db_path}")
    ids = {}
    for name in ("Beam study", "Photonics run"):
        ids[name] = db.create_conversation(name)
        db.add_message(ids[name], "user", f"First message of {name}")
    return ids


@pytest.fixture
def answered_chat(_clean_app_state: None, e2e_db_path: Path) -> dict[str, int | str]:
    """A conversation whose answer recorded its model, so it can be rated.

    Request it before ``live_page``, like ``two_chats``. Returns the
    conversation id (``chat``) and the answer's row id (``answer``).
    """
    from src.ui.database import DatabaseManager

    db = DatabaseManager(database_url=f"sqlite:///{e2e_db_path}")
    chat = db.create_conversation("Beam study")
    db.add_message(chat, "user", "Optimize a beam")
    answer = db.add_message(
        chat,
        "assistant",
        "Here is your optimized beam.",
        activity={"summary": "Done", "steps": [], "agents": ["Engineering agent"]},
        model="openai:gpt-4.1",
    )
    return {"chat": chat, "answer": answer}


@pytest.fixture
def live_page(page: Page, streamlit_server: str, _clean_app_state: None) -> Page:
    """Navigate to the running Streamlit app and wait for the first run to finish.

    `wait_for_app_idle` rather than `networkidle` for the same reason the tests
    use it: the websocket is open and quiet while the opening script run is still
    executing, so a fixture that stops at `networkidle` hands back a page whose
    app is mid-render. Every test then starts in a race it usually wins on a fast
    machine and can lose on a slower runner.

    `test_page_title` is the one that actually lost it: `st.set_page_config` runs
    inside the script, so the tab is still Playwright's default "Streamlit" until
    that run completes. It passed locally and failed on CI, which is exactly the
    asymmetry this closes.
    """
    page.goto(streamlit_server)
    wait_for_app_idle(page)
    return page
