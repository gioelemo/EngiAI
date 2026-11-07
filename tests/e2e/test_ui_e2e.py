"""Playwright e2e tests for the parts of the UI that need a real browser.

**Scope is now deliberately narrow.** This file held 57 tests; 40 of them
asserted widget defaults, static copy or a file suffix, none of which a browser
adds anything to, and each of which charged a page load for the privilege. Those moved to Streamlit's own AppTest harness in
`tests/test_ui/test_settings_apptest.py` and `tests/test_ui/test_home_apptest.py`,
where they run in-process in seconds and, unlike this suite, gate a PR.

What is left is what AppTest genuinely cannot reach:

* the whiteboard, which is a custom component inside an iframe
* the browser tab title, set by `st.set_page_config` with no element-tree analogue
* routing and the sidebar chrome, which live in `streamlit_app` rather than in a
  page function
* the chat page, which cannot be loaded by AppTest at all today: `from_file`
  trips a circular import (`chat` imports `streamlit_app`, which imports `chat`),
  and `from_function` fails on globals the function's module does not own. Both
  need code moved in `src/ui/`, so these stay here until that happens.

Before adding a test here, check whether it belongs in one of the AppTest modules
instead. The rule of thumb: if the assertion would hold against the element tree,
it does not need Chromium.

Reach for `wait_for_app_idle` rather than `wait_for_load_state("networkidle")` --
see its docstring in `conftest.py` for why the latter is the wrong primitive for
a websocket-driven app.

All tests here are auto-marked `e2e` and `slow` by conftest.py.

Run locally:
    pip install -e ".[test]" && playwright install chromium
    pytest tests/e2e/ -v --headed    # watch in browser
    pytest tests/e2e/ -v             # headless
"""

from __future__ import annotations

import contextlib
import re
from pathlib import Path

import pytest

with contextlib.suppress(ImportError):
    from playwright.sync_api import Page, expect

from src.utils.input_rules import (
    HOSTNAME_MESSAGE,
    QUOTED_PATH_MESSAGE,
    WANDB_NAME_MESSAGE,
)
from tests.e2e.conftest import wait_for_app_idle


@pytest.mark.e2e
class TestStreamlitUI:
    """Full-browser smoke tests for the EngiAI UI."""

    # ── page identity ──────────────────────────────────────────────────────────

    def test_page_title(self, live_page: Page) -> None:
        """Browser tab title must contain 'Engineer'."""
        expect(live_page).to_have_title(re.compile("Engineer", re.IGNORECASE))

    def test_sidebar_new_chat_button_visible(self, live_page: Page) -> None:
        """The '+ New Chat' button must be visible in the sidebar."""
        sidebar = live_page.locator("[data-testid='stSidebar']")
        expect(sidebar.get_by_text("+ New Chat")).to_be_visible()

    def test_sidebar_width_locked_when_expanded(self, live_page: Page) -> None:
        """The app's CSS must lock the expanded sidebar at 300px.

        Streamlit's sidebar already opens at 300px but can be dragged anywhere
        from 200 to 600; the app's rule sets min and max to 300 so it cannot.
        Asserting the width would therefore pass with the rule gone. The rule
        keys off a Streamlit DOM attribute, so it breaks silently when Streamlit
        moves one: 1.66 replaced the sidebar's `aria-expanded` with
        `data-collapsed`. The attribute check names that cause if it recurs.
        """
        sidebar = live_page.locator("[data-testid='stSidebar']")
        expect(sidebar).to_have_attribute("data-collapsed", "false")
        expect(sidebar).to_have_css("min-width", "300px")
        expect(sidebar).to_have_css("max-width", "300px")

    # ── home page ──────────────────────────────────────────────────────────────

    def test_the_home_address_opens_home(
        self, page: Page, streamlit_server: str, _clean_app_state: None
    ) -> None:
        """`/home` must open Home at `/`, without a "Page not found" dialog.

        Streamlit serves the default page at the root only, so `/home` reaches
        Home through a hidden page that switches to it (`streamlit_app.main`).
        """
        page.goto(f"{streamlit_server}/home")
        wait_for_app_idle(page)

        expect(
            page.get_by_role("heading", name=re.compile("Getting started"))
        ).to_be_visible()
        expect(page).to_have_url(f"{streamlit_server}/")
        expect(page.get_by_role("dialog")).to_have_count(0)

    def test_home_example_click_sends_it_in_the_chat(self, live_page: Page) -> None:
        """Clicking an example must land on the chat page with the prompt sent.

        The home page only queues the prompt and raises the page-switch flag
        (AppTest covers that); the switch and the send happen in the entry script
        and the chat page, which only a full app run exercises.
        """
        prompt = "What are the most common SLURM commands?"
        live_page.get_by_role("tab", name="HPC").click()
        live_page.get_by_role("button", name=re.compile(re.escape(prompt))).click()
        wait_for_app_idle(live_page)

        expect(
            live_page.get_by_placeholder(re.compile("ask me anything", re.IGNORECASE))
        ).to_be_visible(timeout=10_000)
        # The agent's reply may error with placeholder keys; the user's message
        # appearing is what proves the prompt was sent.
        expect(
            live_page.locator("[data-testid='stChatMessage']").filter(has_text=prompt)
        ).to_be_visible(timeout=10_000)

    # ── chat page ──────────────────────────────────────────────────────────────

    def test_navigate_to_chat_shows_input(self, live_page: Page) -> None:
        """Clicking the Chat nav link must reveal the chat input field."""
        # Click the Chat navigation link in the sidebar
        live_page.locator("[data-testid='stSidebar']").get_by_role(
            "link", name=re.compile("chat", re.IGNORECASE)
        ).click()
        wait_for_app_idle(live_page)

        expect(
            live_page.get_by_placeholder(re.compile("ask me anything", re.IGNORECASE))
        ).to_be_visible()

    def test_chat_input_accepts_text(self, live_page: Page) -> None:
        """Typing into the chat input must update its value."""
        live_page.locator("[data-testid='stSidebar']").get_by_role(
            "link", name=re.compile("chat", re.IGNORECASE)
        ).click()
        wait_for_app_idle(live_page)

        chat_input = live_page.get_by_placeholder(
            re.compile("ask me anything", re.IGNORECASE)
        )
        chat_input.fill("hello world")
        expect(chat_input).to_have_value("hello world")

    def test_send_message_appears_in_history(self, live_page: Page) -> None:
        """Pressing Enter after typing must add a user message bubble to the chat."""
        live_page.locator("[data-testid='stSidebar']").get_by_role(
            "link", name=re.compile("chat", re.IGNORECASE)
        ).click()
        wait_for_app_idle(live_page)

        chat_input = live_page.get_by_placeholder(
            re.compile("ask me anything", re.IGNORECASE)
        )
        chat_input.fill("hello from playwright")
        chat_input.press("Enter")

        # Wait for the user message bubble to appear (agent response may be
        # skipped / errored with placeholder keys — that's acceptable here)
        expect(live_page.locator("[data-testid='stChatMessage']").first).to_be_visible(
            timeout=10_000
        )

    # ── settings page ──────────────────────────────────────────────────────────

    def test_navigate_to_settings_shows_heading(self, live_page: Page) -> None:
        """Clicking the Settings nav link must render a heading on that page."""
        live_page.locator("[data-testid='stSidebar']").get_by_role(
            "link", name=re.compile("settings", re.IGNORECASE)
        ).click()
        wait_for_app_idle(live_page)

        expect(live_page.get_by_role("heading").first).to_be_visible()

    def test_settings_refuse_bad_values_in_the_browser(self, live_page: Page) -> None:
        """A bad value shows its message; a good one clears it.

        The rules run in the browser as JavaScript regular expressions, which
        reject some syntax Python accepts; a pattern that failed to compile
        would let the bad value through and fail here. AppTest only sees that
        each field carries its rule, so this is the one check that it holds.
        """
        live_page.locator("[data-testid='stSidebar']").get_by_role(
            "link", name=re.compile("settings", re.IGNORECASE)
        ).click()
        wait_for_app_idle(live_page)

        def check(label: str, bad: str, good: str, message: str) -> None:
            field = live_page.get_by_label(label, exact=True)
            expect(field).to_be_editable()
            field.fill(bad)
            field.press("Enter")
            expect(live_page.get_by_text(message)).to_be_visible(timeout=10_000)

            field.fill(good)
            field.press("Enter")
            expect(live_page.get_by_text(message)).to_be_hidden(timeout=10_000)

        # The SLURM fields first: they are on the page from the start.
        check("Logs Directory", "~/logs", "$HOME/logs", QUOTED_PATH_MESSAGE)
        check("WandB Project", "my project", "engiopt", WANDB_NAME_MESSAGE)

        # Switching to password auth reruns the page. Typing before that rerun
        # finishes lost the input on a slow CI runner, so wait for the field the
        # rerun reveals instead of for the app to look idle.
        live_page.get_by_role("radio", name="Password Authentication").check(force=True)
        expect(live_page.get_by_label("Hostname", exact=True)).to_be_visible(
            timeout=10_000
        )
        check("Hostname", "bad host", "euler.ethz.ch", HOSTNAME_MESSAGE)

    # ── chat page layout ───────────────────────────────────────────────────────────

    def test_chat_page_shows_whiteboard_heading(self, live_page: Page) -> None:
        """Chat page must display the Whiteboard column heading."""
        live_page.locator("[data-testid='stSidebar']").get_by_role(
            "link", name=re.compile("chat", re.IGNORECASE)
        ).click()
        wait_for_app_idle(live_page)

        expect(
            live_page.get_by_role(
                "heading", name=re.compile("Whiteboard", re.IGNORECASE)
            )
        ).to_be_visible()

    def test_empty_chat_shows_welcome_heading(self, live_page: Page) -> None:
        """A freshly created chat must show the 'Start a conversation' welcome heading."""
        # Create a new chat so we start with an empty message list
        live_page.locator("[data-testid='stSidebar']").get_by_text("+ New Chat").click()
        wait_for_app_idle(live_page)

        expect(
            live_page.get_by_role(
                "heading", name=re.compile("Start a conversation", re.IGNORECASE)
            )
        ).to_be_visible()

    def test_whiteboard_send_button_visible(self, live_page: Page) -> None:
        """The 'Send to Chat' button must be visible on the chat page."""
        live_page.locator("[data-testid='stSidebar']").get_by_role(
            "link", name=re.compile("chat", re.IGNORECASE)
        ).click()
        wait_for_app_idle(live_page)

        expect(
            live_page.get_by_role(
                "button", name=re.compile("Send to Chat", re.IGNORECASE)
            )
        ).to_be_visible()

    # ── whiteboard / excalidraw ────────────────────────────────────────────────────

    def test_whiteboard_iframe_loads_with_canvas(self, live_page: Page) -> None:
        """Excalidraw component must load an iframe containing a visible <canvas>."""
        live_page.locator("[data-testid='stSidebar']").get_by_role(
            "link", name=re.compile("chat", re.IGNORECASE)
        ).click()
        wait_for_app_idle(live_page)

        # Target the Excalidraw iframe specifically (the chat page also contains a
        # streamlit_adjustable_columns iframe, so "iframe" would be ambiguous).
        canvas = (
            live_page.frame_locator("iframe[title*='excalidraw_whiteboard']")
            .locator("canvas")
            .first
        )
        expect(canvas).to_be_visible(timeout=15_000)

    def test_whiteboard_message_input_accepts_text(self, live_page: Page) -> None:
        """The whiteboard message input must accept typed text."""
        live_page.locator("[data-testid='stSidebar']").get_by_role(
            "link", name=re.compile("chat", re.IGNORECASE)
        ).click()
        wait_for_app_idle(live_page)

        msg_input = live_page.get_by_placeholder(
            re.compile("Describe your drawing", re.IGNORECASE)
        )
        msg_input.fill("describe this truss structure")
        expect(msg_input).to_have_value("describe this truss structure")

    def test_send_to_chat_on_an_empty_canvas_warns(self, live_page: Page) -> None:
        """Sending an empty canvas must warn, and leave the page working.

        This branch was unreachable until the component started reporting an
        empty export as ``png=None`` inside a truthy payload: the trigger flag
        is consumed before the component renders, so the old falsy return
        arrived a rerun too late to tell "empty" from "nothing happened", and
        pressing the button did nothing at all.

        The unit tests cover the handshake against a mocked component; this is
        the only place it is checked against the real one.
        """
        live_page.locator("[data-testid='stSidebar']").get_by_role(
            "link", name=re.compile("chat", re.IGNORECASE)
        ).click()
        wait_for_app_idle(live_page)

        live_page.get_by_role(
            "button", name=re.compile("Send to Chat", re.IGNORECASE)
        ).click()
        wait_for_app_idle(live_page)

        expect(
            live_page.get_by_text(re.compile("canvas is empty", re.IGNORECASE))
        ).to_be_visible(timeout=15_000)

        # ...and the rerun left the page responsive rather than crashing.
        expect(
            live_page.get_by_placeholder(re.compile("ask me anything", re.IGNORECASE))
        ).to_be_visible(timeout=10_000)

    # ── sidebar management ────────────────────────────────────────────────────────

    def test_sidebar_css_has_no_dead_rules(self, live_page: Page) -> None:
        """Every rule in the sidebar CSS must parse and match something.

        Streamlit renames its DOM between releases, and a rule aimed at an old
        name stops working without any error: by 1.66 seven of fourteen rules
        here were dead (`[data-testid="column"]` is now `stColumn`; the nav
        from `st.navigation` has no `.stPageLink`; one used `:contains()`,
        which is not CSS at all and was dropped). A browser is the only place
        that can tell, so this fails the first run after such an upgrade.
        """
        report = live_page.evaluate(
            """() => {
              const style = [...document.querySelectorAll('style')]
                .find(s => s.textContent.includes('Chat list rows'));
              if (!style) return {missing: true};
              const written = [...style.textContent
                  .replace(/\\/\\*[\\s\\S]*?\\*\\//g, '')
                  .matchAll(/([^{}]+?)\\s*\\{/g)].map(m => m[1].trim());
              const parsed = [...style.sheet.cssRules].map(r => r.selectorText);
              // :hover only applies under the pointer; test what it attaches to.
              const unmatched = parsed.filter(
                sel => document.querySelectorAll(sel.replace(/:hover/g, '')).length === 0);
              return {missing: false, written: written.length, parsed: parsed.length, unmatched};
            }"""
        )

        assert not report["missing"], "sidebar style block not found"
        assert report["parsed"] == report["written"], (
            "the browser dropped invalid rules from the sidebar CSS"
        )
        assert report["unmatched"] == [], "sidebar CSS rules that match nothing"

    def test_deleting_a_chat_asks_first(
        self, two_chats: dict[str, str], live_page: Page
    ) -> None:
        """Delete opens a confirmation; Cancel keeps the chat, Delete removes it.

        The confirmation's buttons are only clickable in a browser: AppTest
        reruns the whole script, which closes a dialog a menu opened.
        """
        sidebar = live_page.locator("[data-testid='stSidebar']")
        row = sidebar.get_by_role("button", name="Beam study", exact=True)
        menu = sidebar.locator(f".st-key-menu_{two_chats['Beam study']} button").first

        menu.click()
        live_page.get_by_role("menuitem", name="Delete").click()
        dialog = live_page.get_by_role("dialog")
        expect(dialog).to_contain_text("Beam study and all its messages")
        dialog.get_by_role("button", name="Cancel").click()
        wait_for_app_idle(live_page)
        expect(dialog).to_have_count(0)
        expect(row).to_be_visible()

        menu.click()
        live_page.get_by_role("menuitem", name="Delete").click()
        dialog.get_by_role("button", name="Delete").click()
        wait_for_app_idle(live_page)
        expect(dialog).to_have_count(0)
        expect(row).to_have_count(0)
        expect(
            sidebar.get_by_role("button", name="Photonics run", exact=True)
        ).to_be_visible()

    def test_renaming_a_chat_from_its_menu(
        self, two_chats: dict[str, str], live_page: Page
    ) -> None:
        """Enter in the rename dialog saves, closes it, and relabels the row."""
        sidebar = live_page.locator("[data-testid='stSidebar']")
        sidebar.locator(f".st-key-menu_{two_chats['Beam study']} button").first.click()
        live_page.get_by_role("menuitem", name="Rename").click()

        name = live_page.get_by_role("dialog").get_by_label("Name")
        name.fill("Cantilever study")
        name.press("Enter")
        wait_for_app_idle(live_page)

        expect(live_page.get_by_role("dialog")).to_have_count(0)
        expect(
            sidebar.get_by_role("button", name="Cantilever study", exact=True)
        ).to_be_visible()
        expect(
            sidebar.get_by_role("button", name="Beam study", exact=True)
        ).to_have_count(0)

    def test_rating_an_answer_is_saved_and_totalled(
        self,
        answered_chat: dict[str, int | str],
        e2e_db_path: Path,
        live_page: Page,
    ) -> None:
        """👍 under an answer is stored on its row and counted on Settings."""
        from src.ui.database import DatabaseManager

        sidebar = live_page.locator("[data-testid='stSidebar']")
        sidebar.get_by_role("button", name="Beam study", exact=True).click()
        wait_for_app_idle(live_page)

        thumbs = live_page.locator(f".st-key-feedback_{answered_chat['answer']} button")
        expect(thumbs).to_have_count(2)
        thumbs.first.click()
        wait_for_app_idle(live_page)

        db = DatabaseManager(database_url=f"sqlite:///{e2e_db_path}")
        [_, answer] = db.get_messages(str(answered_chat["chat"]))
        assert answer["feedback"] == 1

        sidebar.get_by_role("link", name=re.compile("settings", re.IGNORECASE)).click()
        wait_for_app_idle(live_page)
        expect(live_page.get_by_text("1 rated answer")).to_be_visible()

    def test_chat_search_filters_while_typing(self, live_page: Page) -> None:
        """The chat list filters as you type, without Enter.

        `live=True` commits after a short typing pause; AppTest feeds values
        directly, so only a browser shows that no Enter is needed.
        """
        sidebar = live_page.locator("[data-testid='stSidebar']")
        rows = sidebar.locator("[class*='st-key-chat_'] button")
        expect(rows.first).to_be_visible()
        search = sidebar.get_by_placeholder("Search chats")

        search.fill("no chat is called this")  # fill types, it never presses Enter
        expect(sidebar.get_by_text("No chats match")).to_be_visible(timeout=10_000)
        expect(rows).to_have_count(0)

        search.fill("")
        expect(rows.first).to_be_visible(timeout=10_000)

    def test_new_chat_creates_sidebar_entry(self, live_page: Page) -> None:
        """After clicking '+ New Chat', the sidebar must show a chat entry."""
        sidebar = live_page.locator("[data-testid='stSidebar']")
        sidebar.get_by_text("+ New Chat").click()
        wait_for_app_idle(live_page)

        # The active newly-created chat always appears in the sidebar history
        expect(
            sidebar.get_by_role(
                "button", name=re.compile("New Chat", re.IGNORECASE)
            ).first
        ).to_be_visible()

    # ── navigation + settings ─────────────────────────────────────────────────────

    def test_navigate_to_wandb_report(self, live_page: Page) -> None:
        """Clicking the W&B Report nav link must render the page."""
        live_page.locator("[data-testid='stSidebar']").get_by_role(
            "link", name=re.compile("W&B", re.IGNORECASE)
        ).click()
        wait_for_app_idle(live_page)

        expect(live_page.get_by_role("heading").first).to_be_visible()

    def test_sidebar_chat_click_navigates_to_chat(self, live_page: Page) -> None:
        """Clicking a chat entry in the sidebar navigates to the chat page."""
        sidebar = live_page.locator("[data-testid='stSidebar']")

        # Navigate to settings so we are NOT on the chat page
        sidebar.get_by_role("link", name=re.compile("settings", re.IGNORECASE)).click()
        wait_for_app_idle(live_page)

        # Chat title buttons have key=f"chat_{chat_id}" which Streamlit exposes
        # as a CSS class st-key-chat_{chat_id}. Match any of them.
        chat_entry = sidebar.locator("[class*='st-key-chat_'] button").first
        expect(chat_entry).to_be_visible(timeout=10_000)
        chat_entry.scroll_into_view_if_needed()
        chat_entry.click()
        wait_for_app_idle(live_page)

        # Clicking the active chat entry triggers navigation to the chat page
        expect(
            live_page.get_by_placeholder(re.compile("ask me anything", re.IGNORECASE))
        ).to_be_visible(timeout=10_000)

    # ══════════════════════════════════════════════════════════════════════════════
    # Per-widget settings tests
    # ══════════════════════════════════════════════════════════════════════════════

    # ── 3D Viewer ─────────────────────────────────────────────────────────────────

    def test_chat_page_welcome_caption_visible(self, live_page: Page) -> None:
        """Empty chat must show the welcome caption beneath the start heading."""
        live_page.locator("[data-testid='stSidebar']").get_by_text("+ New Chat").click()
        wait_for_app_idle(live_page)

        expect(
            live_page.get_by_text(
                re.compile("engineering design, optimization", re.IGNORECASE)
            )
        ).to_be_visible(timeout=10_000)

    def test_chat_page_voice_icon_absent_when_disabled(self, live_page: Page) -> None:
        """When voice is disabled (default), the chat input must not show the mic icon."""
        live_page.locator("[data-testid='stSidebar']").get_by_role(
            "link", name=re.compile("chat", re.IGNORECASE)
        ).click()
        wait_for_app_idle(live_page)

        # With voice disabled the placeholder is the base text without " 🎤"
        chat_input = live_page.get_by_placeholder(
            re.compile("Ask me anything about engineering design", re.IGNORECASE)
        )
        expect(chat_input).to_be_visible()
        # Placeholder must NOT contain the microphone emoji added when voice is on
        expect(chat_input).not_to_have_attribute("placeholder", re.compile("🎤"))
