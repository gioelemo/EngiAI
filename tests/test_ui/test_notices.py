"""Messages queued before a rerun and shown as toasts on the run after it.

The handlers that use them reran straight after an ``st.success``, which the
rerun discarded every time, and an ``st.toast`` there still lost one time in
ten. ``test_app_shell_apptest.py`` checks that ``main`` drains the queue; these
check the queue itself.
"""

from __future__ import annotations

import pytest

from src.ui import notices
from tests.test_ui.conftest import make_st


@pytest.fixture
def st(monkeypatch):
    st = make_st()
    monkeypatch.setattr(notices, "st", st)
    return st


@pytest.mark.unit
def test_queued_messages_are_toasted_once_in_order(st):
    notices.flash("Deleted 3 file(s)!", icon="✅")
    notices.flash("Credentials cleared.")
    st.toast.assert_not_called()  # nothing shows before the rerun

    notices.show_flashed()
    assert [(c.args[0], c.kwargs["icon"]) for c in st.toast.call_args_list] == [
        ("Deleted 3 file(s)!", "✅"),
        ("Credentials cleared.", None),
    ]

    notices.show_flashed()  # the next run must not repeat them
    assert st.toast.call_count == 2


@pytest.mark.unit
def test_an_empty_queue_shows_nothing(st):
    notices.show_flashed()
    st.toast.assert_not_called()
