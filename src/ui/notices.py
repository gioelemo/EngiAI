"""Messages that must outlive the ``st.rerun()`` right after them.

A handler that changes state usually reruns at once so the page redraws from
it, and the rerun discards what its own run drew: an ``st.success`` just before
it never shows, and an ``st.toast`` shows only if it reaches the browser first
(nine times in ten, measured on Streamlit 1.67). Such a handler queues its
message with :func:`flash` instead, and ``main`` shows the queue as toasts at the
start of the next run.
"""

from __future__ import annotations

import streamlit as st

_QUEUE_KEY = "_flash_messages"


def flash(message: str, icon: str | None = None) -> None:
    """Queue ``message`` to show as a toast on the next run."""
    st.session_state.setdefault(_QUEUE_KEY, []).append((message, icon))


def show_flashed() -> None:
    """Show every queued message as a toast, once."""
    for message, icon in st.session_state.pop(_QUEUE_KEY, []):
        st.toast(message, icon=icon)
