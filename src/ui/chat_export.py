"""A conversation as a downloadable file: JSON, Markdown or PDF.

Shared by the Settings page, which exports the open chat, and the sidebar's
chat menu, which exports any chat, so both produce the same files.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from typing import Any

from src.ui.pdf_export import create_pdf_from_conversation

logger = logging.getLogger(__name__)


def sanitize_for_json(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove non-JSON-serializable data like bytes objects."""
    sanitized = []
    for msg in messages:
        msg_copy = msg.copy()
        # Remove or convert bytes objects
        if isinstance(msg_copy.get("content"), list):
            msg_copy["content"] = [
                item
                for item in msg_copy["content"]
                if not isinstance(item.get("audio"), bytes)
            ]
        sanitized.append(msg_copy)
    return sanitized


def to_json(messages: list[dict[str, Any]]) -> str:
    """The messages as indented JSON."""
    try:
        return json.dumps(sanitize_for_json(messages), indent=2)
    except (TypeError, AttributeError):
        # An empty export looks to the user exactly like an empty conversation,
        # so the reason has to land somewhere. The fallback is kept: a download
        # button that errors is worse than one that yields an empty array.
        logger.exception("Could not serialise conversation for JSON export")
        return json.dumps([], indent=2)  # Fallback to empty array


def to_markdown(messages: list[dict[str, Any]]) -> str:
    """The messages as Markdown, one section per message."""
    md_content = "# Chat Export\n\n"
    for msg in messages:
        role = msg.get("role", "unknown").capitalize()
        content = msg.get("content", "")
        md_content += f"## {role}\n\n{content}\n\n---\n\n"
    return md_content


def to_pdf(
    messages: list[dict[str, Any]],
    conversation_name: str,
    created_at: datetime | None = None,
) -> bytes:
    """The messages as a PDF document."""
    return create_pdf_from_conversation(
        conversation_name=conversation_name,
        messages=messages,
        created_at=created_at,
    )


def file_stem(title: str) -> str:
    """A file name for a chat's export, from its title."""
    stem = re.sub(r"[^\w-]+", "_", title).strip("_")
    return stem[:60] or "chat_export"
