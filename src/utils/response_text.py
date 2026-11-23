"""Shared user-visible response parsing, independent of Streamlit."""

import re
from typing import Any


def extract_suggested_prompts(response: str) -> tuple[str, list[str]]:
    """Extract suggested prompts from the response.

    Args:
        response: The full response text

    Returns:
        Tuple of (cleaned_response, list of suggested prompts)
    """
    # Pattern to match suggested prompts block with proper backticks
    pattern = r"```suggested_prompts\s*(.*?)\s*```"
    match = re.search(pattern, response, re.DOTALL | re.IGNORECASE)

    # Fallback: Check for malformed suggested_prompts without backticks
    # This handles cases where LLM outputs "suggested_prompts" without code fences
    if not match:
        # Pattern 1: Multi-line format (each suggestion on new line)
        fallback_pattern_multiline = r"suggested_prompts\s*\n((?:.*?\n)+?)(?=\n\n|\Z)"
        fallback_match = re.search(
            fallback_pattern_multiline, response, re.DOTALL | re.IGNORECASE
        )

        if fallback_match:
            # Extract suggestions from malformed block
            suggestions_text = fallback_match.group(1)
            # Try to parse line-by-line format (newline separated)
            lines = [
                line.strip() for line in suggestions_text.split("\n") if line.strip()
            ]

            # Filter out lines that look like markdown formatting or are too short
            min_length = 3
            suggestions = [
                line
                for line in lines
                if len(line) > min_length
                and not line.startswith("#")
                and not line.startswith("*")
            ]

            if suggestions:
                # Remove the malformed block from response
                cleaned_response = response.replace(fallback_match.group(0), "").strip()
                cleaned_response = re.sub(r"\n{3,}", "\n\n", cleaned_response)
                return cleaned_response, suggestions

        # Pattern 2: Single-line format (all on same line after "suggested_prompts")
        fallback_pattern_inline = r"suggested_prompts\s+(.*?)(?=\n\n|\Z)"
        fallback_match_inline = re.search(
            fallback_pattern_inline, response, re.DOTALL | re.IGNORECASE
        )

        if fallback_match_inline:
            suggestions_text = fallback_match_inline.group(1)
            # Split by newlines to get individual suggestions
            lines = [
                line.strip() for line in suggestions_text.split("\n") if line.strip()
            ]

            min_length = 3
            suggestions = [
                line
                for line in lines
                if len(line) > min_length
                and not line.startswith("#")
                and not line.startswith("*")
            ]

            if suggestions:
                # Remove the malformed block from response
                cleaned_response = response.replace(
                    fallback_match_inline.group(0), ""
                ).strip()
                cleaned_response = re.sub(r"\n{3,}", "\n\n", cleaned_response)
                return cleaned_response, suggestions

        # No suggestions found at all
        return response, []

    # Extract the suggestions
    suggestions_text = match.group(1)
    suggestions = [s.strip() for s in suggestions_text.split("---") if s.strip()]

    # Remove the suggestions block from the response
    cleaned_response = re.sub(pattern, "", response, flags=re.DOTALL | re.IGNORECASE)

    # Strategy: Look for any paragraph that contains bullet points matching our suggestions
    # This is more aggressive but effective
    for suggestion in suggestions:
        # Escape special regex characters in the suggestion
        escaped_suggestion = re.escape(suggestion)
        # Remove any lines that contain this exact suggestion
        # This catches bullet points like "- Visualize the beam" or "* Visualize the beam"
        cleaned_response = re.sub(
            rf"^\s*[-•*]\s*{escaped_suggestion}\s*$",
            "",
            cleaned_response,
            flags=re.MULTILINE | re.IGNORECASE,
        )

    # Also remove common header patterns that introduce suggestions
    patterns_to_remove = [
        # "Would you like to:" followed by newlines/bullets
        r"(?:Would you like to|Let me know (?:if you (?:want|would like) to|your next step)|Alternatively|You (?:can|could|may))[:\s]*\n+(?:\s*[-•*]\s*[^\n]*\n+)*",
        # "Next steps:" or similar followed by newlines/bullets
        r"(?:Next steps?|Suggested (?:actions?|steps?|next steps?)|What'?s next\??)[:\s]*\n+(?:\s*[-•*]\s*[^\n]*\n+)*",
        # Standalone paragraph with only bullets (after we removed the matching ones)
        r"\n{2,}\s*(?:[-•*]\s*\n+)*\s*\n{2,}",
    ]

    for pattern_to_remove in patterns_to_remove:
        cleaned_response = re.sub(
            pattern_to_remove,
            "\n\n",
            cleaned_response,
            flags=re.MULTILINE | re.IGNORECASE,
        )

    # Clean up excessive newlines
    cleaned_response = re.sub(r"\n{3,}", "\n\n", cleaned_response)
    cleaned_response = cleaned_response.strip()

    return cleaned_response, suggestions


def response_text(content: Any) -> str:
    """Normalize model text blocks without exposing hidden reasoning blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text", ""))
    if isinstance(content, list):
        return "\n".join(
            item if isinstance(item, str) else str(item.get("text", ""))
            for item in content
            if isinstance(item, str)
            or (isinstance(item, dict) and item.get("type") == "text")
        )
    return ""


def visible_response_text(content: Any) -> str:
    """Apply the same suggestion removal used to render a chat response."""
    return extract_suggested_prompts(response_text(content))[0].strip()


# --- Answers the model did not finish normally -------------------------------------
#
# The chat adds one of these notes under such an answer. A note is part of the
# saved text, so a reopened chat still shows it; the model's own history keeps
# its message as the provider sent it.

CUT_OFF_NOTE = (
    "_This answer stopped at the model's length limit, so it may be incomplete. "
    "Ask it to continue._"
)


def refusal_note(reason: str) -> str:
    """The note shown when the model declined to answer, with its reason if it gave one."""
    if reason:
        return f"_The model declined to answer: {reason}_"
    return (
        "_The model declined to answer this request and gave no reason. "
        "Rephrasing it may help._"
    )


def answer_refusal(message: Any) -> str | None:
    """Why the model declined to answer: its reason, "" when it gave none, or None.

    langchain-core 1.7.5 reports a provider's refusal as a standard ``refusal``
    content block: OpenAI's refusal text, or a Gemini safety stop with the
    provider's ``finish_message``. An older core has neither, so OpenAI's raw
    ``refusal`` field and a normalized finish reason of ``refusal`` count too.
    """
    try:
        blocks = message.content_blocks
    except Exception:  # a content shape core cannot translate
        blocks = []
    for block in blocks:
        if isinstance(block, dict) and block.get("type") == "refusal":
            return str(block.get("refusal") or "")
    if raw := message.additional_kwargs.get("refusal"):
        return str(raw)
    metadata = message.response_metadata or {}
    if metadata.get("normalized_finish_reason") == "refusal":
        return str(metadata.get("finish_message") or "")
    return None


def answer_cut_off(message: Any) -> bool:
    """Whether the provider stopped the answer at its length limit.

    Gemini and OpenAI both report this as a normalized finish reason of
    ``length`` (Gemini's raw ``MAX_TOKENS``, OpenAI's ``length``).
    """
    return (message.response_metadata or {}).get("normalized_finish_reason") == "length"
