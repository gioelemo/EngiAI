"""
Message processing and formatting functions for the Streamlit UI.

Handles message formatting, display, and special content extraction.
"""

import base64
import re

import streamlit as st
from langchain_core.messages import AIMessage, ToolMessage
from st_copy import copy_button

from src.ui.activity import render_activity
from src.ui.cad_card import render_cad_cards
from src.ui.charts import render_charts
from src.ui.chat_management import get_db
from src.ui.media_display import (
    display_image,
    display_log_file,
    display_response_media,
    display_slurm_file,
    display_step,
    display_stl,
    find_images_in_text,
    find_log_files_in_text,
    find_slurm_files_in_text,
    find_step_files_in_text,
    find_stl_files_in_text,
)
from src.ui.streaming import stream_text
from src.utils.response_recovery import is_answer_failure
from src.utils.response_text import (
    CUT_OFF_NOTE,
    answer_cut_off,
    answer_refusal,
    extract_suggested_prompts,
    refusal_note,
    response_text,
)

# Constants
MIN_AI_RESPONSE_LENGTH = 100  # Minimum AI response length before showing CLI output


def fix_latex_delimiters(text: str) -> str:
    """Fix LaTeX delimiters to be Streamlit-compatible.

    Converts \\( \\) to $ $ and \\[ \\] to $$ $$ for proper rendering.

    Args:
        text: Text that may contain LaTeX with incorrect delimiters

    Returns:
        Text with fixed LaTeX delimiters
    """
    # Replace display math: \[ ... \] with $$ ... $$
    text = re.sub(r"\\\[(.*?)\\\]", r"$$\1$$", text, flags=re.DOTALL)

    # Replace inline math: \( ... \) with $ ... $
    text = re.sub(r"\\\((.*?)\\\)", r"$\1$", text, flags=re.DOTALL)

    # Also handle single bracket/paren versions that might appear
    text = re.sub(
        r"\[\s*([^]]*?)\s*\](?=\s|$|[.,;!?])",
        lambda m: (
            f"${m.group(1)}$"
            if any(
                c in m.group(1)
                for c in ["\\frac", "\\sum", "\\int", "=", "+", "-", "*", "/", "^", "_"]
            )
            else m.group(0)
        ),
        text,
    )

    return text


def _extract_messages_from_list(
    new_messages: list,
) -> tuple[AIMessage | None, list[ToolMessage]]:
    """Extract final AI message and tool outputs from message list.

    Args:
        new_messages: List of messages from agent

    Returns:
        Tuple of (final AI message, list of tool messages)
    """
    final_message = None
    tool_outputs = []

    for message in new_messages:
        if isinstance(message, ToolMessage):
            tool_outputs.append(message)
        elif isinstance(message, AIMessage):
            has_content = message.content and str(message.content).strip()
            has_tool_calls = hasattr(message, "tool_calls") and message.tool_calls
            # A refusal often has no text at all, and is still the answer: skipped,
            # the turn showed nothing.
            is_answer = has_content or answer_refusal(message) is not None
            if is_answer and not has_tool_calls:
                final_message = message

    return final_message, tool_outputs


def _extract_cli_outputs(tool_outputs: list[ToolMessage]) -> list[str]:
    """Extract CLI command outputs from tool messages.

    Args:
        tool_outputs: List of tool messages

    Returns:
        List of CLI output strings
    """
    cli_outputs = []
    for tool_msg in tool_outputs:
        content = str(tool_msg.content)
        if "Command:" in content and "Exit Code:" in content:
            cli_outputs.append(content)
    return cli_outputs


def _truncate_output(output: str, max_length: int = 3000) -> str:
    """Truncate output if it exceeds max length.

    Args:
        output: Output string to truncate
        max_length: Maximum length before truncation

    Returns:
        Truncated output string
    """
    if len(output) > max_length:
        return output[:max_length] + "\n\n... (output truncated)"
    return output


def _format_cli_outputs(cli_outputs: list[str]) -> list[str]:
    """Format CLI outputs as code blocks.

    Args:
        cli_outputs: List of CLI output strings

    Returns:
        List of formatted code blocks
    """
    formatted = []
    for output in cli_outputs:
        truncated = _truncate_output(output)
        formatted.append(f"```\n{truncated}\n```")
    return formatted


def _process_ai_response(
    final_message: AIMessage, cli_outputs: list[str]
) -> tuple[list[str], list[str]]:
    """Process AI message and optionally include CLI outputs.

    Args:
        final_message: The final AI message
        cli_outputs: List of CLI output strings

    Returns:
        Tuple of (response parts, suggested prompts)
    """
    full_response = response_text(final_message.content)

    cleaned_response, suggested_prompts = extract_suggested_prompts(full_response)
    cleaned_response = extract_and_display_validation_warnings(cleaned_response)

    response_parts = [cleaned_response] if cleaned_response else []
    # Say why an answer is missing or ends early, instead of an empty or
    # silently truncated reply.
    refusal = answer_refusal(final_message)
    if refusal is not None:
        response_parts.append(refusal_note(refusal))
    elif answer_cut_off(final_message):
        response_parts.append(CUT_OFF_NOTE)

    # Add CLI outputs if AI response is too short
    if cli_outputs and (
        is_answer_failure(final_message)
        or len(cleaned_response.strip()) < MIN_AI_RESPONSE_LENGTH
    ):
        response_parts.extend(_format_cli_outputs(cli_outputs))

    return response_parts, suggested_prompts


def extract_and_display_validation_warnings(response_text: str) -> str:
    """Extract validation warnings from response and display them as Streamlit warnings.

    Args:
        response_text: The response text that may contain validation warnings

    Returns:
        Response text with validation warnings removed (they'll be shown separately)
    """
    # --- Pattern 1: Check for the highly structured "CRITICAL" block ---
    pattern_structured = (
        r"={60,}\n🚨 \*\*CRITICAL: Resource Allocation Review\*\*\n={60,}.*?={60,}"
    )
    match_structured = re.search(pattern_structured, response_text, re.DOTALL)

    if match_structured:
        validation_block = match_structured.group(0)

        # Extract the issues
        issues_match = re.search(
            r"\*\*Issues Found:\*\*\n(.*?)(?=\n\*\*💡|={60})",
            validation_block,
            re.DOTALL,
        )
        recommendations_match = re.search(
            r"\*\*💡 Recommendations:\*\*\n(.*?)(?=\n={60})",
            validation_block,
            re.DOTALL,
        )

        # Display as Streamlit error
        error_message = "### 🚨 Resource Allocation Warning\n\n"

        if issues_match:
            issues_text = issues_match.group(1).strip()
            error_message += "**Issues Found:**\n" + issues_text + "\n\n"

        if recommendations_match:
            rec_text = recommendations_match.group(1).strip()
            error_message += "**💡 Recommendations:**\n" + rec_text + "\n\n"

        error_message += (
            "⚠️ **The script was generated despite exceeding recommended limits.**\n"
        )
        error_message += "⚠️ **Please review and adjust resources before submitting.**"

        st.error(error_message)

        # Remove the validation block from response text
        response_text = response_text.replace(validation_block, "").strip()
        return re.sub(r"\n{3,}", "\n\n", response_text)  # Return cleaned text

    # --- UPDATED: Pattern 2: Check for various unstructured warning blocks ---

    # Define start markers (case-insensitive)
    start_markers = [
        r"Important Validation Notes:",  # <-- ADDED THIS
        r"Important Warnings:",
        r"However, there are important notes and validation warnings:",
        r"Resource Validation/Warnings:",
        r"Resource Allocation Warning",
    ]

    # Define end markers (lookahead, case-insensitive)
    end_markers = [
        r"Generated SLURM Script \(shortened for clarity",  # <-- ADDED THIS
        r"File Location:",  # <-- ADDED THIS
        r"SLURM Script File:",
        r"SLURM Script \(saved to",
        r"The script below is valid",
        r"Example SLURM Script \(view below\):",
        r"##",  # Next markdown heading
        r"\n\nLet me know if",
        r"\n\nIf you want to correct",
        r"\n\nPlease reduce the GPU count",  # Add another common follow-up
    ]

    pattern_unstructured = (
        r"((?:{}).*?)"  # Start: Match any of the start markers
        r"(?={})"  # End: Lookahead for any of the end markers
    ).format("|".join(start_markers), "|".join(end_markers))

    match_unstructured = re.search(
        pattern_unstructured, response_text, re.DOTALL | re.IGNORECASE
    )

    if match_unstructured:
        validation_block = match_unstructured.group(1).strip()

        # Clean up the extracted block for display
        # Remove the introductory line itself to avoid redundancy
        warning_content = re.sub(
            "|".join(start_markers),
            "",
            validation_block,
            flags=re.IGNORECASE,
        ).strip()

        # Format it nicely for the warning box
        warning_msg = f"⚠️ **Resource Allocation Warning**\n\n{warning_content}"

        # Display it as a Streamlit warning
        st.warning(warning_msg)

        # Remove the validation block from the original response text
        response_text = response_text.replace(validation_block, "").strip()

        # Clean up potential double newlines
        response_text = re.sub(r"\n{3,}", "\n\n", response_text)

        return response_text

    # If no patterns matched, return the original text
    return response_text


def format_and_display_messages(
    new_messages: list, use_streaming: bool = False
) -> tuple[str, list[str]]:
    """Format and display new messages from the agent.

    Displays the final AI response and any relevant tool outputs (like CLI command results).
    This keeps the UI clean while showing important execution results.

    Args:
        new_messages: List of new messages to display
        use_streaming: Whether to use streaming display for text responses (default: False)

    Returns:
        Tuple of (formatted response string, list of suggested prompts)
    """
    # Extract messages
    final_message, tool_outputs = _extract_messages_from_list(new_messages)
    cli_outputs = _extract_cli_outputs(tool_outputs)

    suggested_prompts: list[str] = []
    response_parts: list[str] = []

    # Process based on what we have
    if final_message:
        response_parts, suggested_prompts = _process_ai_response(
            final_message, cli_outputs
        )
    elif cli_outputs:
        response_parts = _format_cli_outputs(cli_outputs)

    # Display if we have content
    combined_response = "\n\n".join(response_parts)
    if combined_response:
        if use_streaming:
            st.write_stream(stream_text(combined_response))
        else:
            st.markdown(combined_response)
        display_response_media(combined_response)
        return combined_response, suggested_prompts

    return "", suggested_prompts


def _display_uploaded_files(message: dict, message_idx: int) -> None:
    """Display uploaded files (images and PDFs) from user messages.

    Args:
        message: Message dictionary
        message_idx: Index of the message for unique keys
    """
    if not message.get("images"):
        return

    for file_data in message["images"]:
        file_type = file_data.get("type", "")
        file_name = file_data.get("name", "file")

        if file_type == "application/pdf":
            # Display PDF as a download link
            pdf_bytes = base64.b64decode(file_data["data"])
            st.download_button(
                label=f"📄 {file_name}",
                data=pdf_bytes,
                file_name=file_name,
                mime="application/pdf",
                key=f"pdf_{message_idx}_{file_name}",
            )
        else:
            # Display as image
            img_bytes = base64.b64decode(file_data["data"])
            st.image(img_bytes, width=400)


def _display_media_files(message: dict, message_idx: int) -> None:
    """Display media files referenced in message content.

    Args:
        message: Message dictionary
        message_idx: Index of the message for unique keys
    """
    # Display images referenced in text (file paths)
    images = find_images_in_text(message["content"])
    for img_path in images:
        display_image(img_path, button_key_prefix=f"msg_{message_idx}_img")

    # Display STL files
    stl_files = find_stl_files_in_text(message["content"])
    for idx, stl_path in enumerate(stl_files):
        display_stl(stl_path, idx, button_key_prefix=f"msg_{message_idx}_stl")

    # Display STEP files (download only)
    for step_path in find_step_files_in_text(message["content"]):
        display_step(step_path, button_key_prefix=f"msg_{message_idx}_step")

    # Display SLURM scripts
    slurm_files = find_slurm_files_in_text(message["content"])
    for slurm_path in slurm_files:
        display_slurm_file(slurm_path, button_key_prefix=f"msg_{message_idx}_slurm")

    # Display log files (.err and .out)
    log_files = find_log_files_in_text(message["content"])
    for log_path in log_files:
        display_log_file(log_path, button_key_prefix=f"msg_{message_idx}_log")


# Container format stored on a message -> the MIME type st.audio needs. Note
# mp3 maps to audio/mpeg, not audio/mp3. Every VoiceProvider.audio_format in
# src/ui/voices.py must be a key here.
AUDIO_MIME_TYPES = {
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "ogg": "audio/ogg",
    "flac": "audio/flac",
}


def _display_audio(message: dict, message_idx: int) -> None:
    """Display audio player if message has audio.

    Args:
        message: Message dictionary
        message_idx: Index of the message for unique keys
    """
    audio = message.get("audio")
    if not audio or not audio.get("data"):
        return

    # Decode base64 to bytes
    try:
        audio_bytes = base64.b64decode(audio["data"])
    except Exception as e:
        st.error(f"Failed to decode audio: {e}")
        return

    # Messages stored before the format field existed are MP3.
    audio_format = audio.get("format", "mp3")
    mime_type = AUDIO_MIME_TYPES.get(audio_format, f"audio/{audio_format}")

    # Show indicators
    if message.get("role") == "user" and audio.get("transcribed"):
        st.caption("🎤 Voice message (transcribed)")
    elif message.get("role") == "assistant":
        from src.ui.voices import get_provider  # noqa: PLC0415

        # Prefer the voice this message was actually synthesised with. Older
        # messages predate that field, so fall back to the active provider's
        # default rather than a hardcoded ElevenLabs name, which used to
        # caption OpenAI audio as "George".
        provider = get_provider(st.session_state.get("voice_provider"))
        voice_name = (
            audio.get("voice")
            or st.session_state.get("voice_selected")
            or provider.default_voice
        )
        st.caption(f"🔊 {voice_name}")

    # Auto-play for latest assistant message only when it's a newly generated message
    # Not when switching chats or loading history
    is_latest = message_idx == len(st.session_state.get("messages", [])) - 1
    is_switching_chat = st.session_state.get("_switching_chat", False)
    auto_play = (
        message.get("role") == "assistant"
        and is_latest
        and st.session_state.get("voice_auto_play", False)
        and not is_switching_chat
    )

    st.audio(audio_bytes, format=mime_type, autoplay=auto_play)


def _display_suggested_prompts(message: dict, message_idx: int) -> None:
    """Display suggested prompts for assistant messages.

    Args:
        message: Message dictionary
        message_idx: Index of the message for unique keys
    """
    if message["role"] != "assistant" or not message.get("suggested_prompts"):
        return

    suggestions = message["suggested_prompts"]
    if not suggestions:
        return

    key = f"hist_suggestion_{message_idx}"
    st.pills(
        ":material/lightbulb: Suggested next steps",
        suggestions,
        key=key,
        on_change=_send_suggestion,
        args=(key,),
    )


def _send_suggestion(key: str) -> None:
    """Send the chosen suggestion as the next message.

    A pill is a one-off action here, not a choice to keep, so it is cleared:
    left selected, it would stay highlighted, and choosing it again would not
    register as a change.
    """
    suggestion = st.session_state.get(key)
    st.session_state[key] = None
    if suggestion:
        st.session_state.selected_suggestion = suggestion


def _render_feedback(message: dict) -> None:
    """Thumbs up/down under an answer, saved to its database row.

    Keyed by the row id, not the position in the chat: positions repeat across
    conversations, so a positional key would carry one chat's rating over to
    another's answer. Only answers that recorded their model are rated: a
    rating is only useful if it says which model it is about, and the rest
    (canned replies, answers from before ratings existed) cannot.
    """
    message_id = message.get("id")
    if message_id is None or not message.get("model"):
        return
    key = f"feedback_{message_id}"
    st.feedback(
        "thumbs",
        key=key,
        default=message.get("feedback"),
        on_change=_save_feedback,
        args=(message, key),
    )


def _save_feedback(message: dict, key: str) -> None:
    """Store a rating change; clicking the chosen thumb again clears it."""
    rating = st.session_state.get(key)
    message["feedback"] = rating
    get_db().set_message_feedback(message["id"], rating)


def display_message(message: dict, message_idx: int = 0) -> None:
    """Display a single message in the chat interface.

    Args:
        message: Dictionary with 'role' and 'content' keys (and optionally 'suggested_prompts')
        message_idx: Index of the message in the chat history for unique keys
    """
    with st.chat_message(message["role"]):
        # Extract text from content (handle both string and structured dict formats)
        raw_content = message["content"]
        if isinstance(raw_content, dict):
            # Google models return {'type': 'text', 'text': '...', 'extras': {...}}
            content = raw_content.get("text", str(raw_content))
        elif isinstance(raw_content, list):
            # Handle list of content blocks
            text_parts = []
            for item in raw_content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text_parts.append(item.get("text", ""))
                elif isinstance(item, str):
                    text_parts.append(item)
            content = "\n".join(text_parts) if text_parts else str(raw_content)
        else:
            content = str(raw_content)

        # Fix LaTeX delimiters before displaying
        content = fix_latex_delimiters(content)

        # For assistant messages, also clean any suggestions block from content
        if message["role"] == "assistant":
            cleaned_content, _ = extract_suggested_prompts(content)
            content = cleaned_content

        # What the run that produced this answer did, collapsed above it
        if message["role"] == "assistant":
            render_activity(message.get("activity"), message_idx)

        # Display text content
        st.markdown(content)

        # Convergence of any optimization behind the answer
        if message["role"] == "assistant":
            render_charts(message.get("charts"))

        # The parts the answer made or changed
        if message["role"] == "assistant":
            render_cad_cards(message.get("cad"), message_idx)

        # Copy and rate buttons after content for assistant messages
        if message["role"] == "assistant":
            with st.container(
                horizontal=True, gap="small", vertical_alignment="center"
            ):
                # Use Streamlit-style copy button
                copy_button(
                    content,
                    icon="st",  # Use Streamlit's native icon style
                    tooltip="Copy message",
                    copied_label="Copied!",
                    key=f"copy_msg_{message_idx}",
                )
                _render_feedback(message)

        # Display all file types
        _display_uploaded_files(message, message_idx)
        _display_media_files(message, message_idx)
        _display_audio(message, message_idx)
        _display_suggested_prompts(message, message_idx)
