"""Bounded local-model answer recovery that cannot replay tool actions."""

import logging
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, SystemMessage

from src.utils.prompts import strip_suggested_prompts
from src.utils.response_text import visible_response_text

logger = logging.getLogger(__name__)
LOCAL_RESPONSE_FAILURE = "engiai_local_response_failure"


def is_answer_failure(message: AIMessage) -> bool:
    return bool(message.additional_kwargs.get(LOCAL_RESPONSE_FAILURE))


def _failure() -> AIMessage:
    return AIMessage(
        content="No readable answer after one retry. Prior tool actions are not undone; "
        "check their results before retrying.",
        additional_kwargs={LOCAL_RESPONSE_FAILURE: True},
    )


def recover_local_response(
    response: AIMessage,
    messages: list[AnyMessage],
    *,
    model_name: str,
    answer_model: Any,
    allow_tools: bool,
) -> AIMessage:
    """Retry once using the unbound model; never return a retry's tool calls."""
    if not allow_tools:
        kwargs = dict(response.additional_kwargs)
        kwargs.pop("function_call", None)
        kwargs.pop("tool_calls", None)
        response = response.model_copy(
            update={
                "tool_calls": [],
                "invalid_tool_calls": [],
                "additional_kwargs": kwargs,
            }
        )
    if (
        not model_name.startswith("ollama:")
        or response.tool_calls
        or visible_response_text(response.content)
    ):
        return response

    retry_messages = [
        message.model_copy(update={"content": strip_suggested_prompts(message.content)})
        if isinstance(message, SystemMessage) and isinstance(message.content, str)
        else message
        for message in messages
    ]
    retry_messages.append(
        SystemMessage(
            content="Answer the user's actual request using the available tool results. "
            "Provide the answer itself, not suggested_prompts or follow-up suggestions. "
            "This is an answer-only recovery: do not call tools or repeat any action. "
            "If the available results are insufficient, explain that limitation."
        )
    )
    logger.warning("Retrying a local-model response with no visible answer")
    try:
        retry = answer_model.invoke(retry_messages, reasoning=False)
    except Exception as exc:
        logger.warning("Answer-only recovery failed: %s", type(exc).__name__)
        return _failure()
    # Some models hallucinate calls even without bound tool definitions.
    if (
        not isinstance(retry, AIMessage)
        or retry.tool_calls
        or retry.invalid_tool_calls
        or retry.additional_kwargs.get("tool_calls")
        or retry.additional_kwargs.get("function_call")
        or not visible_response_text(retry.content)
    ):
        return _failure()
    return retry
