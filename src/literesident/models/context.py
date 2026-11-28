"""Context-window budgeting.

Ollama and llama.cpp both drop the *oldest* tokens when a prompt overflows the context,
which silently deletes the system prompt and early instructions. LiteResident therefore
estimates the prompt size up front, trims the oldest history deliberately, and only then
shrinks the answer budget or refuses. The estimate is deliberately rough and errs high;
the integration tests compare it with the backend's real token count.
"""

import math
from collections.abc import Iterable, Sequence

from literesident.models.base import ChatMessage, GenerationRequest

ASCII_CHARS_PER_TOKEN = 4
NON_ASCII_TOKENS_PER_CHAR = 2
TOKENS_PER_MESSAGE = 4
MIN_ANSWER_TOKENS = 32


class ContextOverflowError(Exception):
    """The prompt alone leaves no room for an answer inside the context window."""


def estimate_tokens(text: str) -> int:
    """Rough token count.

    ASCII averages about four characters per token. Non-ASCII scripts (Tamil, CJK, ...)
    are counted at two tokens per character, which over-estimates rather than under.
    """
    ascii_chars = sum(1 for char in text if char.isascii())
    other_chars = len(text) - ascii_chars
    return math.ceil(ascii_chars / ASCII_CHARS_PER_TOKEN + other_chars * NON_ASCII_TOKENS_PER_CHAR)


def estimate_message_tokens(messages: Iterable[ChatMessage]) -> int:
    return sum(estimate_tokens(message.content) + TOKENS_PER_MESSAGE for message in messages)


def fit_to_context(request: GenerationRequest) -> tuple[GenerationRequest, int]:
    """Make prompt + answer fit ``context_tokens``.

    Oldest history is removed before the answer budget is shrunk. The latest context
    message is retained so a continuation still receives the partial assistant answer.
    """
    prompt_tokens = estimate_message_tokens(request.messages())
    room = request.context_tokens - prompt_tokens
    if request.context and room < request.max_tokens:
        fixed_tokens = prompt_tokens - estimate_message_tokens(request.context)
        desired_answer = min(
            request.max_tokens,
            request.context_tokens - MIN_ANSWER_TOKENS,
        )
        history_budget = request.context_tokens - fixed_tokens - desired_answer
        if history_budget >= 0:
            trimmed = trim_history(
                request.context,
                history_budget,
                preserve_last=True,
            )
            if len(trimmed) != len(request.context):
                request = request.model_copy(update={"context": tuple(trimmed)})
                prompt_tokens = estimate_message_tokens(request.messages())
                room = request.context_tokens - prompt_tokens
    if room < MIN_ANSWER_TOKENS:
        raise ContextOverflowError(
            f"the prompt needs about {prompt_tokens} tokens of the {request.context_tokens}-token "
            f"context, leaving no room for an answer; shorten it or raise "
            f"resident_model.context_tokens"
        )
    if request.max_tokens > room:
        request = request.model_copy(update={"max_tokens": room})
    return request, prompt_tokens


def trim_history(
    messages: Sequence[ChatMessage],
    token_budget: int,
    *,
    preserve_last: bool = False,
) -> list[ChatMessage]:
    """Drop the oldest whole turns until the history fits ``token_budget``."""
    kept = list(messages)
    while (
        kept
        and estimate_message_tokens(kept) > token_budget
        and (not preserve_last or len(kept) > 1)
    ):
        if (
            len(kept) >= 2
            and kept[0].role == "user"
            and kept[1].role == "assistant"
            and (not preserve_last or len(kept) > 2)
        ):
            kept = kept[2:]
        else:
            kept = kept[1:]
    return kept
