# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Context-window budgeting.

Ollama and llama.cpp both drop the *oldest* tokens when a prompt overflows the context,
which silently deletes the system prompt and early instructions. LiteResident therefore
estimates the prompt size up front, trims the oldest history deliberately, and only then
shrinks the answer budget or refuses. The estimate is deliberately rough and errs high;
the integration tests compare it with the backend's real token count.
"""

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from literesident.models.base import ChatMessage, GenerationRequest

ASCII_CHARS_PER_TOKEN = 4
NON_ASCII_TOKENS_PER_CHAR = 2
TOKENS_PER_MESSAGE = 4
MIN_ANSWER_TOKENS = 32
ESTIMATE_SAFETY_MARGIN = 1.1
CONTEXT_OVERFLOW_ERROR_TYPE = "exceed_context_size_error"


class ContextOverflowError(Exception):
    """The prompt alone leaves no room for an answer inside the context window."""


@dataclass(frozen=True)
class BackendContextOverflow:
    """llama.cpp's authoritative counts from a rejected request."""

    prompt_tokens: int
    context_tokens: int


def parse_backend_overflow(detail: str) -> BackendContextOverflow | None:
    """Read the real prompt size out of a backend ``exceed_context_size_error`` body.

    The estimate can only ever be approximate, so the backend's own count is used to
    re-budget the retry instead of guessing twice.
    """
    try:
        payload = json.loads(detail)
    except (TypeError, ValueError):
        return None
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict) or error.get("type") != CONTEXT_OVERFLOW_ERROR_TYPE:
        return None
    prompt_tokens = error.get("n_prompt_tokens")
    context_tokens = error.get("n_ctx")
    if not isinstance(prompt_tokens, int) or not isinstance(context_tokens, int):
        return None
    if context_tokens <= 0:
        return None
    return BackendContextOverflow(prompt_tokens=prompt_tokens, context_tokens=context_tokens)


def estimate_tokens(text: str) -> int:
    """Rough token count that deliberately errs high.

    ASCII averages about four characters per token, and non-ASCII scripts (Tamil, CJK,
    ...) are counted at two tokens per character. Real byte-pair encoders tokenize
    punctuation, code and tabular text worse than four characters per token, so the
    result carries a safety margin rather than being read as an average.
    """
    ascii_chars = sum(1 for char in text if char.isascii())
    other_chars = len(text) - ascii_chars
    raw = ascii_chars / ASCII_CHARS_PER_TOKEN + other_chars * NON_ASCII_TOKENS_PER_CHAR
    return math.ceil(raw * ESTIMATE_SAFETY_MARGIN)


def estimate_message_tokens(messages: Iterable[ChatMessage]) -> int:
    return sum(estimate_tokens(message.content) + TOKENS_PER_MESSAGE for message in messages)


def fit_to_context(
    request: GenerationRequest,
    *,
    token_offset: int = 0,
) -> tuple[GenerationRequest, int]:
    """Make prompt + answer fit ``context_tokens``.

    Oldest history is removed before the answer budget is shrunk. The latest context
    message is retained so a continuation still receives the partial assistant answer.
    ``token_offset`` adds a known shortfall between this estimate and the backend's
    real count, so a retry budgets against measured tokens instead of a second guess.
    """
    prompt_tokens = estimate_message_tokens(request.messages()) + token_offset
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
                prompt_tokens = estimate_message_tokens(request.messages()) + token_offset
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


def refit_for_backend_overflow(
    request: GenerationRequest,
    overflow: BackendContextOverflow,
) -> tuple[GenerationRequest, int]:
    """Re-budget a request the backend rejected, using its authoritative counts.

    The offset is the shortfall of the estimator on this exact prompt, so the retry
    trims real tokens rather than guessing a second time. A wider backend window never
    widens the configured policy limit.
    """
    estimate = estimate_message_tokens(request.messages())
    offset = max(overflow.prompt_tokens - estimate, 0)
    refit = request.model_copy(
        update={"context_tokens": min(request.context_tokens, overflow.context_tokens)}
    )
    return fit_to_context(refit, token_offset=offset)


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
