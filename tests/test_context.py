import pytest

from literesident.models import ChatMessage, GenerationRequest
from literesident.models.context import (
    ContextOverflowError,
    estimate_tokens,
    fit_to_context,
    trim_history,
)


def request(prompt: str = "hello", *, context_tokens: int = 4096, max_tokens: int = 512):
    return GenerationRequest(
        model="test",
        prompt=prompt,
        system_prompt="Be concise.",
        context_tokens=context_tokens,
        max_tokens=max_tokens,
    )


def test_ascii_and_tamil_token_estimates_are_positive():
    assert estimate_tokens("hello world") > 0
    assert estimate_tokens("தமிழ்") > estimate_tokens("hello")


def test_answer_budget_is_shrunk_to_fit_context():
    fitted, prompt_tokens = fit_to_context(request("a" * 400, context_tokens=256, max_tokens=200))
    assert prompt_tokens > 0
    assert fitted.max_tokens <= 256 - prompt_tokens
    assert fitted.max_tokens >= 32


def test_prompt_that_consumes_context_is_rejected():
    with pytest.raises(ContextOverflowError, match="leaving no room"):
        fit_to_context(request("a" * 10_000, context_tokens=128))


def test_history_trimming_drops_oldest_complete_turns():
    history = [
        ChatMessage(role="user", content="old question " * 100),
        ChatMessage(role="assistant", content="old answer " * 100),
        ChatMessage(role="user", content="new question"),
        ChatMessage(role="assistant", content="new answer"),
    ]
    trimmed = trim_history(history, token_budget=30)
    assert trimmed[-1].content == "new answer"
    assert all("old" not in message.content for message in trimmed)


def test_fit_trims_old_history_and_preserves_partial_answer_budget():
    partial = "```python\nprint('hello')"
    fitted_request = GenerationRequest(
        model="test",
        prompt="Continue",
        system_prompt="Be concise.",
        context=(
            ChatMessage(role="user", content="old question " * 100),
            ChatMessage(role="assistant", content="old answer " * 100),
            ChatMessage(role="user", content="Show Python"),
            ChatMessage(role="assistant", content=partial),
        ),
        context_tokens=256,
        max_tokens=64,
    )

    fitted, prompt_tokens = fit_to_context(fitted_request)

    assert fitted.max_tokens == 64
    assert fitted.context[-1].content == partial
    assert all("old" not in message.content for message in fitted.context)
    assert prompt_tokens + fitted.max_tokens <= fitted.context_tokens


def test_fit_keeps_latest_context_message_when_it_can_fit():
    partial = "```python\nprint('hello')"
    fitted_request = GenerationRequest(
        model="test",
        prompt="Continue",
        system_prompt="Be concise.",
        context=(ChatMessage(role="assistant", content=partial),),
        context_tokens=128,
        max_tokens=64,
    )

    fitted, _ = fit_to_context(fitted_request)

    assert fitted.context == (ChatMessage(role="assistant", content=partial),)
    assert fitted.max_tokens == 64


def test_oversized_latest_context_message_is_still_rejected():
    fitted_request = GenerationRequest(
        model="test",
        prompt="Continue",
        system_prompt="Be concise.",
        context=(ChatMessage(role="assistant", content="x" * 10_000),),
        context_tokens=128,
        max_tokens=64,
    )

    with pytest.raises(ContextOverflowError, match="leaving no room"):
        fit_to_context(fitted_request)


def test_history_trimming_can_preserve_the_latest_message():
    latest = ChatMessage(role="assistant", content="partial")
    history = [
        ChatMessage(role="user", content="old question " * 100),
        ChatMessage(role="assistant", content="old answer " * 100),
        latest,
    ]

    assert trim_history(history, token_budget=1, preserve_last=True) == [latest]
