import pytest

<<<<<<< HEAD
from literesident.models import ChatMessage, GenerationRequest
from literesident.models.context import (
    BackendContextOverflow,
    ContextOverflowError,
    estimate_tokens,
    fit_to_context,
<<<<<<< HEAD
=======
from qwencpu.models import ChatMessage, GenerationRequest
from qwencpu.models.context import (
    BackendContextOverflow,
    ContextOverflowError,
    estimate_tokens,
    fit_to_context,
    parse_backend_overflow,
    refit_for_backend_overflow,
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
    parse_backend_overflow,
    refit_for_backend_overflow,
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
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
<<<<<<< HEAD
<<<<<<< HEAD
=======
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)


OVERFLOW_BODY = (
    '{"error":{"code":400,'
    '"message":"request (4483 tokens) exceeds the available context size (4096 tokens), '
    'try increasing it","type":"exceed_context_size_error",'
    '"n_prompt_tokens":4483,"n_ctx":4096}}'
)


def test_estimate_errs_high_for_punctuation_heavy_text():
    # A real BPE encoder splits code and tabular text worse than four ASCII characters
    # per token, so the estimate must not be read as an average.
    code = "print(f'{value:>8.3f} bar', file=sys.stderr)\n" * 40
    assert estimate_tokens(code) >= len(code) // 4


def test_backend_overflow_body_is_parsed():
    overflow = parse_backend_overflow(OVERFLOW_BODY)
    assert overflow == BackendContextOverflow(prompt_tokens=4483, context_tokens=4096)


@pytest.mark.parametrize(
    "detail",
    [
        "",
        "not json",
        '{"error":{"type":"server_error","n_prompt_tokens":1,"n_ctx":2}}',
        '{"error":{"type":"exceed_context_size_error"}}',
        '{"error":{"type":"exceed_context_size_error","n_prompt_tokens":null,"n_ctx":4096}}',
        '{"error":{"type":"exceed_context_size_error","n_prompt_tokens":4483,"n_ctx":0}}',
    ],
)
def test_other_backend_bodies_are_not_treated_as_overflow(detail):
    assert parse_backend_overflow(detail) is None


def test_refit_trims_using_the_authoritative_prompt_size():
    fitted_request = GenerationRequest(
        model="test",
        prompt="What is the coupling ratio?",
        system_prompt="Be concise.",
        context=(
            ChatMessage(role="user", content="old question " * 300),
            ChatMessage(role="assistant", content="old answer " * 300),
            ChatMessage(role="user", content="previous question " * 40),
            ChatMessage(role="assistant", content="previous answer " * 40),
        ),
        context_tokens=4096,
        max_tokens=256,
    )
    original, estimated = fit_to_context(fitted_request)
    overflow = BackendContextOverflow(prompt_tokens=estimated + 1500, context_tokens=4096)

    refitted, refit_prompt_tokens = refit_for_backend_overflow(original, overflow)

    assert len(refitted.context) < len(original.context)
    assert refit_prompt_tokens + refitted.max_tokens <= refitted.context_tokens
    assert refitted.context[-1].content.startswith("previous answer")


def test_refit_never_widens_the_configured_window():
    fitted_request = GenerationRequest(
        model="test",
        prompt="hello",
        system_prompt="Be concise.",
        context_tokens=4096,
        max_tokens=256,
    )
    overflow = BackendContextOverflow(prompt_tokens=3000, context_tokens=32768)

    refitted, refit_prompt_tokens = refit_for_backend_overflow(fitted_request, overflow)

    assert refitted.context_tokens == 4096
    assert refit_prompt_tokens >= 3000
    assert refitted.max_tokens <= 4096 - refit_prompt_tokens
<<<<<<< HEAD
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
