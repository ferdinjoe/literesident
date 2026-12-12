# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Backend-agnostic types shared by every inference backend.

A backend turns one :class:`GenerationRequest` into a stream of :class:`StreamEvent`:
any number of text deltas followed by exactly one event with ``done=True`` that carries
the final :class:`GenerationStats`. A done event may also carry text; consumers must
always append ``event.text``.
"""

from collections.abc import AsyncIterator
from enum import StrEnum
from time import perf_counter
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field, field_validator, model_validator

from literesident.config import BYTES_PER_GB


class FinishReason(StrEnum):
    STOP = "stop"
    LENGTH = "length"


#: How the native runtime may use Flash Attention. ``auto`` is llama.cpp's own choice, so a
#: profile that does not name a mode keeps today's behaviour exactly.
FlashAttnMode = Literal["auto", "on", "off"]


def has_unclosed_code_fence(text: str) -> bool:
    return text.count("```") % 2 == 1


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str

    @field_validator("role", mode="before")
    @classmethod
    def openai_developer_role_is_system(cls, value: Any) -> Any:
        return "system" if value == "developer" else value

    @field_validator("content", mode="before")
    @classmethod
    def flatten_openai_content_parts(cls, value: Any) -> Any:
        """Take the text out of the shapes a real OpenAI client sends.

        Agents post ``content`` as a part list, and an assistant turn that only carries tool
        calls has ``content: null``. Both are valid bodies, and rejecting them made the
        endpoint unusable for clients that advertise OpenAI compatibility. Non-text parts are
        dropped because every backend here is text-only; the size bounds still apply to the
        text that survives.
        """
        if value is None:
            return ""
        if isinstance(value, list):
            texts = [
                str(part["text"])
                for part in value
                if isinstance(part, dict) and part.get("type") == "text" and part.get("text")
            ]
            return "\n".join(texts)
        return value


class GenerationRequest(BaseModel):
    """One chat completion, carrying every option to apply to it."""

    model: str
    prompt: str
    system_prompt: str | None = None
    context: tuple[ChatMessage, ...] = ()
    max_tokens: int = Field(512, ge=1)
    temperature: float | None = Field(None, ge=0)
    top_p: float | None = Field(None, gt=0, le=1)
    top_k: int | None = Field(None, ge=1)
    stop: tuple[str, ...] = ()
    context_tokens: int = Field(4096, ge=1)
    num_gpu: int = Field(0, ge=0)
    num_thread: int | None = Field(None, ge=1)
    batch_size: int | None = Field(None, ge=1)
    ubatch_size: int | None = Field(None, ge=1)
    batch_threads: int | None = Field(None, ge=1)
    flash_attn: FlashAttnMode | None = None
    keep_alive: str | None = None
    thinking: bool = False
    seed: int | None = Field(None, ge=0)

    @model_validator(mode="after")
    def ubatch_never_exceeds_batch(self) -> "GenerationRequest":
        # llama.cpp rejects a physical batch larger than the logical one, so the request refuses
        # it too rather than handing the child a command it will exit on.
        if (
            self.batch_size is not None
            and self.ubatch_size is not None
            and self.ubatch_size > self.batch_size
        ):
            raise ValueError(f"ubatch_size {self.ubatch_size} exceeds batch_size {self.batch_size}")
        return self

    def messages(self) -> list[ChatMessage]:
        """The full prompt as an ordered chat transcript."""
        messages: list[ChatMessage] = []
        if self.system_prompt:
            messages.append(ChatMessage(role="system", content=self.system_prompt))
        messages.extend(self.context)
        messages.append(ChatMessage(role="user", content=self.prompt))
        return messages


class GenerationStats(BaseModel):
    """What one generation cost.

    Token counts come from the backend when it reports them (``token_counts="backend"``);
    otherwise they are chunk counts and flagged ``"estimated"``. ``tokens_per_second``
    prefers the backend's decode measurement and falls back to client-side first-token-to-last
    timing. ``backend_tokens_per_second`` preserves the backend-only measurement.
    """

    model: str
    backend: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    prompt_tokens_estimated: int | None = None
    token_counts: Literal["backend", "estimated"] = "estimated"
    time_to_first_token_s: float | None = None
    total_latency_s: float = 0.0
    tokens_per_second: float | None = None
    backend_tokens_per_second: float | None = None
    prompt_tokens_per_second: float | None = None
    load_latency_s: float | None = None
    backend_rss_gb: float | None = None
    peak_backend_rss_gb: float | None = None
    system_available_gb: float | None = None
    system_available_before_gb: float | None = None
    peak_cpu_percent: float | None = None

    @property
    def total_tokens(self) -> int | None:
        if self.prompt_tokens is None or self.completion_tokens is None:
            return None
        return self.prompt_tokens + self.completion_tokens


class StreamEvent(BaseModel):
    text: str = ""
    #: A model that thinks before answering puts the chain of thought in its own stream field.
    #: It is carried separately so the answer stays the answer and the reader still sees work.
    reasoning_text: str = ""
    done: bool = False
    finish_reason: FinishReason | None = None
    stats: GenerationStats | None = None


class GenerationResult(BaseModel):
    text: str
    reasoning_text: str = ""
    finish_reason: FinishReason
    stats: GenerationStats


class BackendStatus(BaseModel):
    reachable: bool
    version: str | None = None
    error: str | None = None


class RemoteModel(BaseModel):
    """A model the backend has installed, as reported by its listing endpoint."""

    name: str
    size_gb: float | None = None
    quantization: str | None = None
    parameter_size: str | None = None
    context_length: int | None = None


class LoadedModel(BaseModel):
    """A model the backend currently holds in memory."""

    name: str
    size_gb: float | None = None
    private_size_gb: float | None = None


class InferenceBackend(Protocol):
    """What every backend offers. Implementations own no long-lived connections."""

    name: str

    def stream(self, request: GenerationRequest) -> AsyncIterator[StreamEvent]: ...

    async def ping(self) -> BackendStatus: ...

    async def list_models(self) -> list[RemoteModel]: ...

    async def loaded_models(self) -> list[LoadedModel] | None:
        """Models in memory right now, or None when the backend cannot tell."""

    async def preload(self, request: GenerationRequest) -> None:
        """Load the configured model without generating a user-visible answer."""

    async def unload_model(self, model_name: str) -> None:
        """Release a loaded model when the backend exposes a safe unload operation."""


# --------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------


class BackendError(Exception):
    """A generation could not be completed by the backend."""


class BackendUnavailableError(BackendError):
    """The backend could not be connected to, so no work was started."""


class BackendTimeoutError(BackendError):
    """The backend accepted the request but then stayed silent for too long."""


class BackendHTTPError(BackendError):
    """The backend answered with an error status."""

    def __init__(self, status_code: int, detail: str):
        self.status_code = status_code
        self.detail = detail.strip()
        super().__init__(f"backend returned HTTP {status_code}: {self.detail}")


class ProviderHTTPError(BackendHTTPError):
    """A cloud provider's error status, phrased as something the user can act on.

    ``detail`` still carries the provider's own body so the context-overflow recovery can
    read it; only the displayed message is replaced.
    """

    def __init__(self, status_code: int, detail: str, *, advice: str):
        super().__init__(status_code, detail)
        self.advice = advice
        self.args = (advice,)


def gb_from_bytes(count: int | float | None) -> float | None:
    return None if count is None else count / BYTES_PER_GB


def measure_stream(
    model: str,
    backend: str,
    *,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    fallback_completion_tokens: int,
    backend_tokens_per_second: float | None = None,
    prompt_tokens_per_second: float | None = None,
    load_latency_s: float | None = None,
    started: float,
    first_token_at: float | None,
) -> GenerationStats:
    """Stats for a finished stream: client-side timing plus whatever the backend counted.

    When the backend did not report token counts, the number of text chunks received
    stands in for the completion count and is flagged ``"estimated"``.
    """
    now = perf_counter()
    counted = completion_tokens is not None
    completion_tokens = completion_tokens if counted else fallback_completion_tokens
    return GenerationStats(
        model=model,
        backend=backend,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        token_counts="backend" if counted else "estimated",
        time_to_first_token_s=first_token_at - started if first_token_at is not None else None,
        total_latency_s=now - started,
        tokens_per_second=(
            backend_tokens_per_second
            if backend_tokens_per_second is not None
            else completion_tokens / (now - first_token_at)
            if first_token_at is not None and now > first_token_at
            else None
        ),
        backend_tokens_per_second=backend_tokens_per_second,
        prompt_tokens_per_second=prompt_tokens_per_second,
        load_latency_s=load_latency_s,
    )
