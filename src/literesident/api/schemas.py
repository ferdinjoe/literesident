# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Pydantic request and response models for the local HTTP API."""

import re
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from literesident.config import MAX_MODELS_PER_EXTERNAL_PROVIDER
from literesident.models.base import ChatMessage, GenerationStats
from literesident.telemetry.usage import UsageSummary

SAFE_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,128}")

#: A request is bounded before any model sees it: unbounded ``messages`` arrays or string
#: fields let one client grow the prompt past what the RAM guard budgets for, or fill the
#: usage ledger with rows nobody asked for.
MAX_MESSAGES_PER_REQUEST = 64
MAX_MESSAGE_CHARS = 100_000
MAX_REQUEST_CHARS = 400_000
MAX_STOP_STRINGS = 8
MAX_STOP_CHARS = 512
#: Well above what any CPU profile in ``config/models.yaml`` asks for, so honest clients are
#: unaffected and a typo like ``max_tokens: 100000000`` stops reserving a giant KV window.
MAX_TOKENS_PER_REQUEST = 32_000


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str | None = Field(default=None, max_length=200)
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False
    max_tokens: int | None = Field(None, ge=1, le=MAX_TOKENS_PER_REQUEST)
    temperature: float | None = Field(None, ge=0, le=2)
    top_p: float | None = Field(None, gt=0, le=1)
    top_k: int | None = Field(None, ge=1)
    thinking: bool | None = None
    stop: str | list[str] | None = None
    attachment_ids: list[str] = Field(default_factory=list, max_length=20)
    #: Captured, never honoured by the sharded runtime. It exists so a request that expects an
    #: agent loop can be refused outright when the selected engine does not do tool calling,
    #: instead of being answered with prose that looks like an answer.
    tools: list[dict[str, Any]] = Field(default_factory=list, max_length=64)
    knowledge_base_id: str | None = Field(
        default=None, min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$"
    )
    #: Turns dropped by :meth:`conversation_fits_the_bounds`, never taken from the client.
    trimmed_messages: int = Field(default=0, exclude=True)

    @field_validator("stop", mode="before")
    @classmethod
    def normalise_stop(cls, value: Any) -> Any:
        return [value] if isinstance(value, str) else value

    @field_validator("stop")
    @classmethod
    def stop_strings_stay_small(cls, value: str | list[str] | None) -> str | list[str] | None:
        if value is None or isinstance(value, str):
            return value
        if len(value) > MAX_STOP_STRINGS:
            raise ValueError(f"stop accepts at most {MAX_STOP_STRINGS} sequences")
        if any(len(item) > MAX_STOP_CHARS for item in value):
            raise ValueError(f"each stop sequence is at most {MAX_STOP_CHARS} characters")
        return value

    @field_validator("messages")
    @classmethod
    def no_single_message_is_giant(cls, value: list[ChatMessage]) -> list[ChatMessage]:
        for position, message in enumerate(value):
            if len(message.content) > MAX_MESSAGE_CHARS:
                raise ValueError(
                    f"message {position + 1} is {len(message.content):,} characters, over the "
                    f"{MAX_MESSAGE_CHARS:,} allowed in one turn; put large material in a "
                    "knowledge base instead"
                )
        return value

    @model_validator(mode="after")
    def conversation_fits_the_bounds(self) -> "ChatCompletionRequest":
        """Drop the oldest turns until the conversation fits, instead of refusing it.

        The caps exist so one client cannot reserve more prompt than the RAM guard budgets for.
        Trimming satisfies that: the work stays bounded whatever arrives. Rejecting would break
        the chats this app keeps open for weeks, whose history legitimately outgrows the ceiling
        while the model only needs the recent turns to answer.
        """
        while len(self.messages) > MAX_MESSAGES_PER_REQUEST or sum(
            len(message.content) for message in self.messages
        ) > MAX_REQUEST_CHARS:
            oldest = next(
                (
                    position
                    for position, message in enumerate(self.messages[:-1])
                    if message.role != "system"
                ),
                None,
            )
            if oldest is None:
                break
            self.messages.pop(oldest)
            self.trimmed_messages += 1
        return self

    @field_validator("attachment_ids")
    @classmethod
    def attachment_ids_must_be_safe(cls, value: list[str]) -> list[str]:
        if any(SAFE_ID_PATTERN.fullmatch(item) is None for item in value):
            raise ValueError(
                "attachment IDs must contain only letters, numbers, underscores, or hyphens"
            )
        return list(dict.fromkeys(value))

    @model_validator(mode="after")
    def final_message_must_be_user(self) -> "ChatCompletionRequest":
        if self.messages[-1].role != "user":
            raise ValueError("the final message must have role 'user'")
        return self


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class TokenUsage(BaseModel):
    """Per-response accounting flag: prompt consumed by input, tokens emitted as output."""

    input_tokens: int
    output_tokens: int
    total_tokens: int
    input_source: Literal["backend", "estimated"]
    output_source: Literal["backend", "estimated"]


class ChatMessageResponse(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str
    #: Only models that think before they answer fill this; it is never merged into content.
    reasoning_content: str | None = None


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatMessageResponse
    finish_reason: str


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: Usage
    literesident: dict[str, Any]


class DeltaMessage(BaseModel):
    role: Literal["assistant"] | None = None
    content: str | None = None
    reasoning_content: str | None = None


class ChatCompletionChunkChoice(BaseModel):
    index: int = 0
    delta: DeltaMessage
    finish_reason: str | None = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChatCompletionChunkChoice]
    usage: Usage | None = None
    literesident: dict[str, Any] | None = None


class ModelEntry(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = 0
    owned_by: str = "literesident"


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelEntry]


class UIModelEntry(BaseModel):
    id: str
    label: str
    role: str
    backend: str
    context_tokens: int
    estimated_ram_gb: float | None
    quantization: str | None
    installed: bool
    available: bool
    loaded: bool
    # Cloud-only fields: how the model is reached and what is missing when it is not.
    remote: bool = False
    provider: str | None = None
    api_key_env: str | None = None
    reason: str | None = None
    #: A profile whose chat template always opens a reasoning block cannot be switched out of it,
    #: so the UI holds the Thinking toggle on instead of offering a choice that changes nothing.
    thinking_locked: bool = False
    #: Set when a third-party engine on this machine would run the model. The row says so on its
    #: face because none of the shard telemetry below applies to that path.
    external_engine: str | None = None
    runtime_note: str | None = None


class ProviderEntry(BaseModel):
    """One cloud vendor and whether its key exists. The key value is never exposed."""

    name: str
    display_name: str
    kind: str
    base_url: str
    api_key_env: str
    configured: bool
    #: Connected from the chat UI rather than authored in settings.yaml.
    external: bool = False
    model_ids: list[str] = Field(default_factory=list)


class ConnectProviderRequest(BaseModel):
    """A vendor to reach from now on. ``api_key`` is accepted and then kept in memory only."""

    model_config = ConfigDict(extra="forbid")

    display_name: str = Field(min_length=1, max_length=120)
    base_url: str = Field(min_length=8, max_length=2_048)
    model_ids: list[str] = Field(min_length=1, max_length=MAX_MODELS_PER_EXTERNAL_PROVIDER)
    kind: Literal["openai_compat", "anthropic", "gemini"] = "openai_compat"
    name: str = Field(default="", max_length=64)
    api_key: str = Field(default="", max_length=512)
    api_key_env: str = Field(default="", max_length=120)

    @field_validator("base_url")
    @classmethod
    def base_url_carries_no_credential(cls, value: str) -> str:
        """``https://user:token@host`` would put the key in a field this API logs and echoes."""
        authority = urlsplit(value.strip()).netloc
        if "@" in authority:
            raise ValueError("put the API key in the key field, not in the base URL")
        return value.strip()

    @field_validator("model_ids")
    @classmethod
    def model_ids_are_unique(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(item.strip() for item in value if item.strip()))


class ConnectedProviderResponse(BaseModel):
    """What was connected, plus where the key came from. Never the key itself."""

    provider: ProviderEntry
    key_held: bool
    models: list[UIModelEntry]


class ProviderList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ProviderEntry]


class CloudModelEntry(BaseModel):
    """One model a provider reported for this key, plus the reference that selects it."""

    id: str
    ref: str
    label: str
    provider: str
    owned_by: str


class ProviderModelList(BaseModel):
    object: Literal["list"] = "list"
    provider: str
    display_name: str
    models: list[CloudModelEntry]
    fetched_at: float
    cached: bool


class UIBootstrap(BaseModel):
    health: dict[str, Any]
    configured_model: str
    models: list[UIModelEntry]
    deep_model: dict[str, Any]
    shards: dict[str, Any]
    providers: list[ProviderEntry] = Field(default_factory=list)


class CreateKnowledgeBaseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=1000)


class AddLinkRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=1, max_length=2048)


class KnowledgeBaseEntry(BaseModel):
    id: str
    name: str
    description: str
    created_at: str
    updated_at: str
    source_count: int
    chunk_count: int
    total_bytes: int


class SourceEntry(BaseModel):
    id: str
    knowledge_base_id: str | None
    scope: Literal["attachment", "knowledge"]
    name: str
    kind: Literal["file", "link"]
    origin: str
    content_type: str
    format: str
    size_bytes: int
    sha256: str
    text_characters: int
    chunk_count: int
    created_at: str
    expires_at: str | None


class KnowledgeBaseDetail(KnowledgeBaseEntry):
    sources: list[SourceEntry]


class KnowledgeLimits(BaseModel):
    max_file_bytes: int
    max_url_bytes: int
    max_attachments_per_request: int
    max_sources_per_kb: int
    attachment_retention_hours: int
    supported_formats: list[str]


class KnowledgeBaseList(BaseModel):
    knowledge_bases: list[KnowledgeBaseEntry]
    limits: KnowledgeLimits


class AttachmentList(BaseModel):
    attachments: list[SourceEntry]


class UsageResponse(UsageSummary):
    """Token totals over time plus the models this installation can run."""

    models: list[UIModelEntry]


class LoadModelRequest(BaseModel):
    model: str | None = Field(default=None, max_length=200)


class UnloadModelsRequest(BaseModel):
    model: str | None = Field(default=None, max_length=200)


class ErrorDetail(BaseModel):
    message: str
    type: str
    code: str | None = None
    details: dict[str, Any] | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


def token_usage(stats: GenerationStats) -> TokenUsage:
    input_tokens = (
        stats.prompt_tokens
        if stats.prompt_tokens is not None
        else stats.prompt_tokens_estimated or 0
    )
    output_tokens = stats.completion_tokens or 0
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        input_source="backend" if stats.prompt_tokens is not None else "estimated",
        output_source="backend" if stats.token_counts == "backend" else "estimated",
    )


def usage_from_stats(stats: GenerationStats) -> Usage:
    tokens = token_usage(stats)
    return Usage(
        prompt_tokens=tokens.input_tokens,
        completion_tokens=tokens.output_tokens,
        total_tokens=tokens.total_tokens,
    )
