"""Pydantic request and response models for the local HTTP API."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from literesident.models.base import ChatMessage, GenerationStats


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False
    max_tokens: int | None = Field(None, ge=1)
    temperature: float | None = Field(None, ge=0, le=2)
    top_p: float | None = Field(None, gt=0, le=1)
    top_k: int | None = Field(None, ge=1)
    thinking: bool | None = None
    stop: str | list[str] | None = None

    @field_validator("stop", mode="before")
    @classmethod
    def normalise_stop(cls, value: Any) -> Any:
        return [value] if isinstance(value, str) else value

    @model_validator(mode="after")
    def final_message_must_be_user(self) -> "ChatCompletionRequest":
        if self.messages[-1].role != "user":
            raise ValueError("the final message must have role 'user'")
        return self


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatMessageResponse(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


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


class UIBootstrap(BaseModel):
    health: dict[str, Any]
    configured_model: str
    models: list[UIModelEntry]
    deep_model: dict[str, Any]


class LoadModelRequest(BaseModel):
    model: str | None = None


class UnloadModelsRequest(BaseModel):
    model: str | None = None


class ErrorDetail(BaseModel):
    message: str
    type: str
    code: str | None = None
    details: dict[str, Any] | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


def usage_from_stats(stats: GenerationStats) -> Usage:
    prompt_tokens = stats.prompt_tokens or stats.prompt_tokens_estimated or 0
    completion_tokens = stats.completion_tokens or 0
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
