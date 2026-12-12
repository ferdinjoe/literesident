# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Backend for the Anthropic Messages API (``POST /v1/messages`` with ``stream: true``).

Anthropic differs from the OpenAI format in three ways this adapter absorbs: the system
prompt is a top-level field rather than a message, roles must alternate and start with
``user``, and ``max_tokens`` is mandatory. Usage arrives twice - input tokens with
``message_start`` and the final output count with ``message_delta`` - so the completion
event is held until ``message_stop``.

The API key travels in the ``x-api-key`` header. It never enters a URL, an error message,
or a log line.
"""

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from literesident.config import ProviderEndpointSettings
from literesident.models.base import (
    BackendError,
    BackendHTTPError,
    BackendStatus,
    BackendUnavailableError,
    ChatMessage,
    FinishReason,
    GenerationRequest,
    LoadedModel,
    ProviderHTTPError,
    RemoteModel,
    StreamEvent,
    measure_stream,
)
from literesident.models.http_utils import (
    bounded_get,
    client_timeout,
    describe_http_failure,
    describe_provider_failure,
    open_client,
    read_error_excerpt,
)

ANTHROPIC_VERSION = "2023-06-01"


def split_system(request: GenerationRequest) -> tuple[str | None, list[ChatMessage]]:
    """Anthropic takes the system prompt beside the transcript, not inside it."""
    messages = request.messages()
    system = [message.content for message in messages if message.role == "system"]
    rest = [message for message in messages if message.role != "system"]
    return ("\n\n".join(system) or None), rest


def merge_turns(messages: list[ChatMessage]) -> list[dict[str, str]]:
    """Fold adjacent same-role turns, because the API requires strict alternation."""
    turns: list[dict[str, str]] = []
    for message in messages:
        role = "assistant" if message.role == "assistant" else "user"
        content = message.content if message.role != "tool" else f"Tool output: {message.content}"
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"] = f"{turns[-1]['content']}\n\n{content}"
        else:
            turns.append({"role": role, "content": content})
    if turns and turns[0]["role"] != "user":
        turns.insert(0, {"role": "user", "content": "(continued)"})
    return turns


def _request_payload(request: GenerationRequest, endpoint: ProviderEndpointSettings) -> dict:
    system, transcript = split_system(request)
    body: dict[str, Any] = {
        "model": request.model,
        "messages": merge_turns(transcript),
        "max_tokens": request.max_tokens,
        "stream": True,
    }
    if system:
        body["system"] = system
    optional: dict[str, Any] = {
        "temperature": request.temperature,
        "top_p": request.top_p,
        "top_k": request.top_k if endpoint.supports_top_k else None,
        "stop_sequences": list(request.stop) or None,
    }
    body.update({key: value for key, value in optional.items() if value is not None})
    body.update(endpoint.request_extra)
    return body


class _AnthropicSseParser:
    """Turns ``content_block_delta`` events into text and reports completion at the end."""

    def __init__(self, server_url: str) -> None:
        self._server_url = server_url
        self.chunks = 0
        self.prompt_tokens: int | None = None
        self.completion_tokens: int | None = None
        self.finish_reason: FinishReason | None = None
        self.done_emitted = False

    def feed(self, line: str) -> StreamEvent | None:
        if not line or line.startswith(":") or not line.startswith("data:"):
            return None
        data = line.partition(":")[2].strip()
        if not data:
            return None
        try:
            event = json.loads(data)
        except ValueError as exc:
            raise BackendError(f"the server sent a line that is not JSON: {data[:200]!r}") from exc
        if not isinstance(event, dict):
            raise BackendError(f"the server sent an unexpected event: {data[:200]!r}")
        kind = event.get("type")
        if kind == "error":
            detail = event.get("error") or event
            raise BackendError(f"{self._server_url} reported an error: {detail}")
        if kind == "message_start":
            usage = (event.get("message") or {}).get("usage")
            self.prompt_tokens = _int(usage, "input_tokens", self.prompt_tokens)
            self.completion_tokens = _int(usage, "output_tokens", self.completion_tokens)
            return None
        if kind == "content_block_delta":
            delta = event.get("delta") or {}
            text = delta.get("text") if delta.get("type") == "text_delta" else ""
            if text:
                self.chunks += 1
                return StreamEvent(text=text)
            return None
        if kind == "message_delta":
            usage = event.get("usage")
            self.completion_tokens = _int(usage, "output_tokens", self.completion_tokens)
            reason = (event.get("delta") or {}).get("stop_reason")
            if reason:
                self.finish_reason = (
                    FinishReason.LENGTH if reason == "max_tokens" else FinishReason.STOP
                )
            return None
        if kind == "message_stop":
            return self._completion_event()
        return None

    def flush(self) -> StreamEvent | None:
        return self._completion_event()

    def _completion_event(self) -> StreamEvent | None:
        if self.finish_reason is None or self.done_emitted:
            return None
        self.done_emitted = True
        return StreamEvent(done=True, finish_reason=self.finish_reason)


def _int(container: Any, key: str, current: int | None) -> int | None:
    if isinstance(container, dict) and isinstance(container.get(key), int):
        return container[key]
    return current


class AnthropicBackend:
    """One hosted Anthropic account, addressed by the provider settings and its key."""

    runs_remotely = True

    def __init__(
        self,
        endpoint: ProviderEndpointSettings,
        *,
        name: str = "anthropic",
        api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.name = name
        self._endpoint = endpoint
        self._api_key = api_key or None
        self._transport = transport
        self._display_name = endpoint.display_name or name

    @property
    def base_url(self) -> str:
        return self._endpoint.base_url

    @property
    def api_key_configured(self) -> bool:
        return bool(self._api_key)

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self._api_key or "",
            "anthropic-version": ANTHROPIC_VERSION,
            **self._endpoint.extra_headers,
        }

    def _require_key(self) -> None:
        if not self._api_key:
            raise BackendUnavailableError(
                f"{self._display_name} needs an API key: set {self._endpoint.api_key_env} in "
                ".env, or pick a local model"
            )

    def _http_error(self, status_code: int, detail: str) -> BackendHTTPError:
        return ProviderHTTPError(
            status_code,
            detail,
            advice=describe_provider_failure(
                status_code,
                display_name=self._display_name,
                api_key_env=self._endpoint.api_key_env,
                detail=detail,
            ),
        )

    async def stream(self, request: GenerationRequest) -> AsyncIterator[StreamEvent]:
        self._require_key()
        parsed = _AnthropicSseParser(self._endpoint.base_url)
        started = time.perf_counter()
        first_token_at: float | None = None
        read_timeout = self._endpoint.first_token_timeout_seconds
        try:
            async with open_client(
                self._endpoint,
                read_timeout=read_timeout,
                transport=self._transport,
                headers=self._headers(),
            ) as client:
                async with client.stream(
                    "POST", "/messages", json=_request_payload(request, self._endpoint)
                ) as response:
                    if response.status_code >= 400:
                        body = await read_error_excerpt(response)
                        raise self._http_error(response.status_code, body.strip()[:400])
                    async for line in response.aiter_lines():
                        event = parsed.feed(line)
                        if event is None:
                            continue
                        read_timeout = self._endpoint.timeout_seconds
                        client.timeout = client_timeout(read_timeout)
                        if event.text and first_token_at is None:
                            first_token_at = time.perf_counter()
                        if event.done:
                            event.stats = self._stats(request, parsed, started, first_token_at)
                        yield event
        except httpx.HTTPError as exc:
            raise describe_http_failure(
                exc,
                url=self._endpoint.base_url,
                read_timeout=read_timeout,
            ) from exc

        tail = parsed.flush()
        if tail is not None:
            tail.stats = self._stats(request, parsed, started, first_token_at)
            yield tail
        elif not parsed.done_emitted:
            raise BackendError(
                f"{self._endpoint.base_url} closed the stream before signalling completion"
            )

    def _stats(
        self,
        request: GenerationRequest,
        parsed: _AnthropicSseParser,
        started: float,
        first_token_at: float | None,
    ):
        return measure_stream(
            request.model,
            self.name,
            prompt_tokens=parsed.prompt_tokens,
            completion_tokens=parsed.completion_tokens,
            fallback_completion_tokens=parsed.chunks,
            started=started,
            first_token_at=first_token_at,
        )

    async def ping(self) -> BackendStatus:
        if not self._api_key:
            return BackendStatus(
                reachable=False,
                error=f"{self._display_name} has no API key; set {self._endpoint.api_key_env} "
                "in .env",
            )
        return BackendStatus(reachable=True, version="api key configured")

    async def list_models(self) -> list[RemoteModel]:
        self._require_key()
        response = await self._get("/models")
        if response.status_code != 200:
            raise self._http_error(response.status_code, response.text)
        return [RemoteModel(name=str(item.get("id") or "")) for item in response.json()["data"]]

    async def loaded_models(self) -> list[LoadedModel] | None:
        # Nothing is resident on this machine, so there is nothing to report or unload.
        return []

    async def preload(self, request: GenerationRequest) -> None:
        raise BackendError(f"{self._display_name} runs remotely and cannot be preloaded")

    async def unload_model(self, model_name: str) -> None:
        raise BackendError(f"{self._display_name} runs remotely and holds no local memory")

    async def _get(self, path: str) -> httpx.Response:
        try:
            async with open_client(
                self._endpoint, transport=self._transport, headers=self._headers()
            ) as client:
                return await bounded_get(client, path)
        except httpx.HTTPError as exc:
            raise describe_http_failure(
                exc,
                url=self._endpoint.base_url,
                read_timeout=self._endpoint.timeout_seconds,
            ) from exc
