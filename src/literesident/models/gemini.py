# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Backend for Google's Gemini API (``models/{id}:streamGenerateContent?alt=sse``).

Gemini speaks neither the OpenAI nor the Anthropic shape: turns are ``contents`` with the
``user``/``model`` roles, the system prompt is ``systemInstruction``, sampling lives in
``generationConfig``, and usage arrives on every chunk as ``usageMetadata``. Parts flagged
as ``thought`` are skipped so a reasoning phase cannot consume the visible answer budget.

The key goes in the ``x-goog-api-key`` header rather than the query string, so it cannot be
echoed back inside a URL that an error message or a log line would quote.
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


def _request_body(request: GenerationRequest, endpoint: ProviderEndpointSettings) -> dict:
    messages = request.messages()
    system = [message.content for message in messages if message.role == "system"]
    contents: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "system":
            continue
        role = "model" if message.role == "assistant" else "user"
        text = message.content if message.role != "tool" else f"Tool output: {message.content}"
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"][0]["text"] += f"\n\n{text}"
        else:
            contents.append({"role": role, "parts": [{"text": text}]})
    if contents and contents[0]["role"] != "user":
        contents.insert(0, {"role": "user", "parts": [{"text": "(context)"}]})
    body: dict[str, Any] = {
        "contents": contents,
        "generationConfig": {
            "maxOutputTokens": request.max_tokens,
            "temperature": request.temperature,
            "topP": request.top_p,
            "topK": request.top_k,
            "stopSequences": list(request.stop) or None,
            "candidateCount": 1,
        },
    }
    if system:
        body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system)}]}
    body["generationConfig"] = {
        key: value for key, value in body["generationConfig"].items() if value is not None
    }
    body.update(endpoint.request_extra)
    return body


class _GeminiSseParser:
    """Reads streamed ``generateContent`` chunks and their ``usageMetadata``."""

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
        if not data or data == "[DONE]":
            return self._completion_event()
        try:
            chunk = json.loads(data)
        except ValueError as exc:
            raise BackendError(f"the server sent a line that is not JSON: {data[:200]!r}") from exc
        if not isinstance(chunk, dict):
            raise BackendError(f"the server sent an unexpected event: {data[:200]!r}")
        if chunk.get("error"):
            raise BackendError(f"{self._server_url} reported an error: {chunk['error']}")
        usage = chunk.get("usageMetadata")
        if isinstance(usage, dict):
            self.prompt_tokens = _int(usage, "promptTokenCount", self.prompt_tokens)
            self.completion_tokens = _int(usage, "candidatesTokenCount", self.completion_tokens)
        blocked = chunk.get("promptFeedback") or {}
        if blocked.get("blockReason"):
            raise BackendError(
                f"{_display(blocked['blockReason'])} stopped this prompt before an answer "
                "was generated"
            )
        text = ""
        for candidate in chunk.get("candidates") or []:
            for part in (candidate.get("content") or {}).get("parts") or []:
                if part.get("thought"):
                    continue
                text += part.get("text") or ""
            reason = candidate.get("finishReason")
            if reason:
                self.finish_reason = (
                    FinishReason.LENGTH if reason == "MAX_TOKENS" else FinishReason.STOP
                )
        if text:
            self.chunks += 1
        if self.finish_reason is not None:
            return self._completion_event(text)
        return StreamEvent(text=text) if text else None

    def flush(self) -> StreamEvent | None:
        return self._completion_event()

    def _completion_event(self, text: str = "") -> StreamEvent | None:
        if self.finish_reason is None or self.done_emitted:
            return StreamEvent(text=text) if text else None
        self.done_emitted = True
        return StreamEvent(text=text, done=True, finish_reason=self.finish_reason)


def _display(block_reason: str) -> str:
    return f"A safety filter ({str(block_reason).lower().replace('_', ' ')})"


def _int(container: dict, key: str, current: int | None) -> int | None:
    value = container.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else current


class GeminiBackend:
    """One hosted Google account, addressed by the provider settings and its key."""

    runs_remotely = True

    def __init__(
        self,
        endpoint: ProviderEndpointSettings,
        *,
        name: str = "gemini",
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
        return {"x-goog-api-key": self._api_key or "", **self._endpoint.extra_headers}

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
        parsed = _GeminiSseParser(self._endpoint.base_url)
        started = time.perf_counter()
        first_token_at: float | None = None
        read_timeout = self._endpoint.first_token_timeout_seconds
        path = f"/models/{request.model}:streamGenerateContent"
        try:
            async with open_client(
                self._endpoint,
                read_timeout=read_timeout,
                transport=self._transport,
                headers=self._headers(),
            ) as client:
                async with client.stream(
                    "POST",
                    path,
                    params={"alt": "sse"},
                    json=_request_body(request, self._endpoint),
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
        if tail is not None and (tail.text or tail.done):
            if tail.done:
                tail.stats = self._stats(request, parsed, started, first_token_at)
            yield tail
        elif not parsed.done_emitted:
            raise BackendError(
                f"{self._endpoint.base_url} closed the stream before signalling completion"
            )

    def _stats(
        self,
        request: GenerationRequest,
        parsed: _GeminiSseParser,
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
        models: list[RemoteModel] = []
        for item in response.json().get("models", []):
            name = str(item.get("name") or "").removeprefix("models/")
            if name:
                models.append(RemoteModel(name=name))
        return models

    async def loaded_models(self) -> list[LoadedModel] | None:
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
