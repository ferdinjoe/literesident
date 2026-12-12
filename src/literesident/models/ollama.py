# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Ollama backend over the native streaming chat API (``POST /api/chat``).

Each response line is a JSON object. Lines with ``done: false`` carry one token in
``message.content``; the last line has ``done: true`` together with the backend's own
counts (``prompt_eval_count``, ``eval_count``, ``eval_duration``, ``load_duration``).
"""

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from literesident.config import BYTES_PER_GB, BackendEndpointSettings
from literesident.models.base import (
    BackendError,
    BackendHTTPError,
    BackendStatus,
    FinishReason,
    GenerationRequest,
    LoadedModel,
    RemoteModel,
    StreamEvent,
    measure_stream,
)
from literesident.models.http_utils import (
    bounded_get,
    bounded_request,
    client_timeout,
    describe_http_failure,
    open_client,
    read_error_excerpt,
)


def _optional_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _seconds_from_nanoseconds(value: Any) -> float | None:
    return value / 1e9 if isinstance(value, (int, float)) else None


def _chat_payload(request: GenerationRequest) -> dict[str, Any]:
    options: dict[str, Any] = {
        "temperature": request.temperature,
        "top_p": request.top_p,
        "top_k": request.top_k,
        "num_predict": request.max_tokens,
        "num_ctx": request.context_tokens,
        "num_gpu": request.num_gpu,
        "num_thread": request.num_thread,
        "stop": list(request.stop) or None,
        "seed": request.seed,
    }
    payload: dict[str, Any] = {
        "model": request.model,
        "messages": [message.model_dump() for message in request.messages()],
        "stream": True,
        "options": {key: value for key, value in options.items() if value is not None},
        # Thinking models reason by default; the resident path opts out explicitly.
        "think": request.thinking,
    }
    if request.keep_alive is not None:
        payload["keep_alive"] = request.keep_alive
    return payload


def _error_detail(status_code: int, body: str) -> str:
    try:
        detail = str(json.loads(body).get("error") or body)
    except ValueError:
        detail = body
    detail = detail.strip()[:400]
    if status_code == 404:
        detail += " (is the model installed? `ollama list` shows what Ollama has)"
    return detail


class _ChatStreamParser:
    """Consumes ``/api/chat`` lines and keeps the final counters."""

    def __init__(self) -> None:
        self.chunks = 0
        self.prompt_tokens: int | None = None
        self.completion_tokens: int | None = None
        self.load_latency_s: float | None = None
        self.backend_tokens_per_second: float | None = None
        self.finished = False

    def feed(self, line: str) -> StreamEvent | None:
        if not line.strip():
            return None
        try:
            data = json.loads(line)
        except ValueError as exc:
            raise BackendError(f"Ollama sent a line that is not JSON: {line[:200]!r}") from exc
        if not isinstance(data, dict):
            raise BackendError(f"Ollama sent an unexpected line: {line[:200]!r}")
        if data.get("error"):
            raise BackendError(f"Ollama reported an error: {data['error']}")

        content = (data.get("message") or {}).get("content") or ""
        if not data.get("done"):
            if not content:
                return None
            self.chunks += 1
            return StreamEvent(text=content)

        self.finished = True
        self.prompt_tokens = _optional_int(data.get("prompt_eval_count"))
        self.completion_tokens = _optional_int(data.get("eval_count"))
        self.load_latency_s = _seconds_from_nanoseconds(data.get("load_duration"))
        eval_seconds = _seconds_from_nanoseconds(data.get("eval_duration"))
        if self.completion_tokens and eval_seconds:
            self.backend_tokens_per_second = self.completion_tokens / eval_seconds
        reason = FinishReason.LENGTH if data.get("done_reason") == "length" else FinishReason.STOP
        return StreamEvent(text=content, done=True, finish_reason=reason)


class OllamaBackend:
    name = "ollama"

    def __init__(
        self,
        endpoint: BackendEndpointSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._endpoint = endpoint
        self._transport = transport

    @property
    def base_url(self) -> str:
        return self._endpoint.base_url

    async def stream(self, request: GenerationRequest) -> AsyncIterator[StreamEvent]:
        parsed = _ChatStreamParser()
        started = time.perf_counter()
        first_token_at: float | None = None
        read_timeout = self._endpoint.first_token_timeout_seconds
        try:
            async with open_client(
                self._endpoint,
                read_timeout=read_timeout,
                transport=self._transport,
            ) as client:
                async with client.stream(
                    "POST", "/api/chat", json=_chat_payload(request)
                ) as response:
                    if response.status_code >= 400:
                        body = await read_error_excerpt(response)
                        raise BackendHTTPError(
                            response.status_code, _error_detail(response.status_code, body)
                        )
                    async for line in response.aiter_lines():
                        event = parsed.feed(line)
                        if event is None:
                            continue
                        read_timeout = self._endpoint.timeout_seconds
                        client.timeout = client_timeout(read_timeout)
                        if event.text and first_token_at is None:
                            first_token_at = time.perf_counter()
                        if event.done:
                            event.stats = measure_stream(
                                request.model,
                                self.name,
                                prompt_tokens=parsed.prompt_tokens,
                                completion_tokens=parsed.completion_tokens,
                                fallback_completion_tokens=parsed.chunks,
                                backend_tokens_per_second=parsed.backend_tokens_per_second,
                                load_latency_s=parsed.load_latency_s,
                                started=started,
                                first_token_at=first_token_at,
                            )
                        yield event
        except httpx.HTTPError as exc:
            raise describe_http_failure(
                exc,
                url=self._endpoint.base_url,
                read_timeout=read_timeout,
            ) from exc
        if not parsed.finished:
            raise BackendError(
                f"{self._endpoint.base_url} closed the stream before signalling completion"
            )

    async def ping(self) -> BackendStatus:
        try:
            response = await self._get("/api/version")
        except BackendError as exc:
            return BackendStatus(reachable=False, error=str(exc))
        if response.status_code != 200:
            return BackendStatus(
                reachable=False, error=f"GET /api/version returned HTTP {response.status_code}"
            )
        try:
            version = str(response.json().get("version") or "unknown")
        except ValueError:
            version = "unknown"
        return BackendStatus(reachable=True, version=version)

    async def list_models(self) -> list[RemoteModel]:
        response = await self._get("/api/tags")
        if response.status_code != 200:
            raise BackendHTTPError(response.status_code, response.text)
        models: list[RemoteModel] = []
        for item in response.json().get("models", []):
            details = item.get("details") or {}
            size = item.get("size")
            models.append(
                RemoteModel(
                    name=str(item.get("name") or ""),
                    size_gb=size / BYTES_PER_GB if isinstance(size, int) else None,
                    quantization=details.get("quantization_level"),
                    parameter_size=details.get("parameter_size"),
                    context_length=_optional_int(details.get("context_length")),
                )
            )
        return models

    async def loaded_models(self) -> list[LoadedModel] | None:
        response = await self._get("/api/ps")
        if response.status_code != 200:
            raise BackendHTTPError(response.status_code, response.text)
        models: list[LoadedModel] = []
        for item in response.json().get("models", []):
            size = item.get("size")
            models.append(
                LoadedModel(
                    name=str(item.get("name") or ""),
                    size_gb=size / BYTES_PER_GB if isinstance(size, int) else None,
                )
            )
        return models

    async def preload(self, request: GenerationRequest) -> None:
        options = {
            key: value
            for key, value in {
                "num_ctx": request.context_tokens,
                "num_gpu": request.num_gpu,
                "num_thread": request.num_thread,
                "num_predict": 1,
            }.items()
            if value is not None
        }
        payload: dict[str, Any] = {
            "model": request.model,
            "prompt": "",
            "stream": False,
            "think": request.thinking,
            "options": options,
        }
        if request.keep_alive is not None:
            payload["keep_alive"] = request.keep_alive
        try:
            async with open_client(
                self._endpoint,
                read_timeout=self._endpoint.first_token_timeout_seconds,
                transport=self._transport,
            ) as client:
                response = await bounded_request(client, "POST", "/api/generate", json=payload)
        except httpx.HTTPError as exc:
            raise describe_http_failure(
                exc,
                url=self._endpoint.base_url,
                read_timeout=self._endpoint.first_token_timeout_seconds,
            ) from exc
        if response.status_code >= 400:
            raise BackendHTTPError(
                response.status_code,
                _error_detail(response.status_code, response.text),
            )

    async def unload_model(self, model_name: str) -> None:
        try:
            async with open_client(self._endpoint, transport=self._transport) as client:
                response = await bounded_request(
                    client,
                    "POST",
                    "/api/generate",
                    json={"model": model_name, "prompt": "", "keep_alive": 0, "stream": False},
                )
        except httpx.HTTPError as exc:
            raise describe_http_failure(
                exc,
                url=self._endpoint.base_url,
                read_timeout=self._endpoint.timeout_seconds,
            ) from exc
        if response.status_code >= 400:
            raise BackendHTTPError(
                response.status_code, _error_detail(response.status_code, response.text)
            )

    async def _get(self, path: str) -> httpx.Response:
        try:
            async with open_client(self._endpoint, transport=self._transport) as client:
                return await bounded_get(client, path)
        except httpx.HTTPError as exc:
            raise describe_http_failure(
                exc,
                url=self._endpoint.base_url,
                read_timeout=self._endpoint.timeout_seconds,
            ) from exc
