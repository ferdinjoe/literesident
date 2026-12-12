# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""HTTP plumbing shared by the backends."""

from collections.abc import Mapping
from typing import Any

import httpx

from literesident.config import BackendEndpointSettings
from literesident.models.base import BackendError, BackendTimeoutError, BackendUnavailableError

CONNECT_TIMEOUT_SECONDS = 5.0


def client_timeout(seconds: float) -> httpx.Timeout:
    return httpx.Timeout(seconds, connect=CONNECT_TIMEOUT_SECONDS)


def open_client(
    endpoint: BackendEndpointSettings,
    *,
    read_timeout: float | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    headers: Mapping[str, str] | None = None,
) -> httpx.AsyncClient:
    """A fresh client per call.

    Inference takes seconds, so one loopback TCP connection per request is noise. It
    also frees callers from managing client lifetimes: the CLI runs a fresh event loop
    for every turn, and dropping a client mid-stream reliably cancels generation.

    ``headers`` is where a provider's Authorization header belongs, so the key can never
    be interpolated into a URL that error messages and logs quote.

    ``trust_env`` stays off: an inherited ``HTTPS_PROXY`` would otherwise hand the
    Authorization header to whatever process set that variable. ``follow_redirects`` stays
    off so a redirect cannot move the key to another origin.
    """
    return httpx.AsyncClient(
        base_url=endpoint.base_url,
        timeout=client_timeout(endpoint.timeout_seconds if read_timeout is None else read_timeout),
        transport=transport,
        headers=dict(headers or {}),
        trust_env=False,
        follow_redirects=False,
    )


#: Only a sentence or two of an error body is ever quoted, so that is all that is buffered.
ERROR_BODY_LIMIT = 4096


async def read_error_excerpt(response: httpx.Response, limit: int = ERROR_BODY_LIMIT) -> str:
    """At most ``limit`` bytes of a response body, decoded leniently.

    ``response.text`` after ``aread()`` buffers whatever a hostile or misconfigured backend
    decides to send, which is how a 400 becomes an out-of-memory crash.
    """
    collected = bytearray()
    try:
        async for part in response.aiter_bytes():
            remaining = limit - len(collected)
            if remaining <= 0:
                break
            collected.extend(part[:remaining])
    except httpx.HTTPError:
        pass
    finally:
        await response.aclose()
    return collected.decode("utf-8", errors="replace")


#: A model catalogue is a list of names; anything larger is not a catalogue.
CATALOGUE_BODY_LIMIT = 4 * 1024 * 1024


async def bounded_request(
    client: httpx.AsyncClient,
    method: str,
    path: str,
    *,
    json: Any | None = None,
    limit: int = CATALOGUE_BODY_LIMIT,
) -> httpx.Response:
    """A request that refuses a body over ``limit`` bytes instead of buffering it.

    ``client.get`` and ``client.post`` read the entire response before returning, so one
    lying backend would be enough to exhaust the RAM the whole service exists to protect.
    The returned response has its body materialised, so ``.json()`` and ``.text`` work.
    """
    async with client.stream(method, path, json=json) as response:
        body = bytearray()
        async for part in response.aiter_bytes():
            body.extend(part)
            if len(body) > limit:
                raise BackendError(
                    f"{response.request.url} exceeded the {limit:,}-byte response limit"
                )
        return httpx.Response(
            status_code=response.status_code,
            headers=list(response.headers.raw),
            request=response.request,
            content=bytes(body),
        )


async def bounded_get(
    client: httpx.AsyncClient, path: str, *, limit: int = CATALOGUE_BODY_LIMIT
) -> httpx.Response:
    return await bounded_request(client, "GET", path, limit=limit)


def describe_provider_failure(
    status_code: int,
    *,
    display_name: str,
    api_key_env: str,
    detail: str,
) -> str:
    """Turn a provider error status into something the user can act on.

    The key itself is never part of any of these strings, and the response body is
    shortened because some vendors echo request fields back.
    """
    excerpt = detail.strip().replace("\n", " ")[:200]
    suffix = f": {excerpt}" if excerpt else ""
    if status_code in (401, 403):
        return (
            f"{display_name} rejected the credentials (HTTP {status_code}). Set a valid "
            f"{api_key_env} in .env and make sure it is allowed to use this model."
        )
    if status_code == 404:
        return (
            f"{display_name} has no such model (HTTP 404). Check the model id in "
            f"config/models.yaml{suffix}."
        )
    if status_code == 429:
        return (
            f"{display_name} is rate-limiting this key or the quota is exhausted (HTTP 429). "
            f"Wait for the provider to recover, or pick a local model{suffix}."
        )
    if status_code >= 500:
        return (
            f"{display_name} reported a server-side failure (HTTP {status_code}). The request "
            f"reached them but produced no answer{suffix}."
        )
    return f"{display_name} rejected the request (HTTP {status_code}){suffix}"


def describe_http_failure(
    exc: Exception,
    *,
    url: str,
    read_timeout: float | None = None,
) -> BackendError:
    """Classify an httpx failure.

    The split matters for safety. "Never reached" (unavailable) means no work was
    started, so a fallback backend may take over. "Went silent mid-stream" does not
    permit that, because the first attempt may already have produced output.
    """
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)):
        return BackendUnavailableError(f"cannot connect to {url}: {_cause(exc)}")
    if isinstance(exc, httpx.ReadTimeout):
        limit = f" {read_timeout:g} s" if read_timeout else ""
        return BackendTimeoutError(
            f"{url} accepted the request but then sent nothing for more than{limit}; "
            "the backend may be overloaded, or the prompt is very long for this CPU"
        )
    if isinstance(exc, httpx.TimeoutException):
        return BackendTimeoutError(f"{url} timed out: {_cause(exc)}")
    return BackendError(f"communication with {url} failed: {_cause(exc)}")


def _cause(exc: Exception) -> str:
    reason = exc.__cause__ or exc
    return str(reason) or reason.__class__.__name__
