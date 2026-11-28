"""HTTP plumbing shared by the backends."""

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
) -> httpx.AsyncClient:
    """A fresh client per call.

    Inference takes seconds, so one loopback TCP connection per request is noise. It
    also frees callers from managing client lifetimes: the CLI runs a fresh event loop
    for every turn, and dropping a client mid-stream reliably cancels generation.
    """
    return httpx.AsyncClient(
        base_url=endpoint.base_url,
        timeout=client_timeout(endpoint.timeout_seconds if read_timeout is None else read_timeout),
        transport=transport,
    )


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
