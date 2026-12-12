# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Request guards for a server that lives on loopback but is driven from a browser.

The binding default is ``127.0.0.1``, so the machine is not exposed to the network. That is not
the whole story: any page the user opens can aim requests at loopback, and a DNS record that
resolves a hostile hostname to ``127.0.0.1`` makes a remote site *look* loopback to the browser.
Three checks follow:

``browser_request_check``
    A request carrying browser markers must arrive with a ``Host`` the user actually typed, and
    an ``Origin``/``Referer`` that agrees with it. A rebound name carries the attacker's
    hostname, and a cross-site page carries the other site's origin, so both are refused before
    any model work starts. A client library sends neither marker; it is judged only by the bind
    address, which is what local-first already promises.
``body_check``
    Rejects an over-long or un-declarable body before any bytes are buffered. The framework
    reads a JSON body whole, so the ceiling has to be enforced at the header stage.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

#: Host names that always address this machine, whatever the user typed in the address bar.
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

#: Headers only a browser sends, or sends on a page's behalf. Their absence means the caller is a
#: client library, which a rebound DNS record cannot trick into sending its own hostname.
BROWSER_MARKERS = ("origin", "referer", "sec-fetch-mode", "sec-fetch-site")


@dataclass(frozen=True)
class RequestRejection:
    """Why a request never reached a route, and what to tell the caller."""

    status_code: int
    code: str
    message: str


def host_of(value: str) -> tuple[str, int | None]:
    """``(lowercase host, port)`` of a ``Host`` value; IPv6 brackets are removed."""
    parts = urlsplit(f"//{value.strip()}")
    try:
        port = parts.port
    except ValueError:
        return "", None
    return (parts.hostname or "").lower().rstrip("."), port


def is_loopback_host(host: str) -> bool:
    value = host.strip("[]").strip().lower().rstrip(".")
    if value in LOOPBACK_HOSTS or value.endswith(".localhost"):
        return True
    if value.startswith("127."):
        octets = value[4:].split(".")
        return len(octets) == 3 and all(part.isdigit() and 0 <= int(part) < 256 for part in octets)
    return value in {"ip6-localhost", "ip6-loopback"}


def allowed_hosts(bind_host: str, configured: list[str]) -> set[str]:
    """The ``Host`` names accepted for this installation, ports and brackets removed."""
    hosts = {(host_of(bind_host)[0] or bind_host).strip().lower()} if bind_host else set()
    hosts.update(host_of(item)[0] or item.strip().lower() for item in configured)
    return {host for host in hosts if host}


def _hostname(value: str) -> str:
    return (urlsplit(value).hostname or "").lower()


def browser_request_check(
    headers: dict[str, str],
    *,
    bind_host: str,
    extra_hosts: list[str],
) -> RequestRejection | None:
    """Refuse a browser request that did not come from this machine's own address.

    ``headers`` keys must already be lowercase.
    """
    if not any(name in headers for name in BROWSER_MARKERS):
        return None
    host_name, _ = host_of(headers.get("host", ""))
    accepted = allowed_hosts(bind_host, extra_hosts) | set(LOOPBACK_HOSTS)
    if host_name and host_name not in accepted and not is_loopback_host(host_name):
        alternatives = " or ".join(sorted(accepted - {host_name})[:3])
        return RequestRejection(
            status_code=400,
            code="host_not_allowed",
            message=(
                f"unexpected host name {host_name!r}. LiteResident serves the machine it runs "
                f"on, so open it as {alternatives}; add api.allowed_hosts in "
                "config/settings.yaml if another name is really yours."
            ),
        )
    if headers.get("sec-fetch-site", "").strip().lower() == "cross-site":
        return RequestRejection(
            status_code=403,
            code="cross_site_request",
            message=(
                "this request was made by another website. LiteResident spends CPU and RAM on "
                "every answer, so only its own page may ask."
            ),
        )
    for name in ("origin", "referer"):
        value = headers.get(name, "").strip()
        if not value or value.lower() == "null":
            # "null" is a sandboxed or file:// document: it has no comparable host and cannot
            # read the response back, so refusing it would only break local testing.
            continue
        origin_host = _hostname(value)
        if origin_host not in accepted and not is_loopback_host(origin_host):
            return RequestRejection(
                status_code=403,
                code="cross_origin_request",
                message=(
                    f"the {name} {value!r} is not this machine, so this request is not from the "
                    "chat page."
                ),
            )
    return None


#: Methods that carry a body this API parses. A bodyless method needs no size decision.
_BODY_METHODS = frozenset({"POST", "PUT", "PATCH"})


def body_check(method: str, headers: dict[str, str], limit: int) -> RequestRejection | None:
    """Reject a body that is too large, or whose size was never declared."""
    if method.upper() not in _BODY_METHODS:
        return None
    if "chunked" in headers.get("transfer-encoding", "").lower():
        return RequestRejection(
            status_code=411,
            code="length_required",
            message=(
                "a request body must declare Content-Length so its size can be checked before "
                "the bytes are buffered"
            ),
        )
    declared = headers.get("content-length", "").strip()
    if declared.isdigit() and int(declared) > limit:
        return RequestRejection(
            status_code=413,
            code="request_body_too_large",
            message=(
                f"a request body may be at most {limit:,} bytes; this one declares "
                f"{int(declared):,}. Attach the material as a document instead of inlining it, "
                "or raise api.max_request_body_bytes in config/settings.yaml."
            ),
        )
    return None


#: Sent with every response. The UI is a single same-origin page whose script and stylesheet are
#: separate files, so nothing legitimate reaches another origin and no inline script is needed:
#: ``script-src 'self'`` blocks an injected ``<script>`` outright, and ``connect-src 'self'``
#: would keep even a working injection from phoning home. ``frame-ancestors`` stops a page from
#: hosting the chat and clicking send for a victim.
SECURITY_HEADERS: dict[str, str] = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "font-src 'self'; connect-src 'self'; form-action 'self'; frame-ancestors 'none'; "
        "base-uri 'none'; object-src 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": (
        "camera=(), microphone=(), geolocation=(), payment=(), usb=(), clipboard-read=()"
    ),
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cache-Control": "no-store",
}

ASGIApp = Callable[[dict[str, Any], Any, Any], Awaitable[None]]


class HardeningMiddleware:
    """Pure ASGI middleware: header-stage guards plus the response headers on every route.

    It is deliberately not a ``BaseHTTPMiddleware`` subclass. That helper wraps every send in an
    anyio task group, which is the layer that has historically broken cancellation for
    ``/v1/chat/completions`` streaming; a raw ASGI wrapper forwards the stream untouched.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        bind_host: str,
        allowed_hosts: list[str],
        max_body_bytes: int,
    ) -> None:
        self.app = app
        self.bind_host = bind_host
        self.allowed_hosts = list(allowed_hosts)
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers") or []
        }
        rejection = body_check(scope.get("method", ""), headers, self.max_body_bytes)
        if rejection is None:
            rejection = browser_request_check(
                headers, bind_host=self.bind_host, extra_hosts=self.allowed_hosts
            )
        if rejection is not None:
            await self._reject(rejection, send)
            return

        async def send_hardened(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                raw = list(message.get("headers") or [])
                present = {key.decode("latin-1").lower() for key, _ in raw}
                raw.extend(
                    (name.lower().encode("latin-1"), value.encode("latin-1"))
                    for name, value in SECURITY_HEADERS.items()
                    if name.lower() not in present
                )
                message = {**message, "headers": raw}
            await send(message)

        await self.app(scope, receive, send_hardened)

    @staticmethod
    async def _reject(rejection: RequestRejection, send: Any) -> None:
        body = json.dumps({"error": {"message": rejection.message, "type": rejection.code}})
        encoded = body.encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": rejection.status_code,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(encoded)).encode("latin-1")),
                    *(
                        (name.lower().encode("latin-1"), value.encode("latin-1"))
                        for name, value in SECURITY_HEADERS.items()
                    ),
                ],
            }
        )
        await send({"type": "http.response.body", "body": encoded})
