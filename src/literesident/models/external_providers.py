# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Vendors connected from the chat UI, persisted without their keys.

``config/settings.yaml`` is authored by hand and committed, so it stays the place where the nine
known vendors are tuned. A vendor added through the Connect panel is different: it is this
machine's own state, it changes while the app runs, and it must never carry a credential. Its
endpoint, protocol and model ids therefore go to ``data/external_providers.json`` (Git-ignored)
and the key either stays in this process's memory or is read from ``.env`` on the next start by
the same rule the built-in vendors use.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import UTC, datetime
from typing import Any

from literesident.config import (
    BUILTIN_PROVIDER_NAMES,
    EXTERNAL_PROVIDER_NAME_PATTERN,
    MAX_EXTERNAL_PROVIDERS,
    MAX_MODELS_PER_EXTERNAL_PROVIDER,
    ExternalProviderSettings,
    ProviderKind,
    Settings,
)
from literesident.models.cloud import MODEL_ID_PATTERN, MODEL_ID_SEGMENT_PATTERN

#: Kinds the adapters implement. Anything else would be stored and then fail on first use.
KINDS: tuple[ProviderKind, ...] = ("openai_compat", "anthropic", "gemini")

#: A key long enough to be real and short enough that no vendor issues one this way.
MIN_KEY_CHARS = 8
MAX_KEY_CHARS = 512
MAX_BASE_URL_CHARS = 2_048
MAX_DISPLAY_NAME_CHARS = 80

_FILE_VERSION = 1


def env_var_for(name: str) -> str:
    """The variable a restart reads this vendor's key from, if the user chooses to persist it."""
    return f"EXTERNAL_{name.upper().replace('-', '_')}_KEY"


def safe_model_ids(values: Any) -> tuple[str, ...]:
    """Keep only ids that can be interpolated into a provider URL path.

    ``models.cloud`` owns the grammar because the same characters appear in ``@provider:model``;
    an id accepted here but rejected there would be listed in the picker and fail on send.
    """
    if isinstance(values, str):
        values = [values]
    ids: list[str] = []
    for value in values or ():
        model_id = str(value).strip()
        if not model_id or model_id in ids:
            continue
        if MODEL_ID_PATTERN.fullmatch(model_id) is None:
            raise ValueError(f"model id {model_id!r} contains characters a provider URL rejects")
        for part in model_id.split("/"):
            if MODEL_ID_SEGMENT_PATTERN.fullmatch(part) is None or not part.strip("."):
                raise ValueError(f"model id {model_id!r} walks outside its model collection")
        ids.append(model_id)
    if not ids:
        raise ValueError("name at least one model id this key can reach")
    if len(ids) > MAX_MODELS_PER_EXTERNAL_PROVIDER:
        raise ValueError(
            f"one vendor contributes at most {MAX_MODELS_PER_EXTERNAL_PROVIDER} models to the list"
        )
    return tuple(ids)


def slug(display_name: str, base_url: str) -> str:
    """Derive a vendor key from its display name, falling back to the host."""
    source = re.sub(r"[^a-z0-9]+", "-", display_name.lower()).strip("-")
    if not source:
        host = (re.split(r"[/]", base_url.split("//")[-1]) + [""])[0]
        host = host.split(":")[0]
        source = re.sub(r"[^a-z0-9]+", "-", host.lower()).strip("-")
    if not source:
        raise ValueError("give the vendor a name, or a base URL whose host can be one")
    return source[:64].rstrip("-")


def connect(
    settings: Settings,
    *,
    display_name: str,
    base_url: str,
    model_ids: Any,
    kind: str = "openai_compat",
    name: str = "",
    api_key: str = "",
    api_key_env: str = "",
) -> tuple[str, ExternalProviderSettings, bool]:
    """Register a vendor for this process and persist it keylessly.

    Returns ``(vendor name, record, whether a key was held in memory)``. ``api_key`` is written
    nowhere: not to the file, not to a log, never back in a response.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    base_url = base_url.strip()
    if len(base_url) > MAX_BASE_URL_CHARS:
        raise ValueError(f"base URL must stay under {MAX_BASE_URL_CHARS:,} characters")
    label = display_name.strip()[:MAX_DISPLAY_NAME_CHARS] or base_url
    vendor = (name.strip() or slug(label, base_url)).lower()
    if EXTERNAL_PROVIDER_NAME_PATTERN.fullmatch(vendor) is None:
        raise ValueError(
            f"vendor name {vendor!r} must be 1-64 lowercase letters, digits, underscores or hyphens"
        )
    if vendor in BUILTIN_PROVIDER_NAMES:
        raise ValueError(
            f"{vendor!r} is a vendor in config/settings.yaml; pick another name for this one"
        )
    if len(settings.providers.external) >= MAX_EXTERNAL_PROVIDERS:
        already = ", ".join(sorted(settings.providers.external)) or "none"
        raise ValueError(
            f"{MAX_EXTERNAL_PROVIDERS} vendors is the limit for one build (connected: {already})"
        )
    if len(api_key.strip()) > MAX_KEY_CHARS:
        raise ValueError(f"an API key is at most {MAX_KEY_CHARS} characters")
    held_key = api_key.strip()
    if held_key and len(held_key) < MIN_KEY_CHARS:
        raise ValueError(f"an API key is at least {MIN_KEY_CHARS} characters")
    if any(char in held_key for char in "\r\n\x00"):
        raise ValueError("an API key cannot contain a line break")
    variable = api_key_env.strip().upper() or env_var_for(vendor)
    record = ExternalProviderSettings(
        base_url=base_url,
        api_key_env=variable,
        kind=kind,
        display_name=label,
        model_ids=safe_model_ids(model_ids),
        added_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    existing = settings.providers.external.get(vendor)
    if existing is not None and (
        existing.base_url != record.base_url or existing.kind != record.kind
    ):
        raise ValueError(
            f"{vendor!r} is already connected to {existing.base_url} as {existing.kind}; "
            "remove it before pointing that name somewhere else"
        )
    settings.connect_provider(vendor, record)
    if held_key:
        settings.hold_provider_key(vendor, held_key)
    save(settings)
    return vendor, record, bool(held_key)


def disconnect(settings: Settings, name: str) -> bool:
    """Remove a connected vendor and forget its in-memory key."""
    if name in BUILTIN_PROVIDER_NAMES:
        raise ValueError(f"{name!r} comes from config/settings.yaml; edit that file instead")
    removed = settings.disconnect_provider(name)
    if removed:
        save(settings)
    return removed


def records(settings: Settings) -> list[dict[str, Any]]:
    """The serialisable half of each connected vendor. A key is structurally unreachable here."""
    return [
        {
            "name": name,
            "display_name": provider.display_name,
            "base_url": provider.base_url,
            "kind": provider.kind,
            "api_key_env": provider.api_key_env,
            "model_ids": list(provider.model_ids),
            "added_at": provider.added_at,
        }
        for name, provider in sorted(settings.providers.external.items())
    ]


def save(settings: Settings) -> None:
    """Write the connected vendors through a temporary file so a crash cannot truncate the list."""
    path = settings.project_paths.providers_file
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {"version": _FILE_VERSION, "providers": records(settings)},
        indent=2,
        ensure_ascii=False,
    )
    handle = tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=".providers-", suffix=".tmp", delete=False
    )
    try:
        handle.write(payload)
        handle.close()
        os.replace(handle.name, path)
    except OSError:
        try:
            os.unlink(handle.name)
        except OSError:
            pass
        raise
