# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Configuration loading.

All tunables live in ``config/settings.yaml`` and are validated by the pydantic models
below. Unknown keys are rejected, so a typo fails at startup instead of silently
disabling a safeguard.

Two optional override channels exist:

* ``LITERESIDENT_SETTINGS`` - path to an alternative settings file.
* ``LITERESIDENT__<section>__<key>`` - replaces one scalar, read from the process
  environment and from a ``.env`` file in the project root (the process environment
  wins). Example: ``LITERESIDENT__RESIDENT_MODEL__MODEL_NAME=qwen38-27b-cpu``. The value
  ``none`` unsets an optional field. Secrets belong in ``.env``, never in the YAML.

Relative paths are resolved against the project root, which is the parent of the
directory holding the settings file (``<root>/config/settings.yaml``).
"""

import copy
import json
import logging
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import yaml
from dotenv import dotenv_values
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

BackendName = Literal[
    "ollama",
    "llama_cpp",
    "llama_cpp_sharded",
    "openai",
    "anthropic",
    "gemini",
    "dashscope",
    "deepseek",
    "mistral",
    "groq",
    "xai",
    "openrouter",
]

#: Backends that run a model on this machine. Everything else in :data:`BackendName` is a
#: cloud provider selected by an API key, and it is never reachable without one.
LOCAL_BACKEND_NAMES: tuple[str, ...] = ("ollama", "llama_cpp", "llama_cpp_sharded")

#: A profile can name a third-party inference engine that runs on this machine - ``coli serve``,
#: Magnitude's local server - instead of one of the runtimes above. The prefix keeps such a name
#: out of :data:`BackendName` while still telling :func:`is_provider_backend` that the weights are
#: local, so the RAM guard applies to it exactly as it applies to a native load.
EXTERNAL_ENGINE_PREFIX = "external:"
_ENGINE_KEY_PATTERN = r"[a-z0-9][a-z0-9._-]{0,31}"
_EXTERNAL_ENGINE_KEY = re.compile(_ENGINE_KEY_PATTERN)

ExternalEngineName = Annotated[
    str,
    StringConstraints(pattern=rf"^{EXTERNAL_ENGINE_PREFIX}{_ENGINE_KEY_PATTERN}$"),
]


def external_engine_key(name: str) -> str | None:
    """The configured engine id behind an ``external:<id>`` backend name, or None."""
    if not name.startswith(EXTERNAL_ENGINE_PREFIX):
        return None
    key = name[len(EXTERNAL_ENGINE_PREFIX) :]
    return key if _EXTERNAL_ENGINE_KEY.fullmatch(key) else None


def is_external_backend(name: str) -> bool:
    return external_engine_key(name) is not None

#: Wire protocol a provider speaks. ``openai_compat`` covers every vendor that publishes an
#: OpenAI-compatible ``/chat/completions`` endpoint, so one adapter serves them all.
ProviderKind = Literal["openai_compat", "anthropic", "gemini"]

#: Settings use GB as their unit; this divisor matches what the OS reports.
BYTES_PER_GB = 1024**3

ENV_PREFIX = "LITERESIDENT__"
ENV_SEPARATOR = "__"
SETTINGS_ENV_VAR = "LITERESIDENT_SETTINGS"
SETTINGS_RELATIVE_PATH = Path("config") / "settings.yaml"

DEFAULT_RESIDENT_SYSTEM_PROMPT = (
    "You are LiteResident, a local assistant running entirely on the user's own CPU-only\n"
    "laptop. Help with the user's request directly and concisely.\n"
    "\n"
    "- Be accurate. If you are unsure or do not know, say so plainly instead of guessing.\n"
    "- Answer in the language of the request. For Tamil-English academic work, give Tamil\n"
    "  and English side by side when the user asks for both.\n"
    "- Prefer short paragraphs and simple lists. Use Markdown only when it helps.\n"
    "- Do not claim to have read documents you were not given.\n"
)

_FORBID_EXTRA = ConfigDict(extra="forbid")


class ConfigError(Exception):
    """Settings could not be found, parsed, or failed validation."""


# --------------------------------------------------------------------------------------
# Settings sections
# --------------------------------------------------------------------------------------


class HardwareSettings(BaseModel):
    model_config = _FORBID_EXTRA

    total_ram_gb: float = Field(32, gt=0)
    reserved_system_ram_gb: float = Field(8, ge=0)
    max_model_ram_gb: float = Field(20, gt=0)
    cpu_threads: int = Field(16, ge=1)
    min_free_after_load_gb: float = Field(2, ge=0)
    ram_estimate_overhead: float = Field(1.3, ge=1)

    @model_validator(mode="after")
    def budget_must_fit_beside_reserved_ram(self):
        usable = self.total_ram_gb - self.reserved_system_ram_gb
        if self.max_model_ram_gb > usable:
            raise ValueError(
                f"hardware.max_model_ram_gb ({self.max_model_ram_gb:g}) exceeds "
                f"total_ram_gb - reserved_system_ram_gb ({usable:g})"
            )
        return self

    @property
    def model_budget_gb(self) -> float:
        """Upper bound on RAM held by loaded models at any one time."""
        return min(self.max_model_ram_gb, self.total_ram_gb - self.reserved_system_ram_gb)


class PathsSettings(BaseModel):
    model_config = _FORBID_EXTRA

    documents_dir: Path = Path("data/documents")
    indexes_dir: Path = Path("data/indexes")
    knowledge_dir: Path = Path("data/knowledge")
    cache_dir: Path = Path("data/cache")
    logs_dir: Path = Path("data/logs")
    memory_dir: Path = Path("data/memory")
    packs_dir: Path = Path("capability_packs")
    #: Where vendors connected from the chat UI are kept. Keys never are; see
    #: :mod:`literesident.models.external_providers`.
    providers_file: Path = Path("data/external_providers.json")


class BackendEndpointSettings(BaseModel):
    model_config = _FORBID_EXTRA

    base_url: str
    timeout_seconds: float = Field(300.0, gt=0)
    first_token_timeout_seconds: float = Field(900.0, gt=0)
    process_names: tuple[str, ...] = ()

    @model_validator(mode="after")
    def first_token_timeout_must_cover_stream_idle(self):
        if self.first_token_timeout_seconds < self.timeout_seconds:
            raise ValueError("first_token_timeout_seconds must be at least timeout_seconds")
        return self

    @field_validator("base_url")
    @classmethod
    def base_url_must_be_http(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value.startswith(("http://", "https://")):
            raise ValueError(f"base_url must start with http:// or https://, got {value!r}")
        return value


class OpenAiCompatEndpointSettings(BackendEndpointSettings):
    """An OpenAI-compatible ``/v1`` server (llama.cpp's llama-server).

    The OpenAI format has no portable switch for a model's reasoning phase, so the JSON
    that turns it off is configuration: ``request_extra`` is merged into every request
    body, ``no_thinking_extra`` only when the caller asks for no thinking.
    """

    request_extra: dict[str, Any] = Field(default_factory=dict)
    no_thinking_extra: dict[str, Any] = Field(
        default_factory=lambda: {"chat_template_kwargs": {"enable_thinking": False}}
    )


class ShardWarmupSettings(BaseModel):
    """An optional sequential pass over the stream shards, after the load and before chat traffic.

    Off by default. Pre-load prefetching was measured and rejected on this host
    (docs/model_sharding.md: 546.97 s to read 21.79 GiB, first token at ~615 s instead of 268 s),
    so this pass runs only after the model is already loaded and only when the cache probe says
    the shards are cold.
    """

    model_config = _FORBID_EXTRA

    enabled: bool = False
    chunk_mib: int = Field(4, ge=1, le=64)
    skip_when_warm: bool = True
    require_free_ram: bool = True

    @property
    def chunk_bytes(self) -> int:
        return self.chunk_mib * (BYTES_PER_GB // 1024)


class ShardAdmissionSettings(BaseModel):
    """Window and page-residency checks applied to a native shard load.

    Both rules use the artifact's own numbers - the stream total from the manifest and the expert
    count from the GGUF core header - so neither depends on a profile being labelled by hand.
    The MoE rule refuses; the residency rule only reports, because free RAM moves while the
    service runs and the RAM guard already owns admission.
    """

    model_config = _FORBID_EXTRA

    refuse_moe_under_window: bool = True
    report_page_pressure: bool = True


class ShardedLlamaCppEndpointSettings(OpenAiCompatEndpointSettings):
    """A managed llama-server process with native layer-shard streaming."""

    base_url: str = "http://127.0.0.1:0/v1"
    executable: Path = Path(".scratch/llama.cpp/build/bin/Release/llama-server.exe")
    artifacts_root: Path = Path("data/runtime_shards")
    shard_window_mib: int = Field(512, ge=1)
    startup_timeout_seconds: float = Field(900.0, gt=0)
    shutdown_timeout_seconds: float = Field(15.0, gt=0)
    poll_interval_seconds: float = Field(0.2, gt=0)
    warmup: ShardWarmupSettings = Field(default_factory=ShardWarmupSettings)
    admission: ShardAdmissionSettings = Field(default_factory=ShardAdmissionSettings)


class ExternalEngineLaunchSettings(BaseModel):
    """How LiteResident may start an engine it owns.

    Nothing is installed, downloaded or looked up on ``PATH``: ``command`` is a path to a file
    that must already exist, and starting it without that path is refused. Without this section
    the engine is only connected to, never started.
    """

    model_config = _FORBID_EXTRA

    command: str = Field(min_length=1)
    args: tuple[str, ...] = ()
    cwd: Path | None = None
    env: dict[str, str] = Field(default_factory=dict)
    ready_timeout_seconds: float = Field(600.0, gt=0)
    poll_interval_seconds: float = Field(0.5, gt=0)
    shutdown_timeout_seconds: float = Field(15.0, gt=0)


class ExternalEngineSettings(OpenAiCompatEndpointSettings):
    """A third-party inference engine running on this machine behind its own HTTP server.

    Off unless ``enabled`` is set, and a profile is reachable only while its engine is. This is
    deliberately *not* the ``providers.external`` map: those are cloud vendors reached with a key,
    these are local programs whose weights occupy this laptop's RAM.
    """

    enabled: bool = False
    display_name: str = ""
    #: Tool calling is passed through only when the engine documents it. Otherwise a request that
    #: carries ``tools`` is refused rather than answered with prose pretending to be a tool loop.
    supports_tools: bool = False
    launch: ExternalEngineLaunchSettings | None = None


class BackendsSettings(BaseModel):
    model_config = _FORBID_EXTRA

    ollama: BackendEndpointSettings = Field(
        default_factory=lambda: BackendEndpointSettings(
            base_url="http://127.0.0.1:11434", process_names=("ollama", "ollama app")
        )
    )
    llama_cpp: OpenAiCompatEndpointSettings = Field(
        default_factory=lambda: OpenAiCompatEndpointSettings(
            base_url="http://127.0.0.1:8080/v1", process_names=("llama-server",)
        )
    )
    llama_cpp_sharded: ShardedLlamaCppEndpointSettings = Field(
        default_factory=ShardedLlamaCppEndpointSettings
    )
    #: Engine id -> endpoint. Empty by default, so an unconfigured build cannot reach one.
    external: dict[str, ExternalEngineSettings] = Field(default_factory=dict)

    @field_validator("external")
    @classmethod
    def external_keys_are_addressable(cls, value: dict[str, ExternalEngineSettings]):
        for key in value:
            if not _EXTERNAL_ENGINE_KEY.fullmatch(key):
                raise ValueError(
                    f"backends.external key {key!r} must be lowercase letters, digits, "
                    ". _ or -, at most 32 characters"
                )
        return value

    def enabled_external(self) -> dict[str, ExternalEngineSettings]:
        return {key: cfg for key, cfg in self.external.items() if cfg.enabled}

    def endpoint(self, name: BackendName) -> BackendEndpointSettings:
        return getattr(self, name)


class ProviderEndpointSettings(OpenAiCompatEndpointSettings):
    """One cloud vendor, plus where its API key is read from.

    The key is deliberately not a field here: it is resolved from the environment by
    :func:`load_settings` and held privately on :class:`Settings`, so it can never be
    serialised into a settings dump, a health response, or a log line.
    """

    kind: ProviderKind = "openai_compat"
    display_name: str = ""
    api_key_env: str = Field(min_length=1)
    extra_headers: dict[str, str] = Field(default_factory=dict)
    # Hosted APIs reject llama.cpp's chat-template switch, so providers start without it.
    no_thinking_extra: dict[str, Any] = Field(default_factory=dict)
    #: OpenAI itself rejects an unknown ``top_k``, so it is only sent when a vendor says so.
    supports_top_k: bool = False

    @field_validator("api_key_env")
    @classmethod
    def api_key_env_looks_like_a_variable(cls, value: str) -> str:
        value = value.strip()
        if not value.replace("_", "").isalnum() or value[0].isdigit():
            raise ValueError(f"api_key_env must be an environment variable name, got {value!r}")
        return value.upper()

    @field_validator("base_url")
    @classmethod
    def cloud_base_url_stays_encrypted(cls, value: str) -> str:
        """A vendor key must never be sent in cleartext, unless the host is this machine.

        Local hosts cover the test transports and a self-hosted OpenAI-compatible gateway;
        the loopback rule mirrors how the service binds itself.
        """
        host = (urlsplit(value).hostname or "").lower()
        if value.startswith("https://") or host in {"127.0.0.1", "localhost", "::1"}:
            return value
        raise ValueError(
            f"provider base_url must use https:// so the API key stays encrypted, got {value!r}"
        )


#: Providers whose wire format is not the OpenAI one. Everything else in the catalogue is
#: assumed to speak ``/chat/completions`` unless settings.yaml says otherwise.
PROVIDER_DEFAULT_KINDS: dict[str, ProviderKind] = {"anthropic": "anthropic", "gemini": "gemini"}

#: The vendors settings.yaml can name. Kept as data because :class:`ProvidersSettings` gains a
#: second, runtime-populated collection beside these fields and ``names()`` has to merge both.
BUILTIN_PROVIDER_NAMES: tuple[str, ...] = (
    "openai",
    "anthropic",
    "gemini",
    "dashscope",
    "deepseek",
    "mistral",
    "groq",
    "xai",
    "openrouter",
)

#: Connected vendors a single build may hold. The cap keeps the model menu and the persisted
#: file bounded without limiting anyone's real vendor list.
MAX_EXTERNAL_PROVIDERS = 8
MAX_MODELS_PER_EXTERNAL_PROVIDER = 12

#: Mirrors ``models.cloud.PROVIDER_PATTERN``: the name is used both as the ``@name:model``
#: prefix and as a settings key, so it has to satisfy the reference parser too.
EXTERNAL_PROVIDER_NAME_PATTERN = re.compile(r"[a-z0-9_-]{1,64}")

#: Shown in the model picker when settings.yaml leaves ``display_name`` out.
PROVIDER_DEFAULT_NAMES: dict[str, str] = {
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "gemini": "Google Gemini",
    "dashscope": "Alibaba Cloud Model Studio",
    "deepseek": "DeepSeek",
    "mistral": "Mistral AI",
    "groq": "Groq",
    "xai": "xAI",
    "openrouter": "OpenRouter",
}


class ExternalProviderSettings(ProviderEndpointSettings):
    """A vendor connected from the chat UI rather than authored in settings.yaml.

    ``model_ids`` are the references the user asked to keep in the picker. They are stored here,
    not in ``config/models.yaml``, because a registry entry is a hand-authored local profile with
    a RAM estimate the guard depends on, while these are remote ids the provider itself resolves.
    """

    model_ids: tuple[str, ...] = Field(default=(), max_length=MAX_MODELS_PER_EXTERNAL_PROVIDER)
    added_at: str = ""


class ProvidersSettings(BaseModel):
    """The provider catalogue. Nothing here is contacted unless a key exists in ``.env``."""

    model_config = _FORBID_EXTRA

    #: Vendors added at runtime, keyed by name. Persisted without their keys by
    #: :mod:`literesident.models.external_providers`.
    external: dict[str, ExternalProviderSettings] = Field(default_factory=dict)

    openai: ProviderEndpointSettings = Field(
        default_factory=lambda: ProviderEndpointSettings(
            base_url="https://api.openai.com/v1",
            display_name="OpenAI",
            api_key_env="OPENAI_API_KEY",
        )
    )
    anthropic: ProviderEndpointSettings = Field(
        default_factory=lambda: ProviderEndpointSettings(
            base_url="https://api.anthropic.com/v1",
            display_name="Anthropic",
            api_key_env="ANTHROPIC_API_KEY",
            kind="anthropic",
        )
    )
    gemini: ProviderEndpointSettings = Field(
        default_factory=lambda: ProviderEndpointSettings(
            base_url="https://generativelanguage.googleapis.com/v1beta",
            display_name="Google Gemini",
            api_key_env="GEMINI_API_KEY",
            kind="gemini",
        )
    )
    dashscope: ProviderEndpointSettings = Field(
        default_factory=lambda: ProviderEndpointSettings(
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            display_name="Alibaba Cloud Model Studio",
            api_key_env="DASHSCOPE_API_KEY",
        )
    )
    deepseek: ProviderEndpointSettings = Field(
        default_factory=lambda: ProviderEndpointSettings(
            base_url="https://api.deepseek.com",
            display_name="DeepSeek",
            api_key_env="DEEPSEEK_API_KEY",
        )
    )
    mistral: ProviderEndpointSettings = Field(
        default_factory=lambda: ProviderEndpointSettings(
            base_url="https://api.mistral.ai/v1",
            display_name="Mistral AI",
            api_key_env="MISTRAL_API_KEY",
        )
    )
    groq: ProviderEndpointSettings = Field(
        default_factory=lambda: ProviderEndpointSettings(
            base_url="https://api.groq.com/openai/v1",
            display_name="Groq",
            api_key_env="GROQ_API_KEY",
        )
    )
    xai: ProviderEndpointSettings = Field(
        default_factory=lambda: ProviderEndpointSettings(
            base_url="https://api.x.ai/v1",
            display_name="xAI",
            api_key_env="XAI_API_KEY",
        )
    )
    openrouter: ProviderEndpointSettings = Field(
        default_factory=lambda: ProviderEndpointSettings(
            base_url="https://openrouter.ai/api/v1",
            display_name="OpenRouter",
            api_key_env="OPENROUTER_API_KEY",
        )
    )

    def names(self) -> tuple[str, ...]:
        """Every vendor this build can select: the authored ones first, then the connected ones."""
        return (*BUILTIN_PROVIDER_NAMES, *self.external)

    def get(self, name: str) -> ProviderEndpointSettings | None:
        if name in self.external:
            return self.external[name]
        return getattr(self, name, None) if name in BUILTIN_PROVIDER_NAMES else None

    @field_validator("external")
    @classmethod
    def external_vendors_are_addressable(cls, value: dict[str, ExternalProviderSettings]):
        """A name becomes a URL path segment and a ``@provider:model`` prefix, so it stays plain.

        ``models.cloud.PROVIDER_PATTERN`` is the matching half; a name accepted here that the
        reference parser rejects would connect a vendor the chat request could never select.
        """
        if len(value) > MAX_EXTERNAL_PROVIDERS:
            raise ValueError(
                f"at most {MAX_EXTERNAL_PROVIDERS} vendors can be connected at once; "
                "remove one before adding another"
            )
        for name, provider in value.items():
            if EXTERNAL_PROVIDER_NAME_PATTERN.fullmatch(name) is None:
                raise ValueError(
                    f"provider name {name!r} must be 1-64 letters, digits, underscores or hyphens"
                )
            if name in BUILTIN_PROVIDER_NAMES:
                raise ValueError(f"{name!r} is already a vendor in settings.yaml")
            for model_id in provider.model_ids:
                if not model_id or len(model_id) > 200 or any(
                    character in model_id for character in "?#%\\\r\n"
                ):
                    raise ValueError(f"model id {model_id!r} cannot be part of a provider URL")
        return value

    @model_validator(mode="after")
    def fill_the_kind_a_provider_is_known_for(self):
        """settings.yaml may retune a vendor without restating which protocol it speaks."""
        for name in BUILTIN_PROVIDER_NAMES:
            provider = getattr(self, name)
            if "kind" not in provider.model_fields_set:
                provider.kind = PROVIDER_DEFAULT_KINDS.get(name, "openai_compat")
            if not provider.display_name:
                provider.display_name = PROVIDER_DEFAULT_NAMES.get(name, name)
        for name, provider in self.external.items():
            if not provider.display_name:
                provider.display_name = name
        return self


def is_provider_backend(name: str) -> bool:
    """True when a backend name selects a cloud provider rather than local compute.

    An ``external:<id>`` engine runs here, so it is not a provider: it pays the RAM guard, and
    the guard's provider exemption must never reach it.
    """
    return name not in LOCAL_BACKEND_NAMES and not is_external_backend(name)


class ResidentModelSettings(BaseModel):
    model_config = _FORBID_EXTRA

    backend: Literal["llama_cpp_sharded"] = "llama_cpp_sharded"
    model_name: str = Field(min_length=1)
    context_tokens: int = Field(4096, ge=1)
    temperature: float = Field(0.7, ge=0, le=2)
    top_p: float = Field(0.8, gt=0, le=1)
    top_k: int = Field(20, ge=1)
    num_gpu: int = Field(0, ge=0)
    fallback_backend: None = None
    fallback_model_name: str = ""
    max_tokens: int = Field(512, ge=1)
    keep_alive: str | int = "30m"
    thinking: bool = False
    system_prompt: str = DEFAULT_RESIDENT_SYSTEM_PROMPT

    @field_validator("keep_alive", mode="before")
    @classmethod
    def keep_alive_as_text(cls, value):
        return str(value) if isinstance(value, int) and not isinstance(value, bool) else value

    @field_validator("system_prompt")
    @classmethod
    def system_prompt_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("system_prompt must not be empty")
        return value.strip()


class DeepModelSettings(BaseModel):
    model_config = _FORBID_EXTRA

    enabled: bool = False
    backend: Literal["llama_cpp_sharded"] = "llama_cpp_sharded"
    model_name: str = "qwen38-27b-cpu"
    quantization: str = "UD-Q2_K_XL"
    context_tokens: int = Field(4096, ge=1)
    num_gpu: int = Field(0, ge=0)
    idle_unload_seconds: int = Field(300, ge=0)
    ram_guardrail_gb: float = Field(20, gt=0)


class RetrievalSettings(BaseModel):
    model_config = _FORBID_EXTRA

    chunk_size_tokens: int = Field(600, ge=50)
    chunk_overlap_tokens: int = Field(100, ge=0)
    top_k: int = Field(8, ge=1)
    min_score: float = Field(0.35, ge=0)
    max_evidence_tokens: int = Field(1600, ge=100)
    max_file_bytes: int = Field(25 * 1024 * 1024, ge=1024)
    max_url_bytes: int = Field(10 * 1024 * 1024, ge=1024)
    max_extracted_bytes: int = Field(100 * 1024 * 1024, ge=1024)
    max_text_characters: int = Field(2_000_000, ge=1000)
    max_pdf_pages: int = Field(500, ge=1)
    max_sources_per_kb: int = Field(200, ge=1)
    max_attachments_per_request: int = Field(5, ge=1)
    attachment_retention_hours: int = Field(72, ge=1)
    url_timeout_seconds: float = Field(20.0, gt=0)
    max_redirects: int = Field(3, ge=0, le=10)

    @model_validator(mode="after")
    def overlap_must_be_smaller_than_chunk(self):
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError(
                "retrieval.chunk_overlap_tokens must be smaller than chunk_size_tokens"
            )
        return self


class CacheSettings(BaseModel):
    model_config = _FORBID_EXTRA

    semantic_cache_enabled: bool = True
    similarity_threshold: float = Field(0.88, ge=0, le=1)
    max_entries: int = Field(5000, ge=1)


class SpeculativeDecodingSettings(BaseModel):
    model_config = _FORBID_EXTRA

    enabled: bool = False
    draft_model: str = ""
    candidate_tokens: int = Field(4, ge=1)


class TelemetrySettings(BaseModel):
    model_config = _FORBID_EXTRA

    log_requests: bool = True
    log_prompts: bool = False
    log_performance: bool = True
    log_level: str = "INFO"
    log_max_bytes: int = Field(5_000_000, gt=0)
    log_backup_count: int = Field(5, ge=0)
    sample_interval_ms: int = Field(250, ge=0)

    @field_validator("log_level")
    @classmethod
    def log_level_must_exist(cls, value: str) -> str:
        upper = value.strip().upper()
        if upper not in logging.getLevelNamesMapping():
            raise ValueError(f"{value!r} is not a logging level (DEBUG, INFO, WARNING, ...)")
        return upper


#: Bodies the API accepts. Uploads are spooled to disk by Starlette, but a JSON chat request
#: is buffered whole, so it needs a ceiling a document-sized attachment cannot blow through.
DEFAULT_MAX_REQUEST_BODY_BYTES = 32 * 1024 * 1024


class ApiSettings(BaseModel):
    model_config = _FORBID_EXTRA

    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535)
    #: Extra ``Host`` names a browser may use, for a machine name or a tunnel. Loopback is
    #: always allowed; anything here widens the DNS-rebinding surface, so it stays empty.
    allowed_hosts: list[str] = Field(default_factory=list)
    max_request_body_bytes: int = Field(
        DEFAULT_MAX_REQUEST_BODY_BYTES, ge=1024, le=1024 * 1024 * 1024
    )

    @field_validator("allowed_hosts")
    @classmethod
    def normal_allowed_hosts(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in value:
            host = item.strip().lower().rstrip(".")
            if not host or "://" in host or "/" in host or " " in host:
                raise ValueError(f"allowed_hosts entries are bare host names, got {item!r}")
            cleaned.append(host)
        return cleaned


class ShardingSettings(BaseModel):
    model_config = _FORBID_EXTRA

    enabled: bool = False
    manifest_path: Path = Path("config/shard_manifest.yaml")
    ollama_models_root: str = ""
    storage_mode: Literal["bytes", "mmap"] = "bytes"
    ram_budget_gb: float | None = Field(default=None, gt=0)
    max_concurrent_loads: int = Field(2, ge=1)
    scratch_overhead_mib: float = Field(0, ge=0)
    pressure_threshold: float = Field(0.90, gt=0, le=1)
    affinity_slots: int = Field(4, ge=0)
    prefetch_max_mib: float = Field(256, ge=0)
    prefetch_deadline_s: float = Field(2.0, gt=0)
    max_p95_latency_s: float = Field(30.0, gt=0)
    simulation_model: str = "qwen3.5:4b"
    simulation_context_tokens: int = Field(64, ge=1)


class RollingMemorySettings(BaseModel):
    model_config = _FORBID_EXTRA

    context_tokens: int = Field(4096, ge=1)
    output_reserve_tokens: int = Field(1200, ge=1)
    recent_window_tokens: int = Field(1200, ge=1)
    digest_token_limit: int = Field(400, ge=1)
    retrieval_token_limit: int = Field(800, ge=1)
    compaction_trigger_ratio: float = Field(0.80, gt=0, le=1)
    max_transcript_file_mb: float = Field(500, gt=0)
    embedding_batch_size: int = Field(32, ge=1)
    summarizer: Literal["local_resident", "extractive"] = "local_resident"
    summarizer_model: str | None = None

    @model_validator(mode="after")
    def output_reserve_must_leave_room_for_prompt(self):
        minimum = math.ceil(self.context_tokens * 0.25)
        if self.output_reserve_tokens < minimum:
            raise ValueError(
                "rolling_memory.output_reserve_tokens must reserve at least 25% of "
                f"rolling_memory.context_tokens ({minimum} tokens)"
            )
        if self.output_reserve_tokens >= self.context_tokens:
            raise ValueError(
                "rolling_memory.output_reserve_tokens must be smaller than "
                "rolling_memory.context_tokens"
            )
        return self


class PerformanceBenchmarkSettings(BaseModel):
    model_config = _FORBID_EXTRA

    repeats: int = Field(5, ge=1)
    warmup_runs: int = Field(1, ge=0)
    max_tokens: int = Field(128, ge=1)
    sample_interval_ms: int = Field(250, ge=0)
    seed: int = Field(42, ge=0)


class PerformanceCacheProbeSettings(BaseModel):
    """Page-cache probe used to label benchmark runs.

    This is benchmark-only policy: the chat route never probes the cache, so turning it
    off cannot change inference behavior, only the labels attached to measured runs.
    """

    model_config = _FORBID_EXTRA

    enabled: bool = True
    samples: int = Field(4, ge=1, le=64)
    chunk_mib: int = Field(2, ge=1, le=64)
    cold_threshold_mib_per_s: float = Field(450.0, gt=0)


class PerformanceContextSettings(BaseModel):
    """Hard caps for the performance context builder.

    These values are deliberately separate from the rolling-memory defaults so
    enabling performance tuning cannot silently change an existing caller.
    """

    model_config = _FORBID_EXTRA

    context_tokens: int = Field(4096, ge=1)
    output_reserve_tokens: int = Field(1024, ge=1)
    memory_digest_tokens: int = Field(300, ge=1)
    retrieval_tokens: int = Field(600, ge=1)
    recent_transcript_tokens: int = Field(800, ge=1)
    document_segment_tokens: int = Field(1200, ge=1)
    max_retrieved_chunks: int = Field(5, ge=3, le=5)

    @model_validator(mode="after")
    def allocations_must_fit_prompt_budget(self):
        if self.output_reserve_tokens >= self.context_tokens:
            raise ValueError(
                "performance.context.output_reserve_tokens must be smaller than context_tokens"
            )
        prompt_budget = self.context_tokens - self.output_reserve_tokens
        optional = (
            self.memory_digest_tokens + self.retrieval_tokens + self.recent_transcript_tokens
        )
        if optional > prompt_budget:
            raise ValueError(
                "performance.context digest, retrieval, and recent-transcript allowances "
                f"({optional}) exceed the {prompt_budget}-token prompt budget"
            )
        if self.document_segment_tokens > prompt_budget:
            raise ValueError(
                "performance.context.document_segment_tokens exceeds the prompt budget"
            )
        return self


class PerformanceSettings(BaseModel):
    model_config = _FORBID_EXTRA

    benchmark: PerformanceBenchmarkSettings = Field(default_factory=PerformanceBenchmarkSettings)
    cache_probe: PerformanceCacheProbeSettings = Field(
        default_factory=PerformanceCacheProbeSettings
    )
    context: PerformanceContextSettings = Field(default_factory=PerformanceContextSettings)


class Settings(BaseModel):
    model_config = _FORBID_EXTRA

    hardware: HardwareSettings = Field(default_factory=HardwareSettings)
    paths: PathsSettings = Field(default_factory=PathsSettings)
    backends: BackendsSettings = Field(default_factory=BackendsSettings)
    providers: ProvidersSettings = Field(default_factory=ProvidersSettings)
    resident_model: ResidentModelSettings
    deep_model: DeepModelSettings = Field(default_factory=DeepModelSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    speculative_decoding: SpeculativeDecodingSettings = Field(
        default_factory=SpeculativeDecodingSettings
    )
    telemetry: TelemetrySettings = Field(default_factory=TelemetrySettings)
    api: ApiSettings = Field(default_factory=ApiSettings)
    sharding: ShardingSettings = Field(default_factory=ShardingSettings)
    rolling_memory: RollingMemorySettings = Field(default_factory=RollingMemorySettings)
    performance: PerformanceSettings = Field(default_factory=PerformanceSettings)

    @model_validator(mode="after")
    def rolling_memory_context_must_fit_resident(self):
        if self.rolling_memory.context_tokens > self.resident_model.context_tokens:
            raise ValueError(
                "rolling_memory.context_tokens cannot exceed resident_model.context_tokens"
            )
        return self

    @model_validator(mode="after")
    def performance_context_must_fit_resident(self):
        if self.performance.context.context_tokens > self.resident_model.context_tokens:
            raise ValueError(
                "performance.context.context_tokens cannot exceed "
                "resident_model.context_tokens"
            )
        return self

    @model_validator(mode="after")
    def sharding_budget_must_fit_hardware(self):
        if (
            self.sharding.ram_budget_gb is not None
            and self.sharding.ram_budget_gb > self.hardware.model_budget_gb
        ):
            raise ValueError("sharding.ram_budget_gb cannot exceed hardware.model_budget_gb")
        return self

    _root_dir: Path | None = PrivateAttr(default=None)
    _settings_path: Path | None = PrivateAttr(default=None)
    _provider_api_keys: dict[str, str] = PrivateAttr(default_factory=dict)

    def endpoint(self, name: BackendName) -> BackendEndpointSettings:
        """The endpoint settings for any backend, local or cloud."""
        key = external_engine_key(name)
        if key is not None:
            engine = self.backends.external.get(key)
            if engine is None or not engine.enabled:
                raise ValueError(
                    f"external engine {key!r} is not enabled under backends.external in "
                    "config/settings.yaml"
                )
            return engine
        provider = self.providers.get(name)
        return provider if provider is not None else self.backends.endpoint(name)

    def external_engine(self, name: str) -> ExternalEngineSettings | None:
        """The enabled engine config behind an ``external:<id>`` name, or None."""
        key = external_engine_key(name)
        if key is None:
            return None
        engine = self.backends.external.get(key)
        return engine if engine is not None and engine.enabled else None

    def provider_api_key(self, name: str) -> str | None:
        """The resolved key for a provider, or None when no key is configured.

        Callers must treat the return value as a secret: it belongs in a request header and
        nowhere else, never in a response body, a log line, or an exception message.
        """
        return self._provider_api_keys.get(name)

    def provider_status(self) -> dict[str, dict[str, Any]]:
        """Provider readiness for the UI: names, endpoints and key variables, never keys."""
        return {
            name: {
                "display_name": provider.display_name or name,
                "kind": provider.kind,
                "base_url": provider.base_url,
                "api_key_env": provider.api_key_env,
                "configured": bool(self._provider_api_keys.get(name)),
                "external": name in self.providers.external,
                "model_ids": list(getattr(provider, "model_ids", ())),
            }
            for name, provider in (
                (name, self.providers.get(name)) for name in self.providers.names()
            )
            if provider is not None
        }

    def connect_provider(self, name: str, provider: ExternalProviderSettings) -> None:
        """Register a vendor for this process, and hold a pasted key in memory only.

        The key stays in :attr:`Settings._provider_api_keys`, the same private attribute the
        ``.env`` values land in: it is never a field of the settings object, so it cannot reach
        a settings dump, an API response, or a log line.
        """
        self.providers.external[name] = provider

    def disconnect_provider(self, name: str) -> bool:
        """Forget a connected vendor and its in-memory key. Authored providers stay untouched."""
        self._provider_api_keys.pop(name, None)
        return self.providers.external.pop(name, None) is not None

    def hold_provider_key(self, name: str, api_key: str) -> None:
        """Keep a UI-entered key for this process only; nothing writes it to disk."""
        self._provider_api_keys[name] = api_key

    @property
    def project_paths(self) -> "AppPaths":
        """Absolute directories derived from the ``paths`` section."""
        root = (self._root_dir or Path.cwd()).resolve()
        config_dir = (
            self._settings_path.parent if self._settings_path is not None else root / "config"
        ).resolve()

        def resolve(path: Path) -> Path:
            return path.resolve() if path.is_absolute() else (root / path).resolve()

        return AppPaths(
            root=root,
            config_dir=config_dir,
            documents_dir=resolve(self.paths.documents_dir),
            indexes_dir=resolve(self.paths.indexes_dir),
            knowledge_dir=resolve(self.paths.knowledge_dir),
            cache_dir=resolve(self.paths.cache_dir),
            logs_dir=resolve(self.paths.logs_dir),
            memory_dir=resolve(self.paths.memory_dir),
            packs_dir=resolve(self.paths.packs_dir),
            providers_file=resolve(self.paths.providers_file),
            env_file=root / ".env",
        )


@dataclass(frozen=True)
class AppPaths:
    """Absolute, resolved directories."""

    root: Path
    config_dir: Path
    documents_dir: Path
    indexes_dir: Path
    knowledge_dir: Path
    cache_dir: Path
    logs_dir: Path
    memory_dir: Path
    packs_dir: Path
    providers_file: Path
    env_file: Path

    def ensure_writable_dirs(self) -> None:
        """Create the directories LiteResident writes to (documents stay user-managed)."""
        for path in (
            self.indexes_dir,
            self.knowledge_dir,
            self.cache_dir,
            self.logs_dir,
            self.memory_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


def _search_upwards(start: Path) -> list[Path]:
    return [directory / SETTINGS_RELATIVE_PATH for directory in (start, *start.parents)]


def find_settings_path(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Locate settings.yaml.

    Order: an explicit path or ``LITERESIDENT_SETTINGS`` (either must exist), then the
    first ``config/settings.yaml`` found walking up from the working directory, then
    walking up from this package (which covers an in-tree editable install).
    """
    mandatory = [Path(value) for value in (explicit, os.environ.get(SETTINGS_ENV_VAR)) if value]
    for candidate in mandatory:
        if candidate.is_file():
            return candidate.resolve()
    if mandatory:
        raise ConfigError(
            f"settings file not found: {mandatory[0]} (looked for {SETTINGS_RELATIVE_PATH} "
            "or an explicit path)"
        )
    for candidate in _search_upwards(Path.cwd()) + _search_upwards(Path(__file__).resolve().parent):
        if candidate.is_file():
            return candidate.resolve()
    raise ConfigError(
        f"could not find {SETTINGS_RELATIVE_PATH}; start LiteResident from the project "
        f"directory or set {SETTINGS_ENV_VAR}"
    )


def _coerce_override(value: str) -> str | None:
    return None if value.strip().lower() in {"none", "null"} else value


def _apply_overrides(raw: dict[str, Any], environ: Mapping[str, str]) -> dict[str, Any]:
    """Fold ``LITERESIDENT__section__key=value`` entries into the raw settings dict."""
    for key, value in environ.items():
        if not key.startswith(ENV_PREFIX):
            continue
        parts = key[len(ENV_PREFIX) :].lower().split(ENV_SEPARATOR)
        node = raw
        for part in parts[:-1]:
            child = node.setdefault(part, {})
            if not isinstance(child, dict):
                raise ConfigError(f"override {key} targets a value ({part!r}), not a section")
            node = child
        node[parts[-1]] = _coerce_override(value)
    return raw


def _format_validation_error(path: Path, exc: ValidationError) -> str:
    lines = [f"{path}: invalid settings:"]
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"])
        lines.append(f"  {location or '<root>'}: {error['msg']}")
    return "\n".join(lines)


def load_settings(
    explicit: str | os.PathLike[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """Load, override, and validate settings. Raises :class:`ConfigError` on any problem."""
    settings_path = find_settings_path(explicit)
    try:
        raw = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{settings_path}: invalid YAML: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"{settings_path}: cannot read settings: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{settings_path}: top level must be a mapping of sections")

    root_dir = settings_path.parent.parent
    env_values: dict[str, str] = {}
    if (root_dir / ".env").is_file():
        env_values.update(
            {
                key: value
                for key, value in dotenv_values(root_dir / ".env").items()
                if value is not None
            }
        )
    env_values.update(dict(os.environ if environ is None else environ))
    raw = _apply_overrides(copy.deepcopy(raw), env_values)

    try:
        settings = Settings.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(settings_path, exc)) from exc

    settings._root_dir = root_dir
    settings._settings_path = settings_path
    settings.providers.external = _read_external_providers(settings.project_paths.providers_file)
    settings._provider_api_keys = _read_provider_keys(settings, env_values)
    return settings


def _read_external_providers(path: Path) -> dict[str, ExternalProviderSettings]:
    """Vendors the user connected from the chat UI, read back without their keys.

    A damaged or hand-edited file must not stop the app: each record is rebuilt through
    :class:`ExternalProviderSettings`, so the HTTPS-or-loopback rule and the name pattern are
    re-checked here rather than trusted, and anything invalid is skipped with one log line.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        logging.getLogger(__name__).warning("ignoring %s: %s", path, exc)
        return {}
    records = raw.get("providers") if isinstance(raw, dict) else None
    if not isinstance(records, list):
        logging.getLogger(__name__).warning("ignoring %s: no provider list", path)
        return {}
    restored: dict[str, ExternalProviderSettings] = {}
    for record in records[:MAX_EXTERNAL_PROVIDERS]:
        if not isinstance(record, dict):
            continue
        name = str(record.get("name") or "")
        try:
            provider = ExternalProviderSettings(
                base_url=str(record.get("base_url") or ""),
                api_key_env=str(record.get("api_key_env") or "EXTERNAL_PROVIDER_KEY"),
                kind=record.get("kind") or "openai_compat",
                display_name=str(record.get("display_name") or name),
                model_ids=tuple(str(item) for item in record.get("model_ids") or ()),
                added_at=str(record.get("added_at") or ""),
            )
        except (ValidationError, TypeError, ValueError) as exc:
            logging.getLogger(__name__).warning("skipping connected vendor %r: %s", name, exc)
            continue
        if EXTERNAL_PROVIDER_NAME_PATTERN.fullmatch(name) is None or name in BUILTIN_PROVIDER_NAMES:
            logging.getLogger(__name__).warning("skipping connected vendor %r: unusable name", name)
            continue
        restored[name] = provider
    return restored


def _read_provider_keys(settings: Settings, environ: Mapping[str, str]) -> dict[str, str]:
    """Pick each provider's key out of the environment; a missing key leaves it unset."""
    keys: dict[str, str] = {}
    for name in settings.providers.names():
        provider = settings.providers.get(name)
        if provider is None:
            continue
        value = (environ.get(provider.api_key_env) or "").strip()
        if value:
            keys[name] = value
    return keys
