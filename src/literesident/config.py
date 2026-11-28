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
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import dotenv_values
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)

BackendName = Literal["ollama", "llama_cpp"]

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
    cache_dir: Path = Path("data/cache")
    logs_dir: Path = Path("data/logs")
    packs_dir: Path = Path("capability_packs")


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

    def endpoint(self, name: BackendName) -> BackendEndpointSettings:
        return getattr(self, name)


class ResidentModelSettings(BaseModel):
    model_config = _FORBID_EXTRA

    backend: BackendName = "ollama"
    model_name: str = Field(min_length=1)
    context_tokens: int = Field(4096, ge=1)
    temperature: float = Field(0.7, ge=0, le=2)
    top_p: float = Field(0.8, gt=0, le=1)
    top_k: int = Field(20, ge=1)
    num_gpu: int = Field(0, ge=0)
    fallback_backend: BackendName | None = "llama_cpp"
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
    backend: BackendName = "ollama"
    model_name: str = "qwen38-27b-cpu"
    quantization: str = "UD-Q2_K_XL"
    context_tokens: int = Field(4096, ge=1)
    num_gpu: int = Field(0, ge=0)
    idle_unload_seconds: int = Field(300, ge=0)
    ram_guardrail_gb: float = Field(20, gt=0)


class RetrievalSettings(BaseModel):
    model_config = _FORBID_EXTRA

    chunk_size_tokens: int = Field(600, ge=1)
    chunk_overlap_tokens: int = Field(100, ge=0)
    top_k: int = Field(8, ge=1)
    min_score: float = Field(0.35, ge=0)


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


class ApiSettings(BaseModel):
    model_config = _FORBID_EXTRA

    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535)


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


class Settings(BaseModel):
    model_config = _FORBID_EXTRA

    hardware: HardwareSettings = Field(default_factory=HardwareSettings)
    paths: PathsSettings = Field(default_factory=PathsSettings)
    backends: BackendsSettings = Field(default_factory=BackendsSettings)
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

    @model_validator(mode="after")
    def sharding_budget_must_fit_hardware(self):
        if (
            self.sharding.ram_budget_gb is not None
            and self.sharding.ram_budget_gb > self.hardware.model_budget_gb
        ):
            raise ValueError(
                "sharding.ram_budget_gb cannot exceed hardware.model_budget_gb"
            )
        return self

    _root_dir: Path | None = PrivateAttr(default=None)
    _settings_path: Path | None = PrivateAttr(default=None)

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
            cache_dir=resolve(self.paths.cache_dir),
            logs_dir=resolve(self.paths.logs_dir),
            packs_dir=resolve(self.paths.packs_dir),
            env_file=root / ".env",
        )


@dataclass(frozen=True)
class AppPaths:
    """Absolute, resolved directories."""

    root: Path
    config_dir: Path
    documents_dir: Path
    indexes_dir: Path
    cache_dir: Path
    logs_dir: Path
    packs_dir: Path
    env_file: Path

    def ensure_writable_dirs(self) -> None:
        """Create the directories LiteResident writes to (documents stay user-managed)."""
        for path in (self.indexes_dir, self.cache_dir, self.logs_dir):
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
    return settings
