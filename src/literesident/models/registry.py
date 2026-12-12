# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""The model registry (``config/models.yaml``).

The registry is the RAM guard's source of truth for how much memory a model needs. An
entry may leave ``estimated_ram_gb`` null, in which case the guard derives an estimate
from the model's on-disk size.
"""

from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from literesident.config import (
    BackendName,
    ExternalEngineName,
    external_engine_key,
    is_provider_backend,
)
from literesident.models.base import FlashAttnMode


class RegistryError(Exception):
    """models.yaml is missing, unreadable, or invalid."""


class ModelRole(StrEnum):
    RESIDENT = "resident"
    DEEP = "deep"
    DRAFT = "draft"
    GENERAL = "general"


class EstimateSource(StrEnum):
    """Where an ``estimated_ram_gb`` figure came from."""

    MEASURED = "measured"  # observed peak backend RAM on this machine
    CONFIGURED = "configured"  # a deliberate value typed by hand
    DISK_SIZE = "disk_size"  # on-disk size x hardware.ram_estimate_overhead
    REMOTE = "remote"  # a cloud provider runs it, so this machine reserves nothing
    UNKNOWN = "unknown"  # no figure available


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    role: ModelRole = ModelRole.GENERAL
    #: ``external:<id>`` names a third-party engine the user enabled under backends.external.
    backend: BackendName | ExternalEngineName | None = None
    source: str | None = None
    quantization: str | None = None
    context_tokens: int = Field(4096, ge=1)
    estimated_ram_gb: float | None = Field(None, gt=0)
    estimate_source: EstimateSource = EstimateSource.UNKNOWN
    temperature: float | None = Field(None, ge=0, le=2)
    top_p: float | None = Field(None, gt=0, le=1)
    top_k: int | None = Field(None, ge=1)
    max_tokens: int | None = Field(None, ge=1)
    thinking: bool | None = None
    #: True when the model's own chat template opens a reasoning block that no request flag
    #: can close, so the profile's ``thinking`` wins over whatever a client asks for.
    thinking_locked: bool = False
    cpu_threads: int | None = Field(None, ge=1)
    batch_size: int | None = Field(None, ge=1)
    ubatch_size: int | None = Field(None, ge=1)
    batch_threads: int | None = Field(None, ge=1)
    flash_attn: FlashAttnMode | None = None
    scrub_chatml_markers: bool = False
    notes: str | None = None

    @model_validator(mode="after")
    def native_tuning_is_coherent(self) -> "ModelSpec":
        if (
            self.batch_size is not None
            and self.ubatch_size is not None
            and self.ubatch_size > self.batch_size
        ):
            raise ValueError(
                f"{self.name}: ubatch_size {self.ubatch_size} exceeds batch_size {self.batch_size}"
            )
        return self

    @property
    def runs_remotely(self) -> bool:
        """True when this entry is served by a cloud provider rather than this machine."""
        return self.backend is not None and is_provider_backend(self.backend)


def normalize_model_name(name: str) -> str:
    """Add the implicit ``:latest`` tag, the way Ollama resolves model names."""
    name = name.strip()
    if ":" not in name.rsplit("/", 1)[-1]:
        name += ":latest"
    return name


def same_model_name(left: str, right: str) -> bool:
    return left == right or normalize_model_name(left) == normalize_model_name(right)


def _index_key(name: str, spec: ModelSpec | None = None) -> str:
    """Local names get the implicit ``:latest`` tag; provider ids are used exactly."""
    stripped = name.strip()
    return stripped if spec is not None and spec.runs_remotely else normalize_model_name(stripped)


class ModelRegistry:
    def __init__(self, specs: Mapping[str, ModelSpec]):
        # Indexed by normalised name so "qwen3.5:4b" and "phi4-mini" resolve alike, while a
        # provider model id such as "gpt-4o-mini" keeps the exact spelling its vendor wants.
        self._specs = {_index_key(name, spec): spec for name, spec in specs.items()}

    @classmethod
    def empty(cls) -> "ModelRegistry":
        return cls({})

    @classmethod
    def load(cls, path: Path, *, enabled_external_engines: Sequence[str] = ()) -> "ModelRegistry":
        """Parse ``models.yaml``, allowing ``external:<id>`` only for engines that are enabled.

        A profile may name an engine the user switched off in ``settings.yaml``; refusing it here
        is what makes "off by default" mean the model is unreachable rather than quietly routed.
        """
        allowed = set(enabled_external_engines)
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise RegistryError(f"model registry not found: {path}") from exc
        except OSError as exc:
            raise RegistryError(f"{path}: cannot read model registry: {exc}") from exc
        except yaml.YAMLError as exc:
            raise RegistryError(f"{path}: invalid YAML: {exc}") from exc
        if not isinstance(raw, dict) or "models" not in raw:
            raise RegistryError(f"{path}: expected a top-level 'models' mapping")
        entries = raw["models"]
        if not isinstance(entries, dict):
            raise RegistryError(f"{path}: 'models' must be a mapping of name -> entry")
        for name, entry in entries.items():
            if not isinstance(entry, dict):
                raise RegistryError(f"{path}: model entry {name!r} must be a mapping")
        try:
            specs = {name: ModelSpec(name=name, **entry) for name, entry in entries.items()}
        except (ValidationError, TypeError) as exc:
            lines = [f"{path}: invalid model entry:"]
            for error in exc.errors():
                location = ".".join(str(part) for part in error["loc"])
                lines.append(f"  {location}: {error['msg']}")
            raise RegistryError("\n".join(lines)) from exc
        for spec in specs.values():
            if spec.backend is None or spec.runs_remotely:
                continue
            key = external_engine_key(str(spec.backend))
            if key is not None:
                if key not in allowed:
                    raise RegistryError(
                        f"{path}: model {spec.name!r} names external engine {key!r}, which is "
                        "not enabled under backends.external in config/settings.yaml"
                    )
                continue
            if spec.backend != "llama_cpp_sharded":
                raise RegistryError(
                    f"{path}: model {spec.name!r} must use backend 'llama_cpp_sharded' for "
                    "local inference, or the name of a configured cloud provider; whole-model "
                    "inference is not a LiteResident runtime"
                )
        return cls(specs)

    def get(self, name: str) -> ModelSpec | None:
        stripped = name.strip()
        spec = self._specs.get(stripped)
        if spec is not None:
            return spec
        return self._specs.get(normalize_model_name(stripped))

    def _resolve_key(self, name: str) -> str:
        stripped = name.strip()
        if stripped in self._specs:
            return stripped
        normalized = normalize_model_name(stripped)
        return normalized if normalized in self._specs else stripped

    def set_spec(self, name: str, spec: ModelSpec | None) -> ModelSpec | None:
        """Replace (or with ``None``, remove) one entry for this process only.

        The registry object is mutated in place so every holder of it - the RAM guard and the
        backends alike - sees the change. ``config/models.yaml`` is never written from here;
        this exists so a benchmark can A/B a profile's tuning and restore it in a ``finally``.
        Returns the entry that was there before.
        """
        key = self._resolve_key(name)
        previous = self._specs.get(key)
        if spec is None:
            self._specs.pop(key, None)
        else:
            self._specs[key] = spec
        return previous

    def names(self) -> list[str]:
        return sorted(spec.name for spec in self._specs.values())
