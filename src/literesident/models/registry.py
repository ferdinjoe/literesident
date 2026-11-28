"""The model registry (``config/models.yaml``).

The registry is the RAM guard's source of truth for how much memory a model needs. An
entry may leave ``estimated_ram_gb`` null, in which case the guard derives an estimate
from the model's on-disk size.
"""

from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from literesident.config import BackendName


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
    UNKNOWN = "unknown"  # no figure available


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    role: ModelRole = ModelRole.GENERAL
    backend: BackendName | None = None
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
    notes: str | None = None


def normalize_model_name(name: str) -> str:
    """Add the implicit ``:latest`` tag, the way Ollama resolves model names."""
    name = name.strip()
    if ":" not in name.rsplit("/", 1)[-1]:
        name += ":latest"
    return name


def same_model_name(left: str, right: str) -> bool:
    return left == right or normalize_model_name(left) == normalize_model_name(right)


class ModelRegistry:
    def __init__(self, specs: Mapping[str, ModelSpec]):
        # Indexed by normalised name so "qwen3.5:4b" and "phi4-mini" resolve alike.
        self._specs = {normalize_model_name(name): spec for name, spec in specs.items()}

    @classmethod
    def empty(cls) -> "ModelRegistry":
        return cls({})

    @classmethod
    def load(cls, path: Path) -> "ModelRegistry":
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
        return cls(specs)

    def get(self, name: str) -> ModelSpec | None:
        return self._specs.get(normalize_model_name(name))

    def names(self) -> list[str]:
        return sorted(spec.name for spec in self._specs.values())
