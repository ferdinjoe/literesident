# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Versioned shard manifests and fail-closed KV-cache profiles."""

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from literesident.models.registry import normalize_model_name

ShardKind = Literal["dense_layer", "moe_expert", "adapter", "knowledge_index"]
ShardProvenance = Literal["measured", "configured", "synthetic"]
ResidencyPolicy = Literal["resident", "stream", "on_demand", "prefetch"]
KVSource = Literal["configured_upper_bound", "measured", "synthetic"]


class ManifestError(ValueError):
    pass


class ShardSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    model: str = Field(min_length=1)
    kind: ShardKind
    uri: str = Field(min_length=1)
    size_bytes: int = Field(gt=0)
    offset_bytes: int = Field(default=0, ge=0)
    source_digest: str | None = None
    layer_start: int | None = Field(default=None, ge=0)
    layer_end: int | None = Field(default=None, ge=0)
    expert_ids: tuple[int, ...] = ()
    dependencies: tuple[str, ...] = ()
    residency: ResidencyPolicy = "on_demand"
    evictable: bool = True
    task_tags: tuple[str, ...] = ()
    tensor_count: int = Field(default=0, ge=0)
    provenance: ShardProvenance = "configured"
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def layer_range_must_be_ordered(self) -> "ShardSpec":
        if self.layer_start is not None and self.layer_end is not None:
            if self.layer_end < self.layer_start:
                raise ValueError("layer_end must be greater than or equal to layer_start")
        if self.kind == "moe_expert" and not self.expert_ids:
            raise ValueError("moe_expert shards must declare at least one expert id")
        if self.kind == "dense_layer" and self.expert_ids:
            raise ValueError("dense_layer shards cannot declare expert ids")
        return self


class KVCacheProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(min_length=1)
    context_tokens: int = Field(gt=0)
    bytes_per_token: int | None = Field(default=None, ge=0)
    fixed_bytes: int = Field(default=0, ge=0)
    max_concurrency: int = Field(default=1, ge=1)
    source: KVSource = "configured_upper_bound"

    def reserved_bytes(self, concurrency: int = 1) -> int:
        if concurrency < 1 or concurrency > self.max_concurrency:
            raise ValueError(
                f"KV concurrency must be between 1 and {self.max_concurrency} for {self.model}"
            )
        if self.bytes_per_token is None:
            raise ManifestError(f"KV cache size is unknown for {self.model}")
        return self.fixed_bytes + self.bytes_per_token * self.context_tokens * concurrency


class ModelManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = Field(default=1, ge=1, le=1, strict=True)
    name: str = Field(min_length=1)
    aliases: tuple[str, ...] = ()
    digest: str | None = None
    architecture: str = Field(min_length=1)
    parameter_count: int = Field(gt=0)
    quantization: str = Field(min_length=1)
    context_tokens: int = Field(gt=0)
    source_size_bytes: int = Field(gt=0)
    source_uri: str = Field(min_length=1)
    source_digest: str | None = None
    provenance: ShardProvenance = "measured"
    shards: tuple[ShardSpec, ...] = ()
    kv_profile: KVCacheProfile
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_shards(self) -> "ModelManifest":
        ids = [shard.id for shard in self.shards]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate shard id in manifest {self.name}")
        by_id = {shard.id: shard for shard in self.shards}
        for shard in self.shards:
            if shard.model != self.name:
                raise ValueError(f"shard {shard.id} belongs to {shard.model}, not {self.name}")
            for dependency in shard.dependencies:
                if dependency not in by_id:
                    raise ValueError(f"shard {shard.id} has unknown dependency {dependency}")
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(shard_id: str) -> None:
            if shard_id in visited:
                return
            if shard_id in visiting:
                raise ValueError(f"cyclic shard dependency at {shard_id}")
            visiting.add(shard_id)
            for dependency in by_id[shard_id].dependencies:
                visit(dependency)
            visiting.remove(shard_id)
            visited.add(shard_id)

        for shard_id in by_id:
            visit(shard_id)
        if self.kv_profile.model != self.name:
            raise ValueError("KV profile model must match the manifest model")
        if self.kv_profile.context_tokens > self.context_tokens:
            raise ValueError("KV profile context exceeds the model context")
        return self


class ShardCatalog:
    def __init__(self, manifests: tuple[ModelManifest, ...]) -> None:
        self._manifests = manifests
        self._by_name: dict[str, ModelManifest] = {}
        for manifest in manifests:
            for name in (manifest.name, *manifest.aliases):
                normalized = normalize_model_name(name)
                existing = self._by_name.get(normalized)
                if existing is not None and existing != manifest:
                    raise ManifestError(f"model alias {name} maps to multiple manifests")
                self._by_name[normalized] = manifest

    @classmethod
    def load(cls, path: str | Path) -> "ShardCatalog":
        manifest_path = Path(path)
        try:
            raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise ManifestError(f"cannot load shard manifest {manifest_path}: {exc}") from exc
        if not isinstance(raw, dict) or not isinstance(raw.get("models"), list):
            raise ManifestError("shard manifest must contain a models list")
        if type(raw.get("schema_version")) is not int or raw["schema_version"] != 1:
            raise ManifestError("unsupported shard manifest schema_version; expected 1")
        if set(raw) != {"schema_version", "models"}:
            raise ManifestError("shard manifest contains unsupported top-level fields")
        try:
            manifests = tuple(ModelManifest.model_validate(item) for item in raw["models"])
        except ValueError as exc:
            raise ManifestError(f"invalid shard manifest {manifest_path}: {exc}") from exc
        return cls(manifests)

    @property
    def manifests(self) -> tuple[ModelManifest, ...]:
        return self._manifests

    def get(self, model: str) -> ModelManifest:
        try:
            return self._by_name[normalize_model_name(model)]
        except KeyError as exc:
            raise ManifestError(f"model {model!r} is not present in the shard manifest") from exc
