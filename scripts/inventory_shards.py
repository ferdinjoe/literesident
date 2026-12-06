"""Build a shard manifest from installed Ollama models and local GGUF metadata."""

import argparse
<<<<<<< HEAD
<<<<<<< HEAD
import json
=======
import hashlib
import json
import math
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
import hashlib
import json
import math
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
import os
import re
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import yaml

<<<<<<< HEAD
from literesident.models.registry import normalize_model_name
from literesident.models.sharding.manifest import KVCacheProfile, ModelManifest, ShardSpec
=======
from qwencpu.models.registry import normalize_model_name
from qwencpu.models.sharding.manifest import KVCacheProfile, ModelManifest, ShardSpec
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)


class InventoryError(RuntimeError):
    pass


@dataclass(frozen=True)
class TensorInfo:
    name: str
    offset: int
    size: int
<<<<<<< HEAD
<<<<<<< HEAD
=======
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    elements: int = 0


@dataclass(frozen=True)
class GgufHeader:
    metadata: dict[str, Any]
    tensors: list[TensorInfo]
    parameter_count: int
<<<<<<< HEAD
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)


_FIXED_VALUE_SIZES = {
    0: 1,
    1: 1,
    2: 2,
    3: 2,
    4: 4,
    5: 4,
    6: 4,
    7: 1,
    10: 8,
    11: 8,
    12: 8,
}
_FIXED_VALUE_FORMATS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}

_DENSE_BLOCK_SUFFIXES = {
    "gemma4": frozenset(
        {
            "attn_k.weight",
            "attn_k_norm.weight",
            "attn_norm.weight",
            "attn_output.weight",
            "attn_q.weight",
            "attn_q_norm.weight",
            "attn_v.weight",
            "ffn_down.weight",
            "ffn_gate.weight",
            "ffn_norm.weight",
            "ffn_up.weight",
            "inp_gate.weight",
            "layer_output_scale.weight",
            "post_attention_norm.weight",
            "post_ffw_norm.weight",
            "post_norm.weight",
            "proj.weight",
        }
    ),
    "llama": frozenset(
        {
            "attn_k.weight",
            "attn_norm.weight",
            "attn_output.weight",
            "attn_q.weight",
            "attn_v.weight",
            "ffn_down.weight",
            "ffn_gate.weight",
            "ffn_norm.weight",
            "ffn_up.weight",
        }
    ),
    "phi3": frozenset(
        {
            "attn_norm.weight",
            "attn_output.weight",
            "attn_qkv.weight",
            "ffn_down.weight",
            "ffn_norm.weight",
            "ffn_up.weight",
        }
    ),
    "qwen2": frozenset(
        {
            "attn_k.bias",
            "attn_k.weight",
            "attn_norm.weight",
            "attn_output.weight",
            "attn_q.bias",
            "attn_q.weight",
            "attn_v.bias",
            "attn_v.weight",
            "ffn_down.weight",
            "ffn_gate.weight",
            "ffn_norm.weight",
            "ffn_up.weight",
        }
    ),
    "qwen25vl": frozenset(
        {
            "attn_k.bias",
            "attn_k.weight",
            "attn_norm.weight",
            "attn_output.weight",
            "attn_q.bias",
            "attn_q.weight",
            "attn_v.bias",
            "attn_v.weight",
            "ffn_down.weight",
            "ffn_gate.weight",
            "ffn_norm.weight",
            "ffn_up.weight",
        }
    ),
    "qwen3": frozenset(
        {
            "attn_k.weight",
            "attn_k_norm.weight",
            "attn_norm.weight",
            "attn_output.weight",
            "attn_q.weight",
            "attn_q_norm.weight",
            "attn_v.weight",
            "ffn_down.weight",
            "ffn_gate.weight",
            "ffn_norm.weight",
            "ffn_up.weight",
        }
    ),
<<<<<<< HEAD
<<<<<<< HEAD
=======
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    "qwen4exp": frozenset(
        {
            "attn_k.weight",
            "attn_k_norm.weight",
            "attn_output.weight",
            "attn_q.weight",
            "attn_q_norm.weight",
            "attn_qkv_gate.weight",
            "attn_v.weight",
            "ffn_down_shexp.weight",
            "ffn_gate_inp.weight",
            "ffn_gate_inp_shexp.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "hc_attn_down_inject.weight",
            "hc_attn_norm.weight",
            "hc_attn_up.weight",
            "hc_ffn_down_inject.weight",
            "hc_ffn_norm.weight",
            "hc_ffn_up.weight",
            "indexer.k_norm.weight",
            "indexer.k_proj.weight",
            "indexer.q_norm.weight",
            "indexer.q_proj.weight",
            "nextn.eh_proj.weight",
            "nextn.enorm.weight",
            "nextn.hc_head_down.weight",
            "nextn.hc_head_norm.weight",
            "nextn.hc_head_up.weight",
            "nextn.hnorm.weight",
            "ple_conv1d.weight",
            "ple_key.weight",
            "ple_norm_conv.weight",
            "ple_norm_key.weight",
            "ple_norm_query.weight",
            "ple_value.weight",
            "ssm_a",
            "ssm_beta_alpha.weight",
            "ssm_conv1d.weight",
            "ssm_dt.bias",
            "ssm_norm.weight",
            "ssm_out.weight",
        }
    ),
<<<<<<< HEAD
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    "qwen35": frozenset(
        {
            "attn_gate.weight",
            "attn_k.weight",
            "attn_k_norm.weight",
            "attn_norm.weight",
            "attn_output.weight",
            "attn_q.weight",
            "attn_q_norm.weight",
            "attn_qkv.weight",
            "attn_v.weight",
            "ffn_down.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "nextn.eh_proj.weight",
            "nextn.enorm.weight",
            "nextn.hnorm.weight",
            "nextn.shared_head_norm.weight",
            "post_attention_norm.weight",
            "ssm_a",
            "ssm_alpha.weight",
            "ssm_beta.weight",
            "ssm_conv1d.weight",
            "ssm_dt",
            "ssm_dt.bias",
            "ssm_norm.weight",
            "ssm_out.weight",
        }
    ),
}
_DERIVED_KV_ARCHITECTURES = frozenset({"llama", "phi3", "qwen2", "qwen25vl"})

<<<<<<< HEAD
<<<<<<< HEAD
=======
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
# Routed experts fused into one tensor per projection.  They can only be inventoried as
# expert shards when the GGUF itself declares how many experts a layer holds, so the
# expert range is measured metadata rather than a guessed row count.
_FUSED_EXPERT_SUFFIXES = {
    "qwen4exp": frozenset(
        {
            "ffn_down_exps.weight",
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
        }
    )
}
_LAZY_STREAM_TENSORS = frozenset({"per_layer_token_embd.weight"})

<<<<<<< HEAD
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
_GGML_TYPES = {
    0: (1, 4),
    1: (1, 2),
    2: (32, 18),
    3: (32, 20),
    6: (32, 22),
    7: (32, 24),
    8: (32, 34),
    9: (32, 40),
    10: (256, 84),
    11: (256, 110),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
    15: (256, 292),
    16: (256, 66),
    17: (256, 74),
    18: (256, 98),
    19: (256, 50),
    20: (32, 18),
    21: (256, 110),
    22: (256, 82),
    23: (256, 136),
    24: (1, 1),
    25: (1, 2),
    26: (1, 4),
    27: (1, 8),
    28: (1, 8),
    29: (256, 56),
    30: (1, 2),
    34: (256, 54),
    35: (256, 66),
    39: (32, 17),
    40: (64, 36),
    41: (128, 18),
    42: (64, 18),
    43: (1, 1),
}


def _read_exact(stream: BinaryIO, size: int, file_size: int, label: str) -> bytes:
    if size < 0 or stream.tell() + size > file_size:
        raise InventoryError(f"truncated GGUF {label}")
    data = stream.read(size)
    if len(data) != size:
        raise InventoryError(f"truncated GGUF {label}")
    return data


def _read_string(stream: BinaryIO, file_size: int) -> str:
    length = struct.unpack("<Q", _read_exact(stream, 8, file_size, "string length"))[0]
    raw = _read_exact(stream, length, file_size, "string")
    return raw.decode("utf-8", errors="replace")


def _read_value(stream: BinaryIO, value_type: int, file_size: int) -> Any:
    if value_type in _FIXED_VALUE_SIZES:
        raw = _read_exact(stream, _FIXED_VALUE_SIZES[value_type], file_size, "metadata value")
        return struct.unpack(f"<{_FIXED_VALUE_FORMATS[value_type]}", raw)[0]
    if value_type == 8:
        return _read_string(stream, file_size)
    if value_type == 9:
        element_raw = _read_exact(stream, 4, file_size, "array element type")
        count = struct.unpack("<Q", _read_exact(stream, 8, file_size, "array count"))[0]
        element_type = struct.unpack("<I", element_raw)[0]
        if element_type == 9 or (
            element_type != 8 and element_type not in _FIXED_VALUE_FORMATS
        ):
            raise InventoryError(f"unsupported GGUF array element type {element_type}")
        minimum_size = 8 if element_type == 8 else _FIXED_VALUE_SIZES[element_type]
        if count > (file_size - stream.tell()) // minimum_size:
            raise InventoryError("truncated GGUF metadata array")
        return [_read_value(stream, element_type, file_size) for _ in range(count)]
    raise InventoryError(f"unsupported GGUF metadata value type {value_type}")


def _tensor_size(dimensions: list[int], tensor_type: int) -> int:
    if not 1 <= len(dimensions) <= 4:
        raise InventoryError("GGUF tensor dimension count must be between 1 and 4")
    if any(dimension < 1 for dimension in dimensions):
        raise InventoryError("GGUF tensor dimensions must be positive")
    try:
        block_size, type_size = _GGML_TYPES[tensor_type]
    except KeyError as exc:
        raise InventoryError(f"unsupported GGML tensor type {tensor_type}") from exc
    if block_size > 1 and dimensions[0] % block_size:
        raise InventoryError("quantized tensor row is not block-aligned")
    elements = 1
    for dimension in dimensions:
        elements *= dimension
    if block_size > 1:
        if elements % block_size:
            raise InventoryError("quantized tensor element count is not block-aligned")
        return elements // block_size * type_size
    return elements * type_size


def read_gguf_tensors(path: Path) -> list[TensorInfo]:
<<<<<<< HEAD
<<<<<<< HEAD
=======
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    return read_gguf_header(path).tensors


def read_gguf_header(path: Path) -> GgufHeader:
<<<<<<< HEAD
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    file_size = path.stat().st_size
    with path.open("rb") as stream:
        magic = _read_exact(stream, 4, file_size, "magic")
        if magic != b"GGUF":
            raise InventoryError(f"{path} is not a GGUF file")
        version = struct.unpack("<I", _read_exact(stream, 4, file_size, "version"))[0]
        tensor_count = struct.unpack("<Q", _read_exact(stream, 8, file_size, "tensor count"))[0]
        metadata_count = struct.unpack(
            "<Q", _read_exact(stream, 8, file_size, "metadata count")
        )[0]
        if version not in (2, 3):
            raise InventoryError(f"unsupported GGUF version {version}: {path}")
        if metadata_count > (file_size - stream.tell()) // 12:
            raise InventoryError(f"implausible GGUF metadata count: {path}")
        if tensor_count > (file_size - stream.tell()) // 32:
            raise InventoryError(f"implausible GGUF tensor count: {path}")
        metadata: dict[str, Any] = {}
        for _ in range(metadata_count):
            key = _read_string(stream, file_size)
            if key in metadata:
                raise InventoryError(f"duplicate GGUF metadata key {key!r}: {path}")
            value_type = struct.unpack(
                "<I", _read_exact(stream, 4, file_size, "metadata type")
            )[0]
            metadata[key] = _read_value(stream, value_type, file_size)
        alignment = metadata.get("general.alignment", 32)
        if (
            type(alignment) is not int
            or alignment < 1
            or alignment & (alignment - 1)
        ):
            raise InventoryError(f"invalid GGUF general.alignment in {path}")
        tensors: list[TensorInfo] = []
        names: set[str] = set()
        for _ in range(tensor_count):
            name = _read_string(stream, file_size)
            if name in names:
                raise InventoryError(f"duplicate GGUF tensor name {name!r}: {path}")
            names.add(name)
            dimension_count = struct.unpack(
                "<I", _read_exact(stream, 4, file_size, "tensor dimensions")
            )[0]
            if not 1 <= dimension_count <= 4:
                raise InventoryError(
                    f"{path}: tensor {name!r}: dimension count must be between 1 and 4"
                )
            dimensions_raw = _read_exact(stream, 8 * dimension_count, file_size, "tensor shape")
            dimensions = list(struct.unpack(f"<{dimension_count}Q", dimensions_raw))
            tensor_type = struct.unpack(
                "<I", _read_exact(stream, 4, file_size, "tensor type")
            )[0]
            relative_offset = struct.unpack(
                "<Q", _read_exact(stream, 8, file_size, "tensor offset")
            )[0]
            try:
                size = _tensor_size(dimensions, tensor_type)
            except InventoryError as exc:
                raise InventoryError(f"{path}: tensor {name!r}: {exc}") from exc
            if relative_offset % alignment:
                raise InventoryError(
                    f"{path}: tensor {name!r} offset is not aligned to {alignment} bytes"
                )
<<<<<<< HEAD
<<<<<<< HEAD
            tensors.append(TensorInfo(name=name, offset=relative_offset, size=size))
=======
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
            tensors.append(
                TensorInfo(
                    name=name,
                    offset=relative_offset,
                    size=size,
                    elements=math.prod(dimensions),
                )
            )
<<<<<<< HEAD
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
        data_offset = (stream.tell() + alignment - 1) // alignment * alignment
        absolute: list[TensorInfo] = []
        for tensor in tensors:
            offset = data_offset + tensor.offset
            if offset + tensor.size > file_size:
                raise InventoryError(
                    f"{path}: tensor {tensor.name!r} extends beyond the source blob"
                )
<<<<<<< HEAD
<<<<<<< HEAD
            absolute.append(TensorInfo(name=tensor.name, offset=offset, size=tensor.size))
=======
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
            absolute.append(
                TensorInfo(
                    name=tensor.name,
                    offset=offset,
                    size=tensor.size,
                    elements=tensor.elements,
                )
            )
<<<<<<< HEAD
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    absolute.sort(key=lambda tensor: tensor.offset)
    for previous, current in zip(absolute, absolute[1:], strict=False):
        if current.offset < previous.offset + previous.size:
            raise InventoryError(
                f"{path}: tensors {previous.name!r} and {current.name!r} overlap"
            )
<<<<<<< HEAD
<<<<<<< HEAD
    return absolute
=======
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    return GgufHeader(
        metadata=metadata,
        tensors=absolute,
        parameter_count=sum(tensor.elements for tensor in absolute),
    )
<<<<<<< HEAD
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)


def _request_json(url: str, payload: dict[str, Any] | None = None) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def _manifest_name(path: Path, root: Path) -> str:
    parts = path.relative_to(root).parts
    if len(parts) < 4:
        raise InventoryError(f"unexpected Ollama manifest path: {path}")
    registry, namespace, model, tag = parts[-4:]
<<<<<<< HEAD
<<<<<<< HEAD
    if registry == "registry.ollama.ai" and namespace == "library":
=======
    if registry in ("registry.ollama.ai", "ollama.com") and namespace == "library":
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
        return f"{model}:{tag}"
    if registry == "hf.co":
        return f"{registry}/{namespace}/{model}:{tag}"
    if registry in ("registry.ollama.ai", "ollama.com"):
        return f"{namespace}/{model}:{tag}"
    raise InventoryError(f"unexpected Ollama registry directory: {path}")


def _manifest_index(root: Path) -> dict[str, Path]:
    # Ollama writes older models under manifests/ and newer ones under manifests-v2/.
    index: dict[str, Path] = {}
<<<<<<< HEAD
    for path in root.rglob("*"):
        if path.is_file():
            index[normalize_model_name(_manifest_name(path, root))] = path
=======
    if registry in ("registry.ollama.ai", "ollama.com") and namespace == "library":
        return f"{model}:{tag}"
    if registry == "hf.co":
        return f"{registry}/{namespace}/{model}:{tag}"
    if registry in ("registry.ollama.ai", "ollama.com"):
        return f"{namespace}/{model}:{tag}"
    raise InventoryError(f"unexpected Ollama registry directory: {path}")


def _manifest_index(root: Path) -> dict[str, Path]:
    # Ollama writes older models under manifests/ and newer ones under manifests-v2/.
    index: dict[str, Path] = {}
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    for dirname in ("manifests-v2", "manifests"):
        base = root / dirname
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if path.is_file():
                index.setdefault(normalize_model_name(_manifest_name(path, base)), path)
<<<<<<< HEAD
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    return index


def _layer_key(path: Path) -> tuple[str, ...]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    digests = tuple(
        layer["digest"]
        for layer in raw.get("layers", [])
        if layer.get("mediaType")
        in ("application/vnd.ollama.image.model", "application/vnd.ollama.image.projector")
    )
    if not digests:
        raise InventoryError(f"no inference layers in {path}")
    return digests


def _blob_path(root: Path, digest: str) -> Path:
    if re.fullmatch(r"sha256:[0-9a-f]{64}", digest) is None:
        raise InventoryError(f"unsupported blob digest {digest!r}")
    blobs_root = (Path(root) / "blobs").resolve()
    path = (blobs_root / f"sha256-{digest[7:]}").resolve()
    try:
        path.relative_to(blobs_root)
    except ValueError as exc:
        raise InventoryError(f"blob path escapes the Ollama blob directory: {digest!r}") from exc
    return path


<<<<<<< HEAD
<<<<<<< HEAD
=======
def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
def _group_key(
    name: str, architecture: str, expert_count: int | None = None
) -> tuple[str, int | None, tuple[int, ...]]:
    folded = name.casefold()
<<<<<<< HEAD
=======
def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _group_key(
    name: str, architecture: str, expert_count: int | None = None
) -> tuple[str, int | None, tuple[int, ...]]:
    folded = name.casefold()
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    block = re.fullmatch(r"blk\.(\d+)\.(.+)", name)
    if block and expert_count and expert_count > 0:
        expert_suffixes = _FUSED_EXPERT_SUFFIXES.get(architecture.casefold())
        if expert_suffixes is not None and block.group(2) in expert_suffixes:
            return ("expert", int(block.group(1)), tuple(range(expert_count)))
<<<<<<< HEAD
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    if "expert" in folded or re.search(r"(?:^|[._])exps?(?:[._]|$)", folded):
        raise InventoryError(
            f"expert tensor {name!r} requires an explicit expert-range manifest; "
            "fused expert tensors are not guessed"
        )
<<<<<<< HEAD
<<<<<<< HEAD
    block = re.fullmatch(r"blk\.(\d+)\.(.+)", name)
=======
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    if block:
        layer = int(block.group(1))
        suffix = block.group(2)
        allowed = _DENSE_BLOCK_SUFFIXES.get(architecture.casefold())
        if allowed is None or suffix not in allowed:
            raise InventoryError(
                f"unrecognized block tensor {name!r} for architecture {architecture!r}; "
                "an explicit dense-range or expert-range manifest is required"
            )
        return ("dense", layer, ())
    if name.startswith(("vision.", "v.", "mm.")):
        return ("vision", None, ())
    if name.startswith(("audio.", "a.")):
        return ("audio", None, ())
<<<<<<< HEAD
<<<<<<< HEAD
=======
    if name in _LAZY_STREAM_TENSORS:
        return ("lazy", None, ())
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
    if name in _LAZY_STREAM_TENSORS:
        return ("lazy", None, ())
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    return ("core", None, ())


def _shard_runs(
    model: str,
    architecture: str,
    source_label: str,
    digest: str,
    tensors: list[TensorInfo],
<<<<<<< HEAD
<<<<<<< HEAD
=======
    *,
    expert_count: int | None = None,
    uri: str | None = None,
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
    *,
    expert_count: int | None = None,
    uri: str | None = None,
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
) -> list[ShardSpec]:
    ordered = sorted(tensors, key=lambda tensor: tensor.offset)
    runs: list[tuple[tuple[str, int | None, tuple[int, ...]], list[TensorInfo]]] = []
    for tensor in ordered:
<<<<<<< HEAD
<<<<<<< HEAD
        key = _group_key(tensor.name, architecture)
=======
        key = _group_key(tensor.name, architecture, expert_count)
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
        key = _group_key(tensor.name, architecture, expert_count)
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
        if not runs or runs[-1][0] != key:
            runs.append((key, [tensor]))
        else:
            runs[-1][1].append(tensor)
    shards: list[ShardSpec] = []
    counters: dict[tuple[str, int | None, tuple[int, ...]], int] = {}
    for key, run in runs:
        kind, layer, expert_ids = key
        if kind in ("dense", "vision", "audio"):
            shard_kind = "dense_layer"
        elif kind == "expert":
            shard_kind = "moe_expert"
        else:
            shard_kind = "dense_layer"
        run_index = counters.get(key, 0)
        counters[key] = run_index + 1
        start = run[0].offset
        end = max(tensor.offset + tensor.size for tensor in run)
        layer_label = layer if layer is not None else "core"
        shard_id = f"{model}:{source_label}:{kind}:{layer_label}:{run_index}"
<<<<<<< HEAD
<<<<<<< HEAD
=======
        # Only a run of ordinary core tensors is pinned.  The lazily-read per-layer embedding
        # table gets its own run so a merged file cannot pin gigabytes beside token_embd.
        pinned = kind == "core"
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
        # Only a run of ordinary core tensors is pinned.  The lazily-read per-layer embedding
        # table gets its own run so a merged file cannot pin gigabytes beside token_embd.
        pinned = kind == "core"
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
        shards.append(
            ShardSpec(
                id=shard_id,
                model=model,
                kind=shard_kind,
<<<<<<< HEAD
<<<<<<< HEAD
                uri=f"blob://{digest}",
=======
                uri=uri or f"blob://{digest}",
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
                uri=uri or f"blob://{digest}",
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
                offset_bytes=start,
                size_bytes=end - start,
                source_digest=digest,
                layer_start=layer,
                layer_end=layer,
                expert_ids=expert_ids,
<<<<<<< HEAD
<<<<<<< HEAD
                residency="resident" if kind == "core" else "stream",
                evictable=kind != "core",
=======
                residency="resident" if pinned else "stream",
                evictable=not pinned,
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
                residency="resident" if pinned else "stream",
                evictable=not pinned,
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
                task_tags=("inference",),
                tensor_count=len(run),
                provenance="measured",
                metadata={
                    "source_layer": source_label,
                    "tensor_bytes": sum(tensor.size for tensor in run),
                    "first_tensor": run[0].name,
                    "last_tensor": run[-1].name,
                },
            )
        )
    return shards


def _kv_profile(model: str, info: dict[str, Any], context_tokens: int) -> KVCacheProfile:
    architecture = str(info["general.architecture"])
    prefix = f"{architecture}."
    block_count = int(info[f"{prefix}block_count"])
    head_count = int(info[f"{prefix}attention.head_count"])
    if block_count < 1 or head_count < 1:
        raise InventoryError(f"cannot establish a conservative KV profile for {model}")
    head_count_kv = info.get(f"{prefix}attention.head_count_kv")
    derived_geometry = architecture.casefold() in _DERIVED_KV_ARCHITECTURES
    if isinstance(head_count_kv, list):
        if len(head_count_kv) != block_count:
            raise InventoryError(f"incomplete per-layer KV head geometry for {model}")
        per_layer_heads = [int(value) for value in head_count_kv]
        if any(value < 0 for value in per_layer_heads):
            raise InventoryError(f"invalid per-layer KV head geometry for {model}")
        kv_heads = max(per_layer_heads, default=0)
    elif head_count_kv is None:
        if not derived_geometry:
            raise InventoryError(f"KV head count is unknown for {model}")
        kv_heads = head_count
    else:
        kv_heads = int(head_count_kv)
    if not 1 <= kv_heads <= head_count:
        raise InventoryError(f"invalid KV head count for {model}")
    key_value = info.get(f"{prefix}attention.key_length")
    value_length = info.get(f"{prefix}attention.value_length")
    if (key_value is None) != (value_length is None):
        raise InventoryError(f"incomplete KV key/value geometry for {model}")
    if key_value is None:
        if not derived_geometry:
            raise InventoryError(f"KV key/value lengths are unknown for {model}")
        embedding_length = int(info[f"{prefix}embedding_length"])
        if embedding_length < 1 or embedding_length % head_count:
            raise InventoryError(f"cannot establish a conservative KV profile for {model}")
        key_length = value_length = embedding_length // head_count
    else:
        key_length = int(key_value)
        value_length = int(value_length)
    if key_length < 1 or value_length < 1:
        raise InventoryError(f"cannot establish a conservative KV profile for {model}")
    bytes_per_token = block_count * kv_heads * (key_length + value_length) * 2
    return KVCacheProfile(
        model=model,
        context_tokens=context_tokens,
        bytes_per_token=bytes_per_token,
        source="configured_upper_bound",
    )


<<<<<<< HEAD
<<<<<<< HEAD
def build_manifest(ollama_url: str, models_root: Path, context_tokens: int) -> dict[str, Any]:
    index = _manifest_index(models_root / "manifests")
=======
def _expert_count(info: dict[str, Any], architecture: str) -> int | None:
    value = info.get(f"{architecture}.expert_count")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def build_manifest_from_gguf(
    paths: list[Path],
    *,
    name: str,
    context_tokens: int,
    quantization: str | None = None,
) -> dict[str, Any]:
    """Inventory a local GGUF that Ollama cannot install or describe itself."""
    info: dict[str, Any] = {}
    tensors: list[TensorInfo] = []
    sizes: list[int] = []
    for path in paths:
        if not path.is_file():
            raise InventoryError(f"GGUF file is missing: {path}")
        header = read_gguf_header(path)
        if not header.tensors:
            raise InventoryError(f"GGUF file has no tensors: {path}")
        split_count = header.metadata.get("split.count")
        if isinstance(split_count, int) and split_count > 1:
            raise InventoryError(
                f"{path.name} is split {header.metadata.get('split.no')} of {split_count}; "
                "merge the split with llama-gguf-split --merge before inventorying it"
            )
        info.update(header.metadata)
        tensors.extend(header.tensors)
        sizes.append(path.stat().st_size)
    architecture_value = info.get("general.architecture")
    if not architecture_value:
        raise InventoryError(f"general.architecture is missing from {paths[0]}")
    architecture = str(architecture_value)
    native_context = int(info.get(f"{architecture}.context_length") or 0)
    if native_context < 1:
        raise InventoryError(f"native context length is unknown for {name}")
    parameter_count = sum(tensor.elements for tensor in tensors)
    if parameter_count < 1:
        raise InventoryError(f"parameter count could not be measured for {name}")
    quantization_label = quantization or str(
        info.get("general.quantization") or f"gguf-file-type-{info.get('general.file_type')}"
    )
    digest = "sha256:" + _sha256_file(paths[0])
    budgeted_context = min(context_tokens, native_context)
    shards = _shard_runs(
        name,
        architecture,
        "model",
        digest,
        tensors,
        expert_count=_expert_count(info, architecture),
        uri=f"file://{paths[0].as_posix()}",
    )
    manifest = ModelManifest(
        name=name,
        digest=digest,
        architecture=architecture,
        parameter_count=parameter_count,
        quantization=quantization_label,
        context_tokens=budgeted_context,
        source_size_bytes=sizes[0],
        source_uri=f"file://{paths[0].as_posix()}",
        source_digest=digest,
        provenance="measured",
        shards=tuple(shards),
        kv_profile=_kv_profile(name, info, budgeted_context),
        metadata={
            "installed_names": [name],
            "native_context_tokens": native_context,
            "inference_layer_size_bytes": sizes,
            "inference_layer_digests": [digest],
            "aggregate_inference_layer_size_bytes": sum(sizes),
            "source_blob_size_bytes": sizes[0],
            "source_path": str(paths[0].resolve()),
            "inventory_entry_count": 1,
        },
    )
    return {"schema_version": 1, "models": [manifest.model_dump(mode="json")]}


def build_manifest(ollama_url: str, models_root: Path, context_tokens: int) -> dict[str, Any]:
    index = _manifest_index(models_root)
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
def _expert_count(info: dict[str, Any], architecture: str) -> int | None:
    value = info.get(f"{architecture}.expert_count")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def build_manifest_from_gguf(
    paths: list[Path],
    *,
    name: str,
    context_tokens: int,
    quantization: str | None = None,
) -> dict[str, Any]:
    """Inventory a local GGUF that Ollama cannot install or describe itself."""
    info: dict[str, Any] = {}
    tensors: list[TensorInfo] = []
    sizes: list[int] = []
    for path in paths:
        if not path.is_file():
            raise InventoryError(f"GGUF file is missing: {path}")
        header = read_gguf_header(path)
        if not header.tensors:
            raise InventoryError(f"GGUF file has no tensors: {path}")
        split_count = header.metadata.get("split.count")
        if isinstance(split_count, int) and split_count > 1:
            raise InventoryError(
                f"{path.name} is split {header.metadata.get('split.no')} of {split_count}; "
                "merge the split with llama-gguf-split --merge before inventorying it"
            )
        info.update(header.metadata)
        tensors.extend(header.tensors)
        sizes.append(path.stat().st_size)
    architecture_value = info.get("general.architecture")
    if not architecture_value:
        raise InventoryError(f"general.architecture is missing from {paths[0]}")
    architecture = str(architecture_value)
    native_context = int(info.get(f"{architecture}.context_length") or 0)
    if native_context < 1:
        raise InventoryError(f"native context length is unknown for {name}")
    parameter_count = sum(tensor.elements for tensor in tensors)
    if parameter_count < 1:
        raise InventoryError(f"parameter count could not be measured for {name}")
    quantization_label = quantization or str(
        info.get("general.quantization") or f"gguf-file-type-{info.get('general.file_type')}"
    )
    digest = "sha256:" + _sha256_file(paths[0])
    budgeted_context = min(context_tokens, native_context)
    shards = _shard_runs(
        name,
        architecture,
        "model",
        digest,
        tensors,
        expert_count=_expert_count(info, architecture),
        uri=f"file://{paths[0].as_posix()}",
    )
    manifest = ModelManifest(
        name=name,
        digest=digest,
        architecture=architecture,
        parameter_count=parameter_count,
        quantization=quantization_label,
        context_tokens=budgeted_context,
        source_size_bytes=sizes[0],
        source_uri=f"file://{paths[0].as_posix()}",
        source_digest=digest,
        provenance="measured",
        shards=tuple(shards),
        kv_profile=_kv_profile(name, info, budgeted_context),
        metadata={
            "installed_names": [name],
            "native_context_tokens": native_context,
            "inference_layer_size_bytes": sizes,
            "inference_layer_digests": [digest],
            "aggregate_inference_layer_size_bytes": sum(sizes),
            "source_blob_size_bytes": sizes[0],
            "source_path": str(paths[0].resolve()),
            "inventory_entry_count": 1,
        },
    )
    return {"schema_version": 1, "models": [manifest.model_dump(mode="json")]}


def build_manifest(ollama_url: str, models_root: Path, context_tokens: int) -> dict[str, Any]:
    index = _manifest_index(models_root)
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    entries = _request_json(f"{ollama_url}/api/tags")["models"]
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for entry in entries:
        name = str(entry["name"])
        shown = _request_json(f"{ollama_url}/api/show", {"model": name})
        manifest_path = index.get(normalize_model_name(name))
        if manifest_path is None:
            parent = (shown.get("details") or {}).get("parent_model")
            manifest_path = index.get(normalize_model_name(str(parent or "")))
        if manifest_path is None:
            raise InventoryError(f"local Ollama manifest not found for {name}")
        grouped.setdefault(_layer_key(manifest_path), []).append(
            {"name": name, "shown": shown, "manifest_path": manifest_path}
        )
    manifests: list[ModelManifest] = []
    for digests, group in grouped.items():
        representative = min(group, key=lambda item: (len(item["name"]), item["name"]))
        name = representative["name"]
        shown = representative["shown"]
        details = shown.get("details") or {}
        info = shown.get("model_info") or {}
        architecture_value = info.get("general.architecture") or details.get("family")
        parameter_count = int(info.get("general.parameter_count") or 0)
        if not architecture_value or parameter_count <= 0:
            raise InventoryError(f"missing architecture or parameter count for {name}")
        architecture = str(architecture_value)
        native_context = int(info.get(f"{architecture}.context_length") or 0)
        if native_context < 1:
            raise InventoryError(f"native context length is unknown for {name}")
        budgeted_context = min(context_tokens, native_context)
        shards: list[ShardSpec] = []
        source_sizes: list[int] = []
        for digest in digests:
            path = _blob_path(models_root, digest)
            if not path.is_file():
                raise InventoryError(f"local GGUF blob is missing: {path}")
            source_sizes.append(path.stat().st_size)
            source_label = "model" if digest == digests[0] else f"projector-{len(shards)}"
            tensors = read_gguf_tensors(path)
            if not tensors:
                raise InventoryError(f"local GGUF blob has no tensors: {path}")
            shards.extend(
<<<<<<< HEAD
<<<<<<< HEAD
                _shard_runs(name, architecture, source_label, digest, tensors)
=======
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
                _shard_runs(
                    name,
                    architecture,
                    source_label,
                    digest,
                    tensors,
                    expert_count=_expert_count(info, architecture),
                )
<<<<<<< HEAD
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
            )
        aliases = tuple(sorted(item["name"] for item in group if item["name"] != name))
        manifests.append(
            ModelManifest(
                name=name,
                aliases=aliases,
                digest=digests[0],
                architecture=architecture,
                parameter_count=parameter_count,
                quantization=str(details.get("quantization_level") or "unknown"),
                context_tokens=budgeted_context,
                source_size_bytes=source_sizes[0],
                source_uri=f"blob://{digests[0]}",
                source_digest=digests[0],
                provenance="measured",
                shards=tuple(shards),
                kv_profile=_kv_profile(name, info, budgeted_context),
                metadata={
                    "installed_names": sorted(item["name"] for item in group),
                    "native_context_tokens": native_context,
                    "inference_layer_digests": list(digests),
                    "inference_layer_size_bytes": source_sizes,
                    "source_blob_size_bytes": source_sizes[0],
                    "aggregate_inference_layer_size_bytes": sum(source_sizes),
                    "inventory_entry_count": len(group),
                },
            )
        )
    return {
        "schema_version": 1,
        "models": [manifest.model_dump(mode="json") for manifest in manifests],
    }


<<<<<<< HEAD
<<<<<<< HEAD
=======
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
def _merge_models(existing: Path, models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace same-name entries without dropping models already in the inventory."""
    if not existing.is_file():
        return models
    raw = yaml.safe_load(existing.read_text(encoding="utf-8")) or {}
    names = {str(model["name"]) for model in models}
    kept = [item for item in (raw.get("models") or []) if item.get("name") not in names]
    return kept + models


<<<<<<< HEAD
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument(
        "--models-root", type=Path, default=Path(os.environ.get("OLLAMA_MODELS", ""))
    )
    parser.add_argument("--context", type=int, default=4096)
<<<<<<< HEAD
<<<<<<< HEAD
=======
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    parser.add_argument(
        "--gguf",
        type=Path,
        nargs="+",
        help="inventory local GGUF file(s) instead of asking a running Ollama",
    )
    parser.add_argument("--name", help="model name to record a --gguf inventory under")
    parser.add_argument(
        "--quantization", help="quantization label to record for a --gguf inventory"
    )
<<<<<<< HEAD
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    parser.add_argument("--output", type=Path, default=Path("config/shard_manifest.yaml"))
    args = parser.parse_args(argv)
    if args.context < 1:
        parser.error("--context must be positive")
<<<<<<< HEAD
<<<<<<< HEAD
    if not args.models_root.is_dir():
=======
    if args.gguf:
        if not args.name:
            parser.error("--name is required with --gguf")
    elif not args.models_root.is_dir():
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
        parser.error("Ollama model root is unavailable; pass --models-root")
    try:
        if args.gguf:
            manifest = build_manifest_from_gguf(
                args.gguf,
                name=args.name,
                context_tokens=args.context,
                quantization=args.quantization,
            )
        else:
            manifest = build_manifest(args.ollama_url, args.models_root, args.context)
    except (InventoryError, OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"inventory: {exc}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
<<<<<<< HEAD
=======
    if args.gguf:
        if not args.name:
            parser.error("--name is required with --gguf")
    elif not args.models_root.is_dir():
        parser.error("Ollama model root is unavailable; pass --models-root")
    try:
        if args.gguf:
            manifest = build_manifest_from_gguf(
                args.gguf,
                name=args.name,
                context_tokens=args.context,
                quantization=args.quantization,
            )
        else:
            manifest = build_manifest(args.ollama_url, args.models_root, args.context)
    except (InventoryError, OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"inventory: {exc}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest["models"] = _merge_models(args.output, manifest["models"])
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
    manifest["models"] = _merge_models(args.output, manifest["models"])
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    args.output.write_text(
        yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    names = sum(len(model["metadata"]["installed_names"]) for model in manifest["models"])
    print(
        f"Wrote {len(manifest['models'])} manifests covering {names} installed names "
        f"to {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
