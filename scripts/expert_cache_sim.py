#!/usr/bin/env python3
# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Replay MoE router traces against byte-budgeted expert caches and predict what leasing is worth.

This is an offline model of a mechanism that does not exist yet: expert-range leasing, where the
runtime maps the byte range of a selected expert instead of a whole layer shard. Nothing here runs
a model, and no number it prints is a measurement of this host. Throughputs are the measured byte
path of docs/model_sharding.md (40.7 MiB/s for the volume, 4,586.7 MiB/s for the NVMe device) and
the expert byte sizes come from the installed GGUF tensor tables, but hit rate, bytes per token and
tokens/s ceiling are model output. Every table row says so.

Inputs are the traces written by the patched server when LLAMA_LITERESIDENT_EXPERT_TRACE names a
file (see .scratch/llama.cpp/src/llama-expert-trace.h for the byte layout). A trace carries its own
geometry, so it can be replayed without the model; pass --manifest to also cross-check those strides
against the GGUF and to add the per-token bytes that no expert cache can avoid (attention, router,
norms, shared experts).

    ./.venv/Scripts/python.exe scripts/expert_cache_sim.py --trace traces/gptoss_qa.lret
    ./.venv/Scripts/python.exe scripts/expert_cache_sim.py --trace a.lret --trace b.lret \
        --shared-cache --manifest data/runtime_shards/gpt-oss-20b/manifest.json

With no capture available, --synthesize generates routing over the measured geometry of a profile
so the sweep is still reproducible; the task column then reads synthetic:<model>:<task>.

    ./.venv/Scripts/python.exe scripts/expert_cache_sim.py \
        --manifest data/runtime_shards/gpt-oss-20b/manifest.json \
        --synthesize document-qa:zipf --synthesize lesson-planning:task_affine

--lookahead answers a separate question: how much of the next expert selection a router-side
predictor could have known in advance, which is the ceiling any lookahead prefetch would reach.

    ./.venv/Scripts/python.exe scripts/expert_cache_sim.py --trace a.lret --lookahead

Three eviction rules are available: lru, lru_affinity (prefer to drop another task's block), and
lru_hotset, which models Colibri's on-disk usage table by pinning the experts a warm-up prefix
selected most often so LRU cannot evict them. Pass --policies lru,lru_affinity,lru_hotset to
compare them; the older two keep the numbers they produced before the third one existed.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import struct
import sys
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

KIB = 1024
MIB = 1024 * KIB
GIB = 1024 * MIB

TRACE_MAGIC = b"LRET"
TRACE_VERSION = 1
RECORD_GEOMETRY = 1
RECORD_ROUTING = 2

#: The two byte paths measured on this host (docs/model_sharding.md). A ceiling divides by these.
DEFAULT_VOLUME_MIB_S = 40.7
DEFAULT_NVME_MIB_S = 4586.7

#: Names the replay understands. A new policy may only change the eviction *choice*: the rows the
#: older policies print are asserted byte-identical, and a policy runs only when it is named.
POLICIES = ("lru", "lru_affinity", "lru_hotset")

#: Colibri keeps the dense part resident, streams the routed experts, and pins the ones its on-disk
#: usage table (.coli_usage) has seen often. The warm-up prefix stands in for that table offline:
#: the first fraction of a trace, or an earlier trace of the same task. pin fraction caps how much
#: of the byte budget the usage table may hold out of LRU's reach; the rest runs as plain LRU.
HOTSET_WARMUP_FRACTION = 0.25
HOTSET_PIN_FRACTION = 0.5

GGUF_FIXED = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4),
    6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}
GGUF_STRING = 8
GGUF_ARRAY = 9


# --------------------------------------------------------------------------- trace reading


class TraceFormatError(ValueError):
    """The file is not a trace this reader can trust."""


@dataclass(frozen=True)
class ExpertGeometry:
    """One stacked expert weight tensor, as the server reported it at load time."""

    layer: int
    name: str
    ggml_type: int
    n_expert: int
    expert_bytes: int
    tensor_bytes: int


@dataclass(frozen=True)
class RoutingRecord:
    """The ids one graph step selected for one layer, n_used per token in token order."""

    step: int
    layer: int
    n_tokens: int
    n_used: int
    ids: tuple[int, ...]


@dataclass(frozen=True)
class ExpertTrace:
    task: str
    geometry: tuple[ExpertGeometry, ...]
    records: tuple[RoutingRecord, ...]
    source: str

    def expert_bytes_per_layer(self) -> dict[int, int]:
        out: dict[int, int] = {}
        for item in self.geometry:
            out[item.layer] = out.get(item.layer, 0) + item.expert_bytes
        return out

    def n_expert_per_layer(self) -> dict[int, int]:
        return {item.layer: item.n_expert for item in self.geometry}

    def layers(self) -> list[int]:
        return sorted({item.layer for item in self.geometry})


def _u32(read, label: str) -> int:
    raw = read(4)
    if len(raw) != 4:
        raise TraceFormatError(f"{label}: wanted 4 bytes, found {len(raw)}")
    return struct.unpack("<I", raw)[0]


def _u64(read, label: str) -> int:
    raw = read(8)
    if len(raw) != 8:
        raise TraceFormatError(f"{label}: wanted 8 bytes, found {len(raw)}")
    return struct.unpack("<Q", raw)[0]


def read_trace(path: Path) -> ExpertTrace:
    """Read one LRET file. Unknown versions and short tails are errors, not silent truncation."""
    geometry: list[ExpertGeometry] = []
    records: list[RoutingRecord] = []
    with open(path, "rb") as fh:
        read = fh.read
        if read(4) != TRACE_MAGIC:
            raise TraceFormatError(f"{path}: not an {TRACE_MAGIC.decode()} expert trace")
        version = _u32(read, f"{path}: version")
        if version != TRACE_VERSION:
            raise TraceFormatError(f"{path}: unsupported trace version {version}")
        task_len = _u32(read, f"{path}: task length")
        if task_len > 4096:
            raise TraceFormatError(f"{path}: implausible task length {task_len}")
        task = read(task_len).decode("utf-8", "replace")
        flags = _u32(read, f"{path}: flags")
        if flags & ~1:
            raise TraceFormatError(f"{path}: unsupported trace flags {flags}")

        while True:
            head = fh.read(4)
            if not head:
                break
            if len(head) != 4:
                raise TraceFormatError(f"{path}: torn record header at offset {fh.tell()}")
            kind = struct.unpack("<I", head)[0]
            if kind == RECORD_GEOMETRY:
                layer = _u32(read, "geometry layer")
                name_len = _u32(read, "geometry name length")
                if name_len > 1024:
                    raise TraceFormatError(f"{path}: implausible tensor name length {name_len}")
                name = read(name_len).decode("utf-8", "replace")
                ggml_type = _u32(read, "geometry type")
                n_expert = _u32(read, "geometry n_expert")
                expert_bytes = _u64(read, "geometry expert bytes")
                tensor_bytes = _u64(read, "geometry tensor bytes")
                if n_expert and tensor_bytes and tensor_bytes % expert_bytes:
                    raise TraceFormatError(
                        f"{path}: {name} spans {tensor_bytes} bytes, not a whole number of "
                        f"{expert_bytes}-byte experts"
                    )
                geometry.append(
                    ExpertGeometry(layer, name, ggml_type, n_expert, expert_bytes, tensor_bytes)
                )
            elif kind == RECORD_ROUTING:
                layer = _u32(read, "record layer")
                step = _u64(read, "record step")
                n_tokens = _u32(read, "record n_tokens")
                n_used = _u32(read, "record n_used")
                count = n_tokens * n_used
                if count > (1 << 26):
                    raise TraceFormatError(f"{path}: implausible record of {count} ids")
                raw = read(count * 2)
                if len(raw) != count * 2:
                    raise TraceFormatError(f"{path}: torn id data in step {step} layer {layer}")
                ids = struct.unpack(f"<{count}H", raw)
                records.append(RoutingRecord(step, layer, n_tokens, n_used, ids))
            else:
                raise TraceFormatError(f"{path}: unknown record kind {kind}")

    if not geometry:
        raise TraceFormatError(f"{path}: no geometry records, the trace captured no MoE layer")
    return ExpertTrace(
        task=task, geometry=tuple(geometry), records=tuple(records), source=str(path)
    )


def write_trace(
    path: Path, task: str, geometry: list[ExpertGeometry], records: list[RoutingRecord]
) -> None:
    """Emit the same byte layout the server writes, so tests exercise the real reader."""
    with open(path, "wb") as fh:
        fh.write(TRACE_MAGIC)
        fh.write(struct.pack("<II", TRACE_VERSION, len(task.encode())))
        fh.write(task.encode())
        fh.write(struct.pack("<I", 1))
        for item in geometry:
            name = item.name.encode()
            fh.write(struct.pack("<III", RECORD_GEOMETRY, item.layer, len(name)))
            fh.write(name)
            fh.write(
                struct.pack(
                    "<IIQQ", item.ggml_type, item.n_expert, item.expert_bytes, item.tensor_bytes
                )
            )
        for rec in records:
            ids = struct.pack(f"<{len(rec.ids)}H", *rec.ids)
            fh.write(struct.pack("<II", RECORD_ROUTING, rec.layer))
            fh.write(struct.pack("<Q", rec.step))
            fh.write(struct.pack("<II", rec.n_tokens, rec.n_used))
            fh.write(ids)


# -------------------------------------------------------------------------- GGUF geometry


class _GgufReader:
    def __init__(self, fh: object, file_size: int):
        self.fh = fh
        self.file_size = file_size

    def raw(self, n: int) -> bytes:
        if n > self.file_size - self.fh.tell():
            raise ValueError(f"GGUF field of {n} bytes runs past the file")
        data = self.fh.read(n)
        if len(data) != n:
            raise ValueError("truncated GGUF")
        return data

    def num(self, fmt: str) -> int:
        return struct.unpack(fmt, self.raw(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        return self.raw(self.num("<Q")).decode("utf-8", "replace")


@dataclass(frozen=True)
class GgufTensor:
    name: str
    dims: tuple[int, ...]
    ggml_type: int
    offset: int
    size_bytes: int


@dataclass(frozen=True)
class GgufShard:
    path: Path
    meta: dict[str, object]
    tensors: tuple[GgufTensor, ...]


def read_gguf_tensors(path: Path) -> GgufShard:
    """Parse the KV and tensor-info tables of a GGUF file, read-only.

    This fork writes tensor dimensions as int64 rather than upstream's uint32, which the caller
    cannot detect from the version field, so both widths are tried and the one that yields a
    self-consistent offset table wins.
    """
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        file_size = fh.tell()
        fh.seek(0)
        if fh.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        for dim_fmt in ("<Q", "<I"):
            fh.seek(4)
            try:
                shard = _read_gguf_body(fh, file_size, dim_fmt)
            except (ValueError, struct.error):
                continue
            if shard is not None:
                return shard
    raise ValueError(f"{path}: tensor-info table is not parseable as a GGUF file")


def _read_gguf_body(fh: object, file_size: int, dim_fmt: str) -> GgufShard | None:
    r = _GgufReader(fh, file_size)
    version = r.num("<I")
    if version not in (2, 3):
        return None
    n_tensors = r.num("<Q")
    n_kv = r.num("<Q")
    if n_tensors > 1_000_000 or n_kv > 1_000_000:
        return None
    meta: dict[str, object] = {}
    for _ in range(n_kv):
        key = r.string()
        value_type = r.num("<I")
        if value_type == GGUF_STRING:
            value: object = r.string()
        elif value_type == GGUF_ARRAY:
            element_type = r.num("<I")
            count = r.num("<Q")
            minimum = 8 if element_type in (GGUF_STRING, GGUF_ARRAY) else 1
            if element_type not in GGUF_FIXED and element_type not in (GGUF_STRING, GGUF_ARRAY):
                return None
            if count > (file_size - fh.tell()) // max(minimum, 1):
                return None
            for _ in range(count):
                if element_type == GGUF_STRING:
                    r.string()
                elif element_type in GGUF_FIXED:
                    r.num(GGUF_FIXED[element_type][0])
                else:
                    return None
            value = f"<array of {count} x type {element_type}>"
        elif value_type in GGUF_FIXED:
            value = r.num(GGUF_FIXED[value_type][0])
        else:
            return None
        if key.startswith(("general.", "split.", "literesident")) or "expert" in key:
            meta[key] = value

    rows = []
    for _ in range(n_tensors):
        name_len = r.num("<Q")
        if name_len > 1024:
            return None
        name = r.raw(name_len).decode("utf-8", "replace")
        n_dims = r.num("<I")
        if n_dims > 4:
            return None
        dims = tuple(r.num(dim_fmt) for _ in range(n_dims))
        rows.append((name, dims, r.num("<I"), r.num("<Q")))

    # gguf_add_tensor lays tensors out back to back: offset = prev + GGML_PAD(bytes, alignment).
    # The gap between offsets is therefore the real on-disk size, and the last tensor runs to the
    # end of the data section, whose start is the padded end of the header we just walked. That
    # avoids copying the fork's type-size table and measures the stride instead of deriving it.
    alignment = meta.get("general.alignment")
    if not isinstance(alignment, int) or alignment <= 0:
        alignment = 32  # GGUF_DEFAULT_ALIGNMENT
    data_start = (fh.tell() + alignment - 1) // alignment * alignment
    ordered = sorted(off for _n, _d, _t, off in rows)
    sizes = {}
    for i, off in enumerate(ordered):
        end = ordered[i + 1] if i + 1 < len(ordered) else file_size - data_start
        sizes[off] = end - off

    tensors = tuple(
        GgufTensor(name, dims, ggml_type, off, sizes[off])
        for name, dims, ggml_type, off in rows
    )
    if any(t.size_bytes <= 0 for t in tensors):
        return None
    return GgufShard(Path(fh.name), meta, tensors)


EXPERT_SUFFIXES = (".ffn_gate_exps.weight", ".ffn_up_exps.weight", ".ffn_down_exps.weight",
                   ".ffn_gate_up_exps.weight", ".ffn_gate_exps.bias", ".ffn_up_exps.bias",
                   ".ffn_down_exps.bias")


@dataclass(frozen=True)
class LayerBytes:
    """What one layer costs per token, split by whether an expert cache can avoid it."""

    layer: int
    shard_bytes: int
    routed_bytes: int
    expert_bytes: int
    n_expert: int
    tensors: tuple[str, ...]

    @property
    def fixed_bytes(self) -> int:
        """Attention, router, norms and shared experts: read on every token whatever is cached."""
        return max(self.shard_bytes - self.routed_bytes, 0)


def gguf_layer_bytes(shards: list[GgufShard]) -> dict[int, LayerBytes]:
    """Split each layer shard into expert-stackable bytes and bytes every token must stream.

    The expert axis is the tensor's last dimension: a stacked weight is (n, n, n_expert) and
    its bias is (n, n_expert). A tensor whose final dimension is not the layer's expert count
    is not stacked per expert, so it stays in the unavoidable part of the shard.
    """
    out: dict[int, LayerBytes] = {}
    for shard in shards:
        per_layer: dict[int, list[GgufTensor]] = {}
        for tensor in shard.tensors:
            if tensor.name.endswith(EXPERT_SUFFIXES):
                per_layer.setdefault(int(tensor.name.split(".")[1]), []).append(tensor)
        for layer, items in sorted(per_layer.items()):
            if layer in out:
                raise ValueError(f"layer {layer} appears in two shard files")
            n_expert = max(tensor.dims[-1] for tensor in items if tensor.dims)
            routed = 0
            per_expert = 0
            names: list[str] = []
            for tensor in items:
                if not tensor.dims or tensor.dims[-1] != n_expert:
                    continue
                stride, rem = divmod(tensor.size_bytes, n_expert)
                if rem:
                    raise ValueError(
                        f"{shard.path.name}: {tensor.name} spans {tensor.size_bytes} bytes, which "
                        f"is not a whole number of {n_expert} experts; the expert axis is not "
                        "contiguous"
                    )
                routed += tensor.size_bytes
                per_expert += stride
                names.append(tensor.name)
            out[layer] = LayerBytes(
                layer=layer,
                shard_bytes=shard.path.stat().st_size,
                routed_bytes=routed,
                expert_bytes=per_expert,
                n_expert=n_expert,
                tensors=tuple(sorted(names)),
            )
    return out


# ------------------------------------------------------------------------ cache modelling


@dataclass(frozen=True)
class TokenEvent:
    """Every expert one generated token asks for in one layer."""

    layer: int
    experts: tuple[int, ...]


def token_events(trace: ExpertTrace) -> list[TokenEvent]:
    events: list[TokenEvent] = []
    for record in trace.records:
        for index in range(record.n_tokens):
            start = index*record.n_used
            events.append(TokenEvent(record.layer, record.ids[start:start + record.n_used]))
    return events


@dataclass(frozen=True)
class CacheStats:
    task: str
    policy: str
    capacity_bytes: int
    capacity_gib: float
    tokens: int
    accesses: int
    misses: int
    resident_bytes: int
    #: blocks the usage table held at the end of the replay; zero for every policy but lru_hotset
    hotset_pinned_blocks: int
    #: predictions, not measurements: a byte-path model over the geometry above
    model_hit_rate: float
    model_miss_bytes_per_token: float
    model_bytes_per_token: float
    model_tokens_per_s_volume: float | None
    model_tokens_per_s_nvme: float | None

    def as_row(self) -> dict[str, object]:
        return asdict(self)


def _ceil_throughput(bytes_per_token: float, mib_per_s: float) -> float | None:
    if bytes_per_token <= 0:
        return None  # nothing has to come off the disk, so bandwidth is not the limit
    return round(mib_per_s * MIB / bytes_per_token, 4)


def simulate(
    traces: list[ExpertTrace],
    *,
    capacity_bytes: int,
    policy: str = "lru",
    expert_bytes_per_layer: dict[int, int] | None = None,
    fixed_bytes_per_token: int = 0,
    page_bytes: int = 0,
    shared_cache: bool = False,
    volume_mib_s: float = DEFAULT_VOLUME_MIB_S,
    nvme_mib_s: float = DEFAULT_NVME_MIB_S,
    hotset_warmup: float = HOTSET_WARMUP_FRACTION,
    hotset_pin_fraction: float = HOTSET_PIN_FRACTION,
) -> list[CacheStats]:
    """Replay routing over a byte-budgeted LRU, once per trace, or once across all of them.

    policy="lru" evicts the least recently used expert block. policy="lru_affinity" is the same
    cache with task locality: on eviction it prefers a block belonging to another task, which is
    what keeping a session's hot experts costs you when the session changes. policy="lru_hotset"
    is the Colibri shape: the experts a warm-up prefix selected most often are pinned by a usage
    table and LRU cannot take them, the rest of the budget runs as plain LRU. A pinned block still
    misses on its first visit, because reading the usage table off disk costs the same bytes the
    pin keeps resident - a pin buys retention, not a free load.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}, expected one of {POLICIES}")

    per_layer = expert_bytes_per_layer or {}
    rows: list[CacheStats] = []
    # a shared cache is the multi-task session: one resident set, replayed trace after trace.
    # separate caches answer what a single task on its own would see, starting cold.
    cache: OrderedDict[tuple[int, int], tuple[int, str]] = OrderedDict()
    learned: set[tuple[int, int]] = set()

    for trace in traces:
        events = token_events(trace)
        pins: frozenset[tuple[int, int]] = frozenset()
        if policy == "lru_hotset":
            counts = expert_usage(events, per_layer, hotset_warmup)
            pins = hotset_pins(counts, per_layer, capacity_bytes, page_bytes, hotset_pin_fraction)
            if shared_cache:
                # one session, one usage table: what an earlier task learned protects it too
                learned |= pins
                pins = frozenset(learned)
        rows.append(_run_events(
            trace.task, policy, capacity_bytes, events, per_layer, page_bytes,
            cache if shared_cache else OrderedDict(),
            fixed_bytes_per_token, volume_mib_s, nvme_mib_s, pins,
        ))
    return rows


def _item_bytes(expert_bytes: int, page_bytes: int) -> int:
    if page_bytes <= 0:
        return expert_bytes
    return -(-expert_bytes // page_bytes) * page_bytes  # a lease cannot end mid-page


def expert_usage(
    events: list[TokenEvent], per_layer: dict[int, int], warmup_fraction: float
) -> dict[int, dict[int, int]]:
    """Selection counts per (layer, expert) over the warm-up prefix of a trace."""
    limit = int(len(events) * min(max(warmup_fraction, 0.0), 1.0))
    counts: dict[int, dict[int, int]] = {}
    for event in events[:limit]:
        if per_layer.get(event.layer, 0) <= 0:
            continue
        row = counts.setdefault(event.layer, {})
        for expert in event.experts:
            row[expert] = row.get(expert, 0) + 1
    return counts


def hotset_pins(
    counts: dict[int, dict[int, int]],
    per_layer: dict[int, int],
    capacity_bytes: int,
    page_bytes: int = 0,
    pin_fraction: float = HOTSET_PIN_FRACTION,
) -> frozenset[tuple[int, int]]:
    """The (layer, expert) blocks a usage table pins, capped at pin_fraction of the budget.

    The pin budget is split evenly across the layers the warm-up prefix saw, so a usage table
    cannot spend the whole budget on layer 0 and leave the deep layers unpinned. Within a layer
    the ranking is by warm-up count with the lower expert id breaking ties, so the pinned set is a
    function of the counts alone and a rebuild from the same routing pins the same blocks. A layer
    whose blocks are individually larger than its share pins nothing.
    """
    budget = capacity_bytes * min(max(pin_fraction, 0.0), 1.0)
    layers = sorted(layer for layer in counts if per_layer.get(layer, 0) > 0)
    if not layers:
        return frozenset()
    share = budget / len(layers)
    pins: set[tuple[int, int]] = set()
    for layer in layers:
        item = _item_bytes(per_layer[layer], page_bytes)
        used = 0
        for expert, _count in sorted(counts[layer].items(), key=lambda kv: (-kv[1], kv[0])):
            if used + item > share:
                break
            pins.add((layer, expert))
            used += item
    return frozenset(pins)


def _evict(
    cache: OrderedDict[tuple[int, int], tuple[int, str]],
    current_task: str,
    policy: str,
    pins: frozenset[tuple[int, int]] = frozenset(),
) -> int:
    # move_to_end marks the recent side, so the front of the map is the least recently used
    key = next(iter(cache)) if policy == "lru" else None
    if policy == "lru_hotset":
        # the usage table is what makes these blocks unfree: LRU never takes them, and only when
        # nothing else is left does the budget win over the pin, so the replay always terminates
        key = next((k for k in cache if k not in pins), None)
        if key is None:
            key = next(iter(cache))
    if key is None:
        # prefer a block left by another task; fall back to the oldest overall
        key = next((k for k, (_b, t) in cache.items() if t != current_task), None)
        if key is None:
            key = next(iter(cache))
    _bytes, _task = cache.pop(key)
    return _bytes


def _run_events(
    task: str,
    policy: str,
    capacity_bytes: int,
    events: list[TokenEvent],
    per_layer: dict[int, int],
    page_bytes: int,
    cache: OrderedDict[tuple[int, int], tuple[int, str]],
    fixed_bytes_per_token: int,
    volume_mib_s: float,
    nvme_mib_s: float,
    pins: frozenset[tuple[int, int]] = frozenset(),
) -> CacheStats:
    resident = sum(b for b, _t in cache.values())
    accesses = hits = misses = miss_bytes = 0

    for event in events:
        stride = per_layer.get(event.layer, 0)
        if stride <= 0:
            continue
        item = _item_bytes(stride, page_bytes)
        for expert in event.experts:
            accesses += 1
            key = (event.layer, expert)
            if key in cache:
                hits += 1
                cache.move_to_end(key)
                continue
            misses += 1
            miss_bytes += item
            cache[key] = (item, task)
            resident += item
            while resident > capacity_bytes and cache:
                resident -= _evict(cache, task, policy, pins)
            if key in cache:  # a block larger than the whole budget cannot stay resident
                cache.move_to_end(key)

    tokens = len(events)
    per_token = (miss_bytes / tokens) if tokens else 0.0
    total = per_token + fixed_bytes_per_token
    return CacheStats(
        task=task,
        policy=policy,
        capacity_bytes=capacity_bytes,
        capacity_gib=round(capacity_bytes / GIB, 4),
        tokens=tokens,
        accesses=accesses,
        misses=misses,
        resident_bytes=resident,
        hotset_pinned_blocks=sum(1 for key in cache if key in pins),
        model_hit_rate=round(hits / accesses, 6) if accesses else 0.0,
        model_miss_bytes_per_token=round(per_token, 4),
        model_bytes_per_token=round(total, 4),
        model_tokens_per_s_volume=_ceil_throughput(total, volume_mib_s),
        model_tokens_per_s_nvme=_ceil_throughput(total, nvme_mib_s),
    )


# -------------------------------------------------------------------------- router lookahead


@dataclass(frozen=True)
class LookaheadStats:
    """How much of a selection a predictor could have known before the router asked for it.

    cross_layer_rate answers "of the experts layer N+1 picked for this token, how many had layer N
    of the same token picked" - the signal a within-token router lookahead would use.
    cross_token_rate answers the same against the previous token's picks at the same layer, which is
    what prefetching the next decode step's experts would use. Both are ceilings: what a perfect
    predictor of that form could hit, not what any predictor does hit.
    """

    task: str
    frames: int
    layers: int
    cross_layer_hits: int
    cross_layer_total: int
    cross_token_hits: int
    cross_token_total: int

    @property
    def cross_layer_rate(self) -> float:
        return self.cross_layer_hits / self.cross_layer_total if self.cross_layer_total else 0.0

    @property
    def cross_token_rate(self) -> float:
        return self.cross_token_hits / self.cross_token_total if self.cross_token_total else 0.0

    def as_row(self) -> dict[str, object]:
        row = asdict(self)
        row["model_cross_layer_rate"] = round(self.cross_layer_rate, 6)
        row["model_cross_token_rate"] = round(self.cross_token_rate, 6)
        return row


def token_frames(trace: ExpertTrace) -> list[dict[int, tuple[int, ...]]]:
    """One entry per generated token: layer -> the ids that token selected, in trace order."""
    frames: dict[tuple[int, int], dict[int, tuple[int, ...]]] = {}
    for record in trace.records:
        for index in range(record.n_tokens):
            start = index * record.n_used
            picks = record.ids[start:start + record.n_used]
            frames.setdefault((record.step, index), {})[record.layer] = picks
    return list(frames.values())


def lookahead_stats(trace: ExpertTrace) -> LookaheadStats:
    """Count the two predictor ceilings over one trace's routing."""
    frames = token_frames(trace)
    layers = trace.layers()

    cross_layer_hits = cross_layer_total = 0
    for frame in frames:
        ordered = [layer for layer in layers if layer in frame]
        for earlier, later in zip(ordered, ordered[1:], strict=False):
            known = set(frame[earlier])
            picks = frame[later]
            cross_layer_total += len(picks)
            cross_layer_hits += sum(1 for expert in picks if expert in known)

    cross_token_hits = cross_token_total = 0
    previous: dict[int, tuple[int, ...]] | None = None
    for frame in frames:
        if previous is not None:
            for layer, picks in frame.items():
                seen = previous.get(layer)
                if seen is None:
                    continue
                known = set(seen)
                cross_token_total += len(picks)
                cross_token_hits += sum(1 for expert in picks if expert in known)
        previous = frame
    return LookaheadStats(
        task=trace.task,
        frames=len(frames),
        layers=len(layers),
        cross_layer_hits=cross_layer_hits,
        cross_layer_total=cross_layer_total,
        cross_token_hits=cross_token_hits,
        cross_token_total=cross_token_total,
    )


def lookahead_group(row: LookaheadStats) -> str:
    """The routing model behind a synthesised trace, or "traced" for a capture."""
    parts = row.task.split(":")
    return parts[1] if len(parts) == 3 and parts[0] == "synthetic" else "traced"


def summarize_lookahead(
    rows: list[LookaheadStats], key: Callable[[LookaheadStats], str] = lookahead_group
) -> dict[str, tuple[int, int, int, int]]:
    """Pool the raw counts by routing model or by workload, so a share weighs its selections."""
    out: dict[str, tuple[int, int, int, int]] = {}
    for row in rows:
        group = key(row)
        hits_l, total_l, hits_t, total_t = out.get(group, (0, 0, 0, 0))
        out[group] = (
            hits_l + row.cross_layer_hits, total_l + row.cross_layer_total,
            hits_t + row.cross_token_hits, total_t + row.cross_token_total,
        )
    return out


def lookahead_workload(row: LookaheadStats) -> str:
    """The workload label of a trace: the task a capture tagged, or the one we synthesized."""
    parts = row.task.split(":")
    return parts[2] if len(parts) == 3 and parts[0] == "synthetic" else row.task


def _print_lookahead_group(groups: dict[str, tuple[int, int, int, int]], title: str) -> None:
    print(f"{title:26} {'layer->layer':>13} {'token->token':>13}")
    print("-" * 53)
    for key, (hits_l, total_l, hits_t, total_t) in sorted(groups.items()):
        layer = 100.0 * hits_l / total_l if total_l else 0.0
        token = 100.0 * hits_t / total_t if total_t else 0.0
        print(f"{key[:26]:26} {layer:12.2f}% {token:12.2f}%")


def print_lookahead(rows: list[LookaheadStats]) -> None:
    print()
    print("ROUTER-LOOKAHEAD PREDICTABILITY. The same caveat applies: the routing of synthetic:*")
    print("rows was generated, so those shares are properties of the routing model. A row from a")
    print("capture is a measurement of the ids that run selected.")
    print()
    print(f"{'task':26} {'tok':>5} {'lay':>4} {'layer->layer':>13} {'token->token':>13}")
    print("-" * 64)
    for row in rows:
        print(
            f"{row.task[:26]:26} {row.frames:5d} {row.layers:4d} "
            f"{row.cross_layer_rate * 100:12.2f}% {row.cross_token_rate * 100:12.2f}%"
        )
    print()
    _print_lookahead_group(summarize_lookahead(rows), "routing model")
    print()
    _print_lookahead_group(summarize_lookahead(rows, lookahead_workload), "workload")


# ------------------------------------------------------------------------- cross-checking


def crosscheck_traces(traces: list[ExpertTrace], shards: list[GgufShard]) -> list[str]:
    """Compare the strides the server reported with the strides the GGUF actually has."""
    by_name: dict[str, GgufTensor] = {}
    for shard in shards:
        for tensor in shard.tensors:
            by_name[tensor.name] = tensor

    problems: list[str] = []
    for trace in traces:
        for item in trace.geometry:
            tensor = by_name.get(item.name)
            if tensor is None:
                problems.append(f"{trace.source}: {item.name} is not in the artifact")
                continue
            if not tensor.dims:
                problems.append(f"{trace.source}: {item.name} has no dimensions in the GGUF")
                continue
            n_expert = tensor.dims[-1]
            stride, rem = divmod(tensor.size_bytes, n_expert)
            if rem:
                problems.append(
                    f"{trace.source}: {item.name} spans {tensor.size_bytes} bytes, which is not a "
                    "whole number of experts in the GGUF"
                )
                continue
            if stride != item.expert_bytes:
                problems.append(
                    f"{trace.source}: {item.name} stride is {item.expert_bytes} in the trace and "
                    f"{stride} in the GGUF"
                )
            if n_expert != item.n_expert:
                problems.append(
                    f"{trace.source}: {item.name} has {item.n_expert} experts in the trace and "
                    f"{n_expert} in the GGUF"
                )
    return problems


def trace_layer_bytes(trace: ExpertTrace) -> dict[int, int]:
    """Bytes one leased expert occupies in one layer, summed over that layer expert tensors."""
    return trace.expert_bytes_per_layer()


def streaming_bytes_per_token(layers: dict[int, LayerBytes]) -> int:
    """Whole-layer streaming cost for one token: every byte of every layer shard."""
    return sum(layer.shard_bytes for layer in layers.values())


# ---------------------------------------------------------------------------- synthesis

#: The routing models --synthesize offers. Each is an assumption about what a router does; none
#: of them is a measurement of these routers. Only the byte geometry comes from the GGUF.
SYNTH_MODELS = ("uniform", "zipf", "task_affine", "temporal")

_ZIPF_ALPHA = 1.0        # hub experts: a trained MoE router is far from uniform
_TASK_FRACTION = 0.25    # share of the pool a task prefers
_TASK_WEIGHT = 0.75      # share of a token's picks drawn from that preferred set
_TEMPORAL_STICKY = 0.5   # share of a token's picks carried over from the previous token


def _expert_stack(shards: list[GgufShard]) -> dict[int, list[ExpertGeometry]]:
    """Per-layer expert tensors, with the stride and expert count read off the GGUF tables."""
    out: dict[int, list[ExpertGeometry]] = {}
    for shard in shards:
        for tensor in shard.tensors:
            if not tensor.name.endswith(EXPERT_SUFFIXES) or not tensor.dims:
                continue
            layer = int(tensor.name.split(".")[1])
            n_expert = tensor.dims[-1]
            if n_expert < 2 or tensor.size_bytes % n_expert:
                continue
            out.setdefault(layer, []).append(ExpertGeometry(
                layer=layer,
                name=tensor.name,
                ggml_type=tensor.ggml_type,
                n_expert=n_expert,
                expert_bytes=tensor.size_bytes // n_expert,
                tensor_bytes=tensor.size_bytes,
            ))
    return dict(sorted(out.items()))


def _weighted_pick(
    rng: random.Random,
    weights: list[float],
    n: int,
    chosen: set[int],
) -> tuple[int, ...]:
    """n distinct expert ids drawn by weight without replacement."""
    left = {i: w for i, w in enumerate(weights) if i not in chosen}
    out: list[int] = []
    for _ in range(min(n, len(left))):
        total = sum(left.values())
        if total <= 0:  # an all-zero profile falls back to uniform rather than looping
            left = dict.fromkeys(left, 1.0)
            total = float(len(left))
        target = rng.random() * total
        acc = 0.0
        for idx in sorted(left):
            acc += left[idx]
            if acc >= target:
                out.append(idx)
                chosen.add(idx)
                del left[idx]
                break
    return tuple(out)


def synthesize_trace(
    task: str,
    shards: list[GgufShard],
    *,
    tokens: int,
    model: str = "zipf",
    seed: int = 0,
    n_used: int | None = None,
) -> ExpertTrace:
    """A routing trace whose bytes are measured and whose expert choices are assumed.

    Use it when a capture is unavailable: it answers "what would a cache of size X do under
    routing that is uniform / skewed / task-local / temporally sticky", which bounds what leasing
    could be worth without claiming to know which of the four the real router is.
    """
    if model not in SYNTH_MODELS:
        raise ValueError(f"unknown routing model {model!r}, expected one of {SYNTH_MODELS}")
    stack = _expert_stack(shards)
    if not stack:
        raise ValueError("--synthesize needs a MoE profile: no stacked expert tensors were read")
    used = n_used if n_used else _expert_used_count(shards)
    if used <= 0:
        raise ValueError(
            "--synthesize needs <arch>.expert_used_count in the GGUF, or --synth-top-k given")

    rng = random.Random(f"{seed}:{task}:{model}")
    geometry = tuple(item for items in stack.values() for item in items)
    preferred: dict[int, set[int]] = {}
    weights: dict[int, list[float]] = {}
    for layer, items in stack.items():
        n_expert = items[0].n_expert
        preferred[layer] = set(rng.sample(range(n_expert), max(1, round(n_expert*_TASK_FRACTION))))
        weights[layer] = [1.0 / (i + 1)**_ZIPF_ALPHA for i in range(n_expert)]

    prev: dict[int, tuple[int, ...]] = {}
    records: list[RoutingRecord] = []
    for step in range(tokens):
        for layer, items in stack.items():
            n_expert = items[0].n_expert
            chosen: set[int] = set()
            if model == "uniform":
                layer_weights = [1.0] * n_expert
            elif model == "task_affine":
                inside = len(preferred[layer])
                outside = max(n_expert - inside, 1)
                layer_weights = [
                    _TASK_WEIGHT/inside if i in preferred[layer] else (1.0 - _TASK_WEIGHT)/outside
                    for i in range(n_expert)
                ]
            else:
                layer_weights = weights[layer]

            if model == "temporal":
                for idx in prev.get(layer, ()):
                    if len(chosen) >= max(1, round(used*_TEMPORAL_STICKY)):
                        break
                    chosen.add(idx)

            picks = tuple(sorted(chosen)) + _weighted_pick(
                rng, layer_weights, used - len(chosen), chosen)
            prev[layer] = picks
            records.append(RoutingRecord(
                step=step, layer=layer, n_tokens=1, n_used=len(picks), ids=picks))

    return ExpertTrace(
        task=f"synthetic:{model}:{task}",
        geometry=geometry,
        records=tuple(records),
        source=f"synthetic:{model}:{task}",
    )


# -------------------------------------------------------------------------------- output


def _mib(value: float | None) -> str:
    return "    n/a" if value is None else f"{value / MIB:8.2f}"


def _rate(value: float | None) -> str:
    return "    n/a" if value is None else f"{value:9.2f}"


def format_row(row: CacheStats) -> str:
    return (
        f"{row.task[:18]:18} {row.policy[:12]:12} {row.capacity_gib:5.2f} "
        f"{row.model_hit_rate * 100:8.2f}%{_mib(row.model_miss_bytes_per_token)}"
        f"{_mib(row.model_bytes_per_token)}{_rate(row.model_tokens_per_s_volume)}"
        f"{_rate(row.model_tokens_per_s_nvme)}"
    )


HEADER = (
    f"{'task':18} {'policy':12} {'GiB':>5} {'hit':>9} {'miss/tok':>9}"
    f"{'MiB/tok':>9}{'tok/s vol':>10}{'tok/s nv':>10}"
)


def _expert_used_count(shards: list[GgufShard]) -> int:
    for shard in shards:
        for key, value in shard.meta.items():
            if key.endswith("expert_used_count") and isinstance(value, int):
                return value
    return 0


def print_geometry(shards: list[GgufShard], layers: dict[int, LayerBytes]) -> None:
    used = _expert_used_count(shards)
    print("measured from the GGUF tensor tables (bytes, not predictions):\n")
    print(f"{'layer':>5} {'shard MiB':>10} {'routed MiB':>11} {'fixed MiB':>10} "
          f"{'expert B':>11} {'experts':>8} {'top-k MiB':>10}")
    for layer in sorted(layers):
        info = layers[layer]
        print(
            f"{layer:5d} {info.shard_bytes / MIB:10.1f} {info.routed_bytes / MIB:11.1f} "
            f"{info.fixed_bytes / MIB:10.1f} {info.expert_bytes:11,d} {info.n_expert:8d} "
            f"{info.expert_bytes * used / MIB:10.2f}"
        )
    total = sum(info.shard_bytes for info in layers.values())
    routed = sum(info.routed_bytes for info in layers.values())
    topk = sum(info.expert_bytes for info in layers.values()) * used
    print(f"\n  layer shards {total / MIB:,.0f} MiB, of which stacked experts "
          f"{routed / MIB:,.0f} MiB ({100 * routed / max(total, 1):.1f}%)")
    print(f"  top-{used} experts across all layers: {topk / MIB:,.2f} MiB per token "
          f"({100 * topk / max(total, 1):.2f}% of the streamed bytes)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trace", action="append", default=[], type=Path,
                        help="an LRET file from LLAMA_LITERESIDENT_EXPERT_TRACE; repeatable")
    parser.add_argument("--manifest", type=Path,
                        help="runtime shard manifest.json: adds the per-token bytes that no "
                             "expert cache can avoid, and checks the trace strides")
    parser.add_argument("--capacities", default="1,2,4,6,8",
                        help="cache sizes in GiB, comma separated")
    parser.add_argument("--policies", default="lru,lru_affinity",
                        help=f"comma separated subset of {', '.join(POLICIES)}")
    parser.add_argument("--shared-cache", action="store_true",
                        help="replay every trace against one resident set, i.e. one session")
    parser.add_argument("--hotset-warmup", type=float, default=HOTSET_WARMUP_FRACTION,
                        help="fraction of each trace the lru_hotset usage table learns from")
    parser.add_argument("--hotset-pin-fraction", type=float, default=HOTSET_PIN_FRACTION,
                        help="fraction of the byte budget lru_hotset keeps pinned against LRU")
    parser.add_argument("--lookahead", action="store_true",
                        help="also print how predictable the routing is to a router lookahead")
    parser.add_argument("--page-bytes", type=int, default=0,
                        help="round each lease up to this granularity; 0 means exact byte ranges")
    parser.add_argument("--extra-fixed-mib", type=float, default=0.0,
                        help="per-token bytes to add on top of the layer non-expert bytes")
    parser.add_argument("--volume-mib-s", type=float, default=DEFAULT_VOLUME_MIB_S)
    parser.add_argument("--nvme-mib-s", type=float, default=DEFAULT_NVME_MIB_S)
    parser.add_argument("--dump-geometry", action="store_true",
                        help="print the measured geometry from the manifest and exit")
    parser.add_argument("--synthesize", action="append", default=[], metavar="TASK:MODEL",
                        help="generate routing for TASK under MODEL instead of reading a capture; "
                             f"repeatable, models are {', '.join(SYNTH_MODELS)}")
    parser.add_argument("--synth-tokens", type=int, default=64,
                        help="tokens of routing each --synthesize trace carries")
    parser.add_argument("--synth-top-k", type=int,
                        help="override <arch>.expert_used_count when synthesizing")
    parser.add_argument("--synth-seed", type=int, default=0)
    parser.add_argument("--json", type=Path, help="write every row as JSON")
    parser.add_argument("--csv", type=Path, help="write every row as CSV")
    args = parser.parse_args(argv)

    shards: list[GgufShard] = []
    layers: dict[int, LayerBytes] = {}
    if args.manifest is not None:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        root = args.manifest.parent
        for entry in manifest["files"]:
            path = root / entry["path"]
            if path.is_file():
                shards.append(read_gguf_tensors(path))
        layers = gguf_layer_bytes(shards)
        if not layers:
            print(f"{args.manifest}: no stacked expert tensors, this profile is dense",
                  file=sys.stderr)

    if args.dump_geometry:
        if not layers:
            print("--dump-geometry needs a MoE profile given by --manifest", file=sys.stderr)
            return 2
        print_geometry(shards, layers)
        return 0

    traces: list[ExpertTrace] = []
    for path in args.trace:
        try:
            traces.append(read_trace(path))
        except (TraceFormatError, OSError) as exc:
            print(f"{path}: skipped, {exc}", file=sys.stderr)
    if args.synthesize:
        if not shards:
            parser.error("--synthesize needs --manifest: it models routing over measured bytes")
        for spec in args.synthesize:
            task, _, model = spec.partition(":")
            traces.append(synthesize_trace(
                task, shards, tokens=args.synth_tokens, model=model or "zipf",
                seed=args.synth_seed, n_used=args.synth_top_k))
    if not traces:
        parser.error("at least one --trace or --synthesize is required")
    for trace in traces:
        if not trace.records:
            print(
                f"{trace.source}: geometry for {len(trace.geometry)} tensors but no routing "
                "records, so the server saw no evaluated expert-selection node in this run",
                file=sys.stderr,
            )
    per_layer: dict[int, int] = {}
    for trace in traces:
        for layer, value in trace_layer_bytes(trace).items():
            per_layer.setdefault(layer, value)

    for problem in crosscheck_traces(traces, shards) if shards else []:
        print(f"cross-check: {problem}", file=sys.stderr)

    fixed = sum(info.fixed_bytes for info in layers.values()) + int(args.extra_fixed_mib * MIB)
    capacities = [float(part) * GIB for part in args.capacities.split(",") if part.strip()]
    policies = [part for part in args.policies.split(",") if part.strip()]

    rows = [
        row
        for policy in policies
        for capacity in capacities
        for row in simulate(
            traces, capacity_bytes=int(capacity), policy=policy,
            expert_bytes_per_layer=per_layer, fixed_bytes_per_token=fixed,
            page_bytes=args.page_bytes, shared_cache=args.shared_cache,
            volume_mib_s=args.volume_mib_s, nvme_mib_s=args.nvme_mib_s,
            hotset_warmup=args.hotset_warmup, hotset_pin_fraction=args.hotset_pin_fraction,
        )
    ]

    if args.lookahead:
        print_lookahead([lookahead_stats(trace) for trace in traces])

    print()
    print("MODEL OUTPUT, NOT MEASUREMENTS. The tok/s columns divide a measured byte path")
    print(f"(volume {args.volume_mib_s} MiB/s, device {args.nvme_mib_s} MiB/s) by the modelled")
    print("bytes per token. Compute time, TLB and page-cache behaviour are absent, so each")
    print("tok/s figure is a ceiling, and capacity 0 is not a substitute for a run.")
    if args.synthesize:
        print("\nRouting for the synthetic:* rows was generated, not traced: the hit rates are")
        print(f"properties of the models {SYNTH_MODELS}, not of these routers.")
    print()
    print(HEADER)
    print("-" * len(HEADER))
    for row in rows:
        print(format_row(row))

    if layers:
        whole = streaming_bytes_per_token(layers)
        routed = sum(info.routed_bytes for info in layers.values())
        unavoidable = sum(info.fixed_bytes for info in layers.values())
        print(f"\nwhole-layer streaming reads {whole / MIB:,.0f} MiB of shard bytes per token")
        print(f"  expert stacks are {routed / MIB:,.0f} MiB of that "
              f"({100 * routed / max(whole, 1):.1f}%), the most a perfect expert cache can save")
        print(f"  {unavoidable / MIB:,.0f} MiB/token cannot be leased away, so the smallest window "
              f"leasing can offer is {unavoidable / MIB:,.0f} MiB plus the cache size above")

    if args.json is not None:
        args.json.write_text(json.dumps([row.as_row() for row in rows], indent=2),
                             encoding="utf-8")
    if args.csv is not None:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].as_row()))
            writer.writeheader()
            writer.writerows(row.as_row() for row in rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
