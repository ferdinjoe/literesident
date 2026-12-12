# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Window and page-residency checks applied to a native layer-shard load.

Two measured facts shape this module. A shard is a whole transformer layer, so an MoE model
reads only a few percent of each shard per token but still has to have the whole shard mapped
inside the bounded window: shrinking the gpt-oss window from 11,264 MiB to 6,144 MiB against a
10,934 MiB stream dropped decode from 14.40 to 1.89 tokens/s while the peak working set stayed
at 19.07 GB (docs/model_sharding.md). Separately, when the stream plus the free-RAM reserve
does not fit in the page cache, the bytes have to come off a 40.7 MiB/s volume mid-decode, which
is the same collapse reached from the other side.

The first case is refused before the server is spawned, because waiting nine minutes to load a
model that then decodes at 1.89 tokens/s is worse than an immediate error. The second is only
reported: it depends on RAM that changes while the service runs, and refusing on it would undo
the RAM guard's own admission instead of supplementing it.
"""

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

MIB = 1024 * 1024

#: Reading past this much GGUF metadata is treated as a broken file rather than a big model.
#: The cores measured on 2026-12-08 hold their metadata in the first few kilobytes and the whole
#: header read (metadata and tensor info) took 0.17-1.84 s on a cold volume.
MAX_METADATA_BYTES = 64 * MIB

#: GGUF metadata value types that occupy a fixed number of bytes, as ``type code -> (fmt, size)``.
_FIXED_VALUE_TYPES: dict[int, tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7:("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}

_STRING_TYPE = 8
_ARRAY_TYPE = 9


@dataclass(frozen=True)
class ExpertMetadata:
    """What the artifact itself says about routed experts.

    ``readable`` is what the admission rule depends on: an unreadable core must never be
    refused, because a false "MoE" would block a model that runs fine. Unreadable therefore
    means the MoE half of the rule is skipped and the status says so.
    """

    readable: bool
    expert_count: int | None = None
    expert_used_count: int | None = None
    error: str | None = None

    @property
    def moe(self) -> bool:
        return self.readable and (self.expert_count or 0) > 1


class _TruncatedGguf(ValueError):
    """Raised internally when the header cannot be walked within the read limit."""


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def read_gguf_experts(
    path: Path, architecture: str | None = None, *, limit_bytes: int = MAX_METADATA_BYTES
) -> ExpertMetadata:
    """Read ``<arch>.expert_count`` out of a GGUF core without parsing its tensors.

    Only the metadata section is walked, and the reader stops there, so a core whose tensor
    information is missing or padded differently still answers the one question the admission
    rule asks. Nothing here raises: a header this code cannot walk reports ``readable=False`` and
    the reason, because the caller is a model load that must not fail because of a check.
    """
    counts: dict[str, int] = {}
    used: dict[str, int] = {}
    try:
        file_size = path.stat().st_size
        with path.open("rb") as stream:
            consumed = [0]

            def take(size: int, label: str) -> bytes:
                if size < 0 or consumed[0] + size > file_size or consumed[0] + size > limit_bytes:
                    raise _TruncatedGguf(f"truncated GGUF {label}")
                raw = stream.read(size)
                if len(raw) != size:
                    raise _TruncatedGguf(f"short GGUF {label}")
                consumed[0] += size
                return raw

            def number(fmt: str, size: int, label: str) -> int:
                return struct.unpack(fmt, take(size, label))[0]

            def string(label: str) -> str:
                length = number("<Q", 8, f"{label} length")
                return take(length, label).decode("utf-8", errors="replace")

            def value(value_type: int, label: str) -> Any:
                if value_type in _FIXED_VALUE_TYPES:
                    fmt, size = _FIXED_VALUE_TYPES[value_type]
                    return number(fmt, size, label)
                if value_type == _STRING_TYPE:
                    return string(label)
                if value_type == _ARRAY_TYPE:
                    element_type = number("<I", 4, "array element type")
                    count = number("<Q", 8, "array count")
                    if element_type not in _FIXED_VALUE_TYPES and element_type not in (
                        _STRING_TYPE,
                        _ARRAY_TYPE,
                    ):
                        raise _TruncatedGguf(f"unsupported GGUF array element {element_type}")
                    fixed = _FIXED_VALUE_TYPES.get(element_type, (None, 0))[1]
                    minimum = 8 if element_type in (_STRING_TYPE, _ARRAY_TYPE) else fixed
                    if minimum and count > (limit_bytes - consumed[0]) // minimum:
                        raise _TruncatedGguf("truncated GGUF metadata array")
                    # Walk every element even when its value is irrelevant: the vocabulary array
                    # alone is ~3 MB, and stopping early would misalign the keys after it.
                    for _ in range(count):
                        value(element_type, label)
                    return None
                raise _TruncatedGguf(f"unsupported GGUF metadata type {value_type}")

            if take(4, "magic") != b"GGUF":
                return ExpertMetadata(readable=False, error="core is not a GGUF file")
            version = number("<I", 4, "version")
            if version not in (2, 3):
                return ExpertMetadata(readable=False, error=f"unsupported GGUF version {version}")
            number("<Q", 8, "tensor count")
            metadata_count = number("<Q", 8, "metadata count")
            if metadata_count > (min(file_size, limit_bytes) - consumed[0]) // 12:
                return ExpertMetadata(readable=False, error="implausible GGUF metadata count")
            for _ in range(metadata_count):
                key = string("metadata key")
                parsed = value(number("<I", 4, "metadata type"), key)
                if key.endswith(".expert_count"):
                    expert = _int_or_none(parsed)
                    if expert is not None:
                        counts[key] = expert
                elif key.endswith(".expert_used_count"):
                    expert = _int_or_none(parsed)
                    if expert is not None:
                        used[key] = expert
    except OSError as exc:
        return ExpertMetadata(readable=False, error=f"{type(exc).__name__}: {exc}")
    except _TruncatedGguf as exc:
        return ExpertMetadata(readable=False, error=str(exc))

    wanted = f"{architecture}.expert_count" if architecture else None
    expert_count = counts.get(wanted) if wanted else None
    if expert_count is None and len(counts) == 1:
        expert_count = next(iter(counts.values()))
    used_key = f"{architecture}.expert_used_count" if architecture else None
    used_count = used.get(used_key) if used_key else None
    if used_count is None and len(used) == 1:
        used_count = next(iter(used.values()))
    return ExpertMetadata(
        readable=True, expert_count=expert_count, expert_used_count=used_count
    )


@dataclass(frozen=True)
class WindowAdmission:
    """The verdict, plus every number that produced it."""

    state: Literal["ok", "degraded", "refused"]
    profile_kind: Literal["moe", "dense", "unknown"]
    window_bytes: int
    stream_bytes: int
    free_ram_bytes: int
    reserve_bytes: int
    expert_count: int | None
    expert_used_count: int | None
    reason: str
    metadata_error: str | None = None
    enforce_moe_window: bool = True

    @property
    def refused(self) -> bool:
        return self.state == "refused"

    @property
    def shortfall_bytes(self) -> int:
        if self.profile_kind != "moe" or not self.enforce_moe_window:
            return 0
        return max(0, self.stream_bytes - self.window_bytes)

    @property
    def over_commit_bytes(self) -> int:
        return max(0, self.stream_bytes + self.reserve_bytes - self.free_ram_bytes)

    @property
    def label(self) -> str:
        if self.state == "refused":
            return (
                f"window {mib_text(self.window_bytes)} below "
                f"{mib_text(self.stream_bytes)} MoE stream"
            )
        if self.state == "degraded":
            return (
                f"stream {mib_text(self.stream_bytes)} + reserve {mib_text(self.reserve_bytes)} "
                f"above {mib_text(self.free_ram_bytes)} free"
            )
        if self.metadata_error:
            return "MoE window rule not evaluated: expert metadata unreadable"
        return ""

    @property
    def refusal(self) -> str:
        """The text a chat request sees when the load is refused."""
        return (
            f"{self.reason}. Raise shard_window_mib to at least "
            f"{(self.stream_bytes + MIB - 1) // MIB:,} MiB, or set "
            "backends.llama_cpp_sharded.admission.refuse_moe_under_window to false to load it "
            "anyway. See docs/model_sharding.md for the measured collapse this rule prevents."
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "profile_kind": self.profile_kind,
            "window_bytes": self.window_bytes,
            "stream_bytes": self.stream_bytes,
            "free_ram_bytes": self.free_ram_bytes,
            "reserve_bytes": self.reserve_bytes,
            "expert_count": self.expert_count,
            "expert_used_count": self.expert_used_count,
            "shortfall_bytes": self.shortfall_bytes,
            "over_commit_bytes": self.over_commit_bytes,
            "reason": self.reason,
            "label": self.label,
            "metadata_error": self.metadata_error,
        }


def mib_text(value: int) -> str:
    return f"{value / MIB:,.0f} MiB"


def evaluate_window_admission(
    *,
    window_bytes: int,
    stream_bytes: int,
    metadata: ExpertMetadata,
    free_ram_bytes: int,
    reserve_bytes: int,
    enforce_moe_window: bool = True,
    check_page_residency: bool = True,
) -> WindowAdmission:
    """Decide whether this window can stream this manifest, and say what it based the call on."""
    if not metadata.readable:
        kind: Literal["moe", "dense", "unknown"] = "unknown"
    elif metadata.moe:
        kind = "moe"
    else:
        kind = "dense"

    common: dict[str, Any] = {
        "window_bytes": window_bytes,
        "stream_bytes": stream_bytes,
        "free_ram_bytes": free_ram_bytes,
        "reserve_bytes": reserve_bytes,
        "expert_count": metadata.expert_count,
        "expert_used_count": metadata.expert_used_count,
        "metadata_error": metadata.error,
        "enforce_moe_window": enforce_moe_window,
    }

    if kind == "moe" and enforce_moe_window and window_bytes < stream_bytes:
        return WindowAdmission(
            state="refused",
            profile_kind=kind,
            reason=(
                f"a {mib_text(window_bytes)} mmap window cannot stream the "
                f"{mib_text(stream_bytes)} of layer shards this {metadata.expert_count}-expert "
                f"model reads through (short by {mib_text(stream_bytes - window_bytes)}); the "
                "gpt-oss window experiment measured 1.89 tokens/s below the stream against "
                "14.40 tokens/s with the window at or above it"
            ),
            **common,
        )

    if check_page_residency and stream_bytes + reserve_bytes > free_ram_bytes:
        return WindowAdmission(
            state="degraded",
            profile_kind=kind,
            reason=(
                f"{mib_text(stream_bytes)} of stream shards plus the {mib_text(reserve_bytes)} "
                f"free-RAM reserve needs {mib_text(stream_bytes + reserve_bytes)} but only "
                f"{mib_text(free_ram_bytes)} is free, so shard pages will be re-read from disk "
                "during decode"
            ),
            **common,
        )

    reason = ""
    if not metadata.readable:
        reason = (
            f"expert metadata could not be read from the core ({metadata.error}), so the MoE "
            "window rule was skipped"
        )
    return WindowAdmission(state="ok", profile_kind=kind, reason=reason, **common)


def stream_bytes_of(manifest_files: Any) -> int:
    """Total bytes the runtime streams, as recorded in the manifest (no disk reads)."""
    return sum(
        int(item.size_bytes) for item in manifest_files if getattr(item, "streamable", False)
    )


__all__ = [
    "MAX_METADATA_BYTES",
    "ExpertMetadata",
    "WindowAdmission",
    "evaluate_window_admission",
    "mib_text",
    "read_gguf_experts",
    "stream_bytes_of",
]
