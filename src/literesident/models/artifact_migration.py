# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Verified, resumable migration of native runtime-shard artifacts between roots.

The artifact set is 109.02 GiB across 15 profiles on a volume measured at 40.7 MiB/s, so a full move
is long enough to be interrupted. This module is deliberately incapable of destroying anything: a
source file is only ever opened for reading, configuration is never written, and a destination
file is renamed into place only after its SHA-256 matches the manifest. Planning copies nothing.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from literesident.models.sharded_llama_cpp import RuntimeShardManifest

MANIFEST_NAME = "manifest.json"
PART_SUFFIX = ".part"
KILOBYTE = 1024
BYTES_PER_MIB = 1024 * 1024
BYTES_PER_GIB = 1024**3

#: Sequential reads of the volume holding ``data/runtime_shards`` measured 40.7 MiB/s on
#: 2026-12-07 (docs/model_sharding.md) against 4,586.7 MiB/s for this machine's NVMe volume. The
#: destination write rate has never been measured, so this only ever turns bytes into an ETA.
MEASURED_SOURCE_MIB_PER_S = 40.7
DEFAULT_CHUNK_MIB = 8
DEFAULT_KEEP_FREE_GIB = 2.0

ROLE_MANIFEST = "manifest"
ROLE_CORE = "core"
ROLE_SHARD = "shard"
ROLE_TEMPLATE = "template"

#: What the destination already holds for one file, before any copy is attempted.
STATE_ABSENT = "absent"
STATE_RESUMABLE = "resumable"
STATE_SIZE_OK = "size_ok"
STATE_SIZE_MISMATCH = "size_mismatch"
STATE_PART_TOO_LARGE = "part_too_large"

#: How one file ended.
OUTCOME_COPIED = "copied"
OUTCOME_SKIPPED = "skipped"
OUTCOME_FAILED = "failed"
OUTCOME_REFUSED = "refused"


class MigrationError(RuntimeError):
    """The migration cannot be started safely, so nothing was copied."""


def _part_path(dest_path: Path) -> Path:
    return Path(f"{dest_path}{PART_SUFFIX}")


@dataclass(frozen=True)
class MigrationFile:
    """One artifact file, its manifest-declared identity, and what the destination holds."""

    profile: str
    relative_path: str
    role: str
    size_bytes: int
    sha256: str | None
    source_path: Path
    dest_path: Path
    part_path: Path
    state: str
    bytes_present: int
    source_bytes: int | None

    @property
    def bytes_to_copy(self) -> int:
        if self.state == STATE_SIZE_OK:
            return 0
        if self.state == STATE_RESUMABLE:
            return max(0, self.size_bytes - self.bytes_present)
        return self.size_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "path": self.relative_path,
            "role": self.role,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "state": self.state,
            "bytes_present": self.bytes_present,
            "bytes_to_copy": self.bytes_to_copy,
            "source_missing": self.source_bytes is None,
        }


@dataclass(frozen=True)
class ProfilePlan:
    profile: str
    source_dir: Path
    dest_dir: Path
    model: str
    architecture: str
    files: tuple[MigrationFile, ...]
    unexpected: tuple[str, ...]

    @property
    def total_bytes(self) -> int:
        return sum(item.size_bytes for item in self.files)

    @property
    def pending_bytes(self) -> int:
        return sum(item.bytes_to_copy for item in self.files)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "source_dir": str(self.source_dir),
            "dest_dir": str(self.dest_dir),
            "model": self.model,
            "architecture": self.architecture,
            "file_count": len(self.files),
            "total_bytes": self.total_bytes,
            "pending_bytes": self.pending_bytes,
            "unexpected_files": list(self.unexpected),
            "files": [item.to_dict() for item in self.files],
        }


@dataclass(frozen=True)
class MigrationPlan:
    source_root: Path
    dest_root: Path
    profiles: tuple[ProfilePlan, ...]
    free_bytes: int
    keep_free_bytes: int

    @property
    def total_bytes(self) -> int:
        return sum(item.total_bytes for item in self.profiles)

    @property
    def pending_bytes(self) -> int:
        return sum(item.pending_bytes for item in self.profiles)

    @property
    def missing_source(self) -> tuple[str, ...]:
        return tuple(
            f"{item.profile}/{item.relative_path}"
            for profile in self.profiles
            for item in profile.files
            if item.source_bytes is None
        )

    @property
    def conflicts(self) -> tuple[str, ...]:
        return tuple(
            f"{item.profile}/{item.relative_path}"
            for profile in self.profiles
            for item in profile.files
            if item.state in (STATE_SIZE_MISMATCH, STATE_PART_TOO_LARGE)
        )

    @property
    def usable_free_bytes(self) -> int:
        return max(0, self.free_bytes - self.keep_free_bytes)

    @property
    def has_space(self) -> bool:
        return self.pending_bytes <= self.usable_free_bytes

    def estimate_seconds(self, mib_per_s: float) -> float | None:
        if mib_per_s <= 0 or self.pending_bytes <= 0:
            return None
        return self.pending_bytes / BYTES_PER_MIB / mib_per_s

    def to_dict(self, *, mib_per_s: float = MEASURED_SOURCE_MIB_PER_S) -> dict[str, Any]:
        estimate = self.estimate_seconds(mib_per_s)
        return {
            "source_root": str(self.source_root),
            "dest_root": str(self.dest_root),
            "profiles": [item.to_dict() for item in self.profiles],
            "profile_count": len(self.profiles),
            "total_bytes": self.total_bytes,
            "pending_bytes": self.pending_bytes,
            "free_bytes": self.free_bytes,
            "keep_free_bytes": self.keep_free_bytes,
            "has_space": self.has_space,
            "estimate_mib_per_s": mib_per_s,
            "estimate_is_model": True,
            "estimate_seconds": None if estimate is None else round(estimate, 1),
            "missing_source_files": list(self.missing_source),
            "conflicts": list(self.conflicts),
        }


def list_profiles(source_root: Path) -> list[str]:
    """Profile directory names that actually carry a runtime shard manifest."""
    root = Path(source_root)
    if not root.is_dir():
        return []
    return sorted(
        child.name
        for child in root.iterdir()
        if child.is_dir() and (child / MANIFEST_NAME).is_file()
    )


def read_manifest(profile_dir: Path) -> RuntimeShardManifest:
    """Parse and validate one profile's manifest, refusing anything the runtime would reject."""
    manifest_file = Path(profile_dir) / MANIFEST_NAME
    if not manifest_file.is_file():
        raise MigrationError(f"no {MANIFEST_NAME} in {profile_dir}")
    try:
        raw = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise MigrationError(f"cannot read {manifest_file}: {exc}") from exc
    try:
        return RuntimeShardManifest.model_validate(raw)
    except ValueError as exc:
        raise MigrationError(f"invalid runtime shard manifest {manifest_file}: {exc}") from exc


def _manifest_entries(
    manifest: RuntimeShardManifest,
) -> list[tuple[str, str, int | None, str | None]]:
    entries: list[tuple[str, str, int | None, str | None]] = []
    for item in manifest.files:
        role = ROLE_CORE if item.path == manifest.core else ROLE_SHARD
        entries.append((item.path, role, item.size_bytes, item.sha256))
    if manifest.chat_template_file:
        entries.append(
            (manifest.chat_template_file, ROLE_TEMPLATE, None, manifest.chat_template_sha256)
        )
    return entries


def _destination_state(dest_path: Path, part_path: Path, expected_bytes: int) -> tuple[str, int]:
    if dest_path.is_file():
        present = dest_path.stat().st_size
        if present == expected_bytes:
            return STATE_SIZE_OK, present
        return STATE_SIZE_MISMATCH, present
    if part_path.is_file():
        present = part_path.stat().st_size
        if present >= expected_bytes:
            return STATE_PART_TOO_LARGE, present
        return STATE_RESUMABLE, present
    return STATE_ABSENT, 0


def plan_profile(
    source_root: Path,
    dest_root: Path,
    profile: str,
    *,
    hash_existing: bool = False,
) -> ProfilePlan:
    """Describe what migrating one profile would do. Writes nothing."""
    source_dir = Path(source_root) / profile
    dest_dir = Path(dest_root) / profile
    if not source_dir.is_dir():
        available = ", ".join(list_profiles(source_root)) or "none"
        raise MigrationError(
            f"profile {profile!r} is not under {source_root} (available: {available})"
        )
    manifest = read_manifest(source_dir)

    files: list[MigrationFile] = []
    named: list[str] = []
    for relative, role, declared, digest in _manifest_entries(manifest):
        source_path = source_dir / relative
        source_bytes = source_path.stat().st_size if source_path.is_file() else None
        size_bytes = declared if declared is not None else (source_bytes or 0)
        dest_path = dest_dir / relative
        part_path = _part_path(dest_path)
        state, present = _destination_state(dest_path, part_path, size_bytes)
        if hash_existing and state == STATE_SIZE_OK and digest is not None:
            if _hash_file(dest_path) != digest:
                state = STATE_SIZE_MISMATCH
        files.append(
            MigrationFile(
                profile=profile,
                relative_path=relative,
                role=role,
                size_bytes=size_bytes,
                sha256=digest,
                source_path=source_path,
                dest_path=dest_path,
                part_path=part_path,
                state=state,
                bytes_present=present,
                source_bytes=source_bytes,
            )
        )
        named.append(relative)

    # The manifest itself is restaged on every run. It is the marker that makes a directory look
    # complete to the runtime, so it must always be the last thing to land and never be trusted
    # from an earlier, possibly interrupted pass.
    manifest_source = source_dir / MANIFEST_NAME
    manifest_size = manifest_source.stat().st_size
    manifest_part = _part_path(dest_dir / MANIFEST_NAME)
    files.append(
        MigrationFile(
            profile=profile,
            relative_path=MANIFEST_NAME,
            role=ROLE_MANIFEST,
            size_bytes=manifest_size,
            sha256=None,
            source_path=manifest_source,
            dest_path=dest_dir / MANIFEST_NAME,
            part_path=manifest_part,
            state=STATE_ABSENT,
            bytes_present=0,
            source_bytes=manifest_size,
        )
    )
    named.append(MANIFEST_NAME)

    unexpected = tuple(
        sorted(
            child.relative_to(source_dir).as_posix()
            for child in source_dir.rglob("*")
            if child.is_file() and child.relative_to(source_dir).as_posix() not in named
        )
    )
    return ProfilePlan(
        profile=profile,
        source_dir=source_dir,
        dest_dir=dest_dir,
        model=manifest.model,
        architecture=manifest.architecture,
        files=tuple(files),
        unexpected=unexpected,
    )


def plan_migration(
    source_root: Path,
    dest_root: Path,
    profiles: Sequence[str],
    *,
    keep_free_bytes: int = int(DEFAULT_KEEP_FREE_GIB * BYTES_PER_GIB),
    hash_existing: bool = False,
) -> MigrationPlan:
    if not profiles:
        raise MigrationError("at least one profile is required")
    source_root = Path(source_root)
    dest_root = Path(dest_root)
    if not source_root.is_dir():
        raise MigrationError(f"source root does not exist: {source_root}")
    if _same_volume_path(source_root, dest_root):
        raise MigrationError(f"destination would overwrite the source: {dest_root}")
    return MigrationPlan(
        source_root=source_root,
        dest_root=dest_root,
        profiles=tuple(
            plan_profile(source_root, dest_root, profile, hash_existing=hash_existing)
            for profile in profiles
        ),
        free_bytes=disk_free_bytes(dest_root),
        keep_free_bytes=keep_free_bytes,
    )


def _same_volume_path(source_root: Path, dest_root: Path) -> bool:
    """True when the destination is the source, or lives inside it, so a copy would eat itself."""
    source = source_root.resolve()
    dest = dest_root.resolve()
    return source == dest or dest == source_root or source in dest.parents


def disk_free_bytes(path: Path) -> int:
    """Free bytes on the volume for ``path``, even when that root does not exist yet."""
    probe = Path(path)
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free
    except OSError as exc:
        raise MigrationError(f"destination volume {probe} cannot be queried: {exc}") from exc


def sha256_of(path: Path, *, chunk_bytes: int = DEFAULT_CHUNK_MIB * BYTES_PER_MIB) -> str:
    return _hash_file(path, chunk_bytes=chunk_bytes)


def _hash_file(path: Path, *, chunk_bytes: int = DEFAULT_CHUNK_MIB * BYTES_PER_MIB) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class FileResult:
    profile: str
    relative_path: str
    role: str
    outcome: str
    bytes_written: int
    sha256: str | None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "path": self.relative_path,
            "role": self.role,
            "outcome": self.outcome,
            "bytes_written": self.bytes_written,
            "sha256": self.sha256,
            "error": self.error,
        }


@dataclass(frozen=True)
class MigrationResult:
    plan: MigrationPlan
    files: tuple[FileResult, ...]
    io_priority: dict[str, Any]
    seconds: float

    @property
    def bytes_copied(self) -> int:
        return sum(item.bytes_written for item in self.files if item.outcome == OUTCOME_COPIED)

    @property
    def failures(self) -> tuple[FileResult, ...]:
        return tuple(
            item for item in self.files if item.outcome in (OUTCOME_FAILED, OUTCOME_REFUSED)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": "apply",
            "plan": self.plan.to_dict(),
            "io_priority": self.io_priority,
            "seconds": round(self.seconds, 3),
            "bytes_copied": self.bytes_copied,
            "files": [item.to_dict() for item in self.files],
            "failures": [item.to_dict() for item in self.failures],
            "source_deleted": False,
            "config_modified": False,
        }


def preflight(plan: MigrationPlan, *, overwrite: bool = False) -> None:
    """Refuse a copy that cannot finish safely. Runs before the first write."""
    if plan.missing_source:
        shown = ", ".join(plan.missing_source[:5])
        more = " ..." if len(plan.missing_source) > 5 else ""
        raise MigrationError(f"source artifacts are missing: {shown}{more}")
    if plan.conflicts and not overwrite:
        shown = ", ".join(plan.conflicts[:5])
        more = " ..." if len(plan.conflicts) > 5 else ""
        raise MigrationError(
            f"destination files disagree with the manifest: {shown}{more}; "
            "re-run with --overwrite to replace them"
        )
    if not plan.has_space:
        raise MigrationError(
            f"destination volume has {plan.free_bytes / BYTES_PER_GIB:.2f} GiB free, but "
            f"{plan.pending_bytes / BYTES_PER_GIB:.2f} GiB still needs copying while keeping "
            f"{plan.keep_free_bytes / BYTES_PER_GIB:.2f} GiB free"
        )


def execute_migration(
    plan: MigrationPlan,
    *,
    overwrite: bool = False,
    chunk_mib: int = DEFAULT_CHUNK_MIB,
    low_io_priority: bool = True,
    clock: Callable[[], float] = time.monotonic,
    on_progress: Callable[[FileResult], None] | None = None,
) -> MigrationResult:
    """Copy, verify and atomically rename every outstanding file, manifest last."""
    preflight(plan, overwrite=overwrite)
    chunk_bytes = max(1, chunk_mib) * BYTES_PER_MIB
    priority = (
        set_low_io_priority() if low_io_priority else {"supported": False, "requested": False}
    )
    started = clock()
    results: list[FileResult] = []
    try:
        for profile in plan.profiles:
            failed = False
            for item in profile.files:
                if item.role == ROLE_MANIFEST:
                    continue
                result = _copy_one(item, chunk_bytes=chunk_bytes, overwrite=overwrite)
                results.append(result)
                failed = failed or result.outcome in (OUTCOME_FAILED, OUTCOME_REFUSED)
                if on_progress is not None:
                    on_progress(result)
            # The manifest is what makes a directory adoptable by the runtime, so it lands last and
            # only once every other file verified: an interrupted profile stays invisible, not
            # half-present.
            if failed:
                continue
            manifest = next(f for f in profile.files if f.role == ROLE_MANIFEST)
            result = _copy_one(manifest, chunk_bytes=chunk_bytes, overwrite=True)
            results.append(result)
            if on_progress is not None:
                on_progress(result)
    finally:
        restore_io_priority(priority)
    return MigrationResult(
        plan=plan, files=tuple(results), io_priority=priority, seconds=clock() - started
    )


def _record(
    item: MigrationFile, outcome: str, written: int, digest: str | None, error: str | None
) -> FileResult:
    return FileResult(
        profile=item.profile,
        relative_path=item.relative_path,
        role=item.role,
        outcome=outcome,
        bytes_written=written,
        sha256=digest,
        error=error,
    )


def _copy_one(item: MigrationFile, *, chunk_bytes: int, overwrite: bool) -> FileResult:
    if item.source_bytes is None:
        return _record(item, OUTCOME_FAILED, 0, None, f"source file is missing: {item.source_path}")

    if item.role != ROLE_MANIFEST and item.state == STATE_SIZE_OK:
        digest = _hash_file(item.dest_path, chunk_bytes=chunk_bytes)
        if item.sha256 is None or digest == item.sha256:
            return _record(item, OUTCOME_SKIPPED, item.size_bytes, digest, None)
        if not overwrite:
            return _record(
                item,
                OUTCOME_REFUSED,
                0,
                digest,
                f"destination hash {digest} does not match manifest {item.sha256}",
            )

    if item.state == STATE_PART_TOO_LARGE and not overwrite:
        return _record(
            item,
            OUTCOME_REFUSED,
            0,
            None,
            f"partial file is at least as large as the manifest size: {item.part_path}",
        )

    try:
        digest, written = _stream_copy(item, chunk_bytes=chunk_bytes)
    except OSError as exc:
        return _record(item, OUTCOME_FAILED, 0, None, f"{type(exc).__name__}: {exc}")

    if item.sha256 is not None and digest != item.sha256:
        # A failed .part is discarded so the next run restarts that file cleanly instead of
        # resuming from bytes that are already known to be wrong. Nothing outside .part is touched.
        _discard_part(item.part_path)
        return _record(
            item,
            OUTCOME_FAILED,
            written,
            digest,
            f"hash mismatch: destination has {digest}, manifest wants {item.sha256}",
        )

    try:
        os.replace(item.part_path, item.dest_path)
    except OSError as exc:
        return _record(item, OUTCOME_FAILED, written, digest, f"rename failed: {exc}")
    return _record(item, OUTCOME_COPIED, written, digest, None)


def _stream_copy(item: MigrationFile, *, chunk_bytes: int) -> tuple[str, int]:
    """Write into the ``.part`` file, appending to one left by an interrupted run."""
    item.part_path.parent.mkdir(parents=True, exist_ok=True)
    resume_at = 0
    if item.role != ROLE_MANIFEST and item.part_path.is_file():
        resume_at = min(item.part_path.stat().st_size, item.size_bytes)
    elif item.part_path.is_file():
        _discard_part(item.part_path)

    with item.source_path.open("rb") as source:
        source.seek(resume_at)
        with item.part_path.open("ab" if resume_at else "wb") as target:
            written = resume_at
            while chunk := source.read(chunk_bytes):
                target.write(chunk)
                written += len(chunk)

    # The whole .part file is hashed, not only the bytes written by this pass, so a resume that
    # restarts mid-file still gets every byte verified against the manifest.
    return _hash_file(item.part_path, chunk_bytes=chunk_bytes), written


def _discard_part(part_path: Path) -> None:
    try:
        part_path.unlink()
    except OSError:
        pass


# kernel32 THREAD_INFO_CLASS.ThreadIoPriority and IO_PRIORITY_VALUES, both proven on the owner's
# host by reading the value back. Class 8 and value 0 (IO_PRIORITY_VERY_LOW) are rejected with
# ERROR_INVALID_PARAMETER (87).
_THREAD_IO_PRIORITY_CLASS = 1
_IO_PRIORITY_LOW = 1
_IO_PRIORITY_NORMAL = 2


def _kernel32() -> ctypes.WinDLL | None:
    if os.name != "nt":
        return None
    try:
        return ctypes.WinDLL("kernel32", use_last_error=True)
    except OSError:
        return None


def _thread_io_call(api: str, value: int | None) -> tuple[bool, int | None, int]:
    kernel32 = _kernel32()
    if kernel32 is None:
        return False, None, 0
    fn = getattr(kernel32, api, None)
    if fn is None:
        return False, None, 0
    buffer = ctypes.c_long(-1 if value is None else value)
    fn.restype = ctypes.c_int
    fn.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong]
    ctypes.set_last_error(0)
    handle = ctypes.c_void_p(-2)
    ok = bool(fn(handle, _THREAD_IO_PRIORITY_CLASS, ctypes.byref(buffer), ctypes.sizeof(buffer)))
    return ok, (buffer.value if ok else None), ctypes.get_last_error()


def set_low_io_priority() -> dict[str, Any]:
    """Ask Windows to keep this thread's disk reads behind everything else, then read it back."""
    if _kernel32() is None:
        return {"supported": False, "reason": "not running on Windows"}
    set_ok, _, set_error = _thread_io_call("SetThreadInformation", _IO_PRIORITY_LOW)
    read_ok, value, read_error = _thread_io_call("GetThreadInformation", None)
    return {
        "supported": bool(set_ok and read_ok and value == _IO_PRIORITY_LOW),
        "requested": "low",
        "set_ok": set_ok,
        "set_error": set_error,
        "read_back": value if read_ok else None,
        "read_error": read_error,
        "note": "thread-scoped: it applies to this thread for the life of the process",
    }


def restore_io_priority(status: dict[str, Any]) -> None:
    if status.get("set_ok"):
        _thread_io_call("SetThreadInformation", _IO_PRIORITY_NORMAL)


def format_gib(value: int) -> str:
    return f"{value / BYTES_PER_GIB:.2f} GiB"


def format_size(value: int) -> str:
    """GiB for real artifact sets, smaller units so a test fixture still reads as a number."""
    if value >= BYTES_PER_GIB:
        return format_gib(value)
    if value >= BYTES_PER_MIB:
        return f"{value / BYTES_PER_MIB:.2f} MiB"
    return f"{value / KILOBYTE:.1f} KiB"


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "not applicable"
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours} h {minutes:02d} min"
    return f"{minutes} min {secs:02d} s"


def plan_lines(plan: MigrationPlan, *, mib_per_s: float = MEASURED_SOURCE_MIB_PER_S) -> list[str]:
    """Human-readable dry-run report: files, sizes, free space, and an estimate labelled as one."""
    lines: list[str] = [
        f"source root: {plan.source_root}",
        f"destination root: {plan.dest_root}",
        f"profiles: {', '.join(item.profile for item in plan.profiles)}",
        "",
    ]
    for profile in plan.profiles:
        lines.append(
            f"profile {profile.profile} ({profile.model}, {profile.architecture}): "
            f"{len(profile.files)} files, {format_size(profile.total_bytes)} total, "
            f"{format_size(profile.pending_bytes)} still to copy"
        )
        for item in profile.files:
            lines.append(
                f"  {item.state:<14} {item.role:<8} {item.relative_path} "
                f"{item.size_bytes:>15,} B"
                + (f" -> {item.bytes_to_copy:,} B" if item.bytes_to_copy else "")
            )
        if profile.unexpected:
            lines.append(
                f"  not listed in the manifest, will not be copied: {', '.join(profile.unexpected)}"
            )
        lines.append("")
    estimate = plan.estimate_seconds(mib_per_s)
    lines += [
        f"total artifact bytes: {plan.total_bytes:,} B ({format_size(plan.total_bytes)})",
        f"bytes still to copy: {plan.pending_bytes:,} B ({format_size(plan.pending_bytes)})",
        f"free space at destination: {plan.free_bytes:,} B ({format_size(plan.free_bytes)})",
        f"reserve kept free: {plan.keep_free_bytes:,} B ({format_size(plan.keep_free_bytes)})",
        f"space check: {'ok' if plan.has_space else 'REFUSED - not enough free space'}",
        f"estimated copy time: {format_duration(estimate)} "
        f"at {mib_per_s} MiB/s (estimate from a measured read rate, not a measured copy)",
    ]
    if plan.missing_source:
        lines.append(f"missing source files: {', '.join(plan.missing_source)}")
    if plan.conflicts:
        lines.append(f"destination conflicts: {', '.join(plan.conflicts)}")
    return lines


def next_step_lines(plan: MigrationPlan) -> list[str]:
    """The only config edit this tool ever asks for, printed for the operator to apply by hand."""
    return [
        "",
        "This tool changed no configuration and deleted no source file.",
        "To point LiteResident at the migrated root, edit config/settings.yaml by hand and change "
        "the one line under backends.llama_cpp_sharded to:",
        f"    artifacts_root: {plan.dest_root}",
        "Then restart the service: the adopted-process state file records an absolute core path, "
        "so a running native server keeps streaming from the root it was spawned with.",
    ]


def write_report(result: MigrationResult | MigrationPlan, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(result, MigrationPlan):
        payload: dict[str, Any] = {"mode": "dry-run", "plan": result.to_dict()}
    else:
        payload = result.to_dict()
    payload["source_deleted"] = False
    payload["config_modified"] = False
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
