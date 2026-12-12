# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Plan, and only on request run, a verified migration of runtime-shard artifacts.

Dry run is the default: the command lists files, sizes, destination free space and an estimated copy
time, and copies nothing. ``--apply`` is what performs the copy. This script never deletes a source
file and never edits configuration; it prints the one-line ``artifacts_root`` change for the
operator to apply by hand.
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

from literesident.config import load_settings
from literesident.models.artifact_migration import (
    DEFAULT_CHUNK_MIB,
    DEFAULT_KEEP_FREE_GIB,
    MEASURED_SOURCE_MIB_PER_S,
    OUTCOME_COPIED,
    OUTCOME_FAILED,
    OUTCOME_REFUSED,
    OUTCOME_SKIPPED,
    MigrationError,
    execute_migration,
    format_size,
    list_profiles,
    next_step_lines,
    plan_lines,
    plan_migration,
    write_report,
)

BYTES_PER_GIB = 1024**3


def _default_source_root() -> Path:
    """The configured artifact root, read only to save typing it out again."""
    try:
        settings = load_settings()
        configured = settings.backends.llama_cpp_sharded.artifacts_root
        if configured.is_absolute():
            return configured
        return settings.project_paths.root / configured
    except Exception:  # a broken config must not stop an operator from planning a rescue copy
        return Path("data/runtime_shards")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify and migrate native runtime-shard artifacts between roots.",
        epilog=(
            "Dry run is the default. Sources are opened read-only, nothing is deleted, and "
            "configuration is never modified."
        ),
    )
    parser.add_argument(
        "--source", type=Path, help="artifact root to copy from (default: the configured root)"
    )
    parser.add_argument("--dest", type=Path, required=True, help="artifact root to copy into")
    parser.add_argument(
        "--profile",
        action="append",
        default=[],
        metavar="ID",
        help="profile directory to migrate; repeat for more than one",
    )
    parser.add_argument(
        "--all-profiles", action="store_true", help="migrate every profile found under --source"
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="actually copy (with a .part suffix, verified by SHA-256, renamed atomically)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace destination files that disagree with the manifest instead of refusing",
    )
    parser.add_argument(
        "--throughput-mibps",
        type=float,
        default=MEASURED_SOURCE_MIB_PER_S,
        help=(
            f"read rate used for the ETA; defaults to the measured "
            f"{MEASURED_SOURCE_MIB_PER_S} MiB/s of the volume holding the current artifacts"
        ),
    )
    parser.add_argument(
        "--keep-free-gb",
        type=float,
        default=DEFAULT_KEEP_FREE_GIB,
        help="free bytes to leave untouched on the destination volume",
    )
    parser.add_argument("--chunk-mib", type=int, default=DEFAULT_CHUNK_MIB, help="copy buffer size")
    parser.add_argument(
        "--hash-existing",
        action="store_true",
        help="hash destination files that already match in size, to confirm them during the plan",
    )
    parser.add_argument(
        "--no-low-io",
        action="store_true",
        help="do not ask Windows for low I/O priority on the copy thread",
    )
    parser.add_argument("--report", type=Path, help="where to write the JSON report")
    parser.add_argument(
        "--list-profiles", action="store_true", help="list migrateable profiles, then exit"
    )
    return parser


def _default_report_path(dest: Path) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path("data/logs/migrations") / f"{dest.name}-{stamp}" / "migration.json"


def _resolve_profiles(args: argparse.Namespace, source: Path) -> list[str]:
    profiles = list(args.profile)
    if args.all_profiles:
        found = list_profiles(source)
        if not found:
            raise MigrationError(f"no profiles with a manifest under {source}")
        profiles = sorted({*profiles, *found})
    if not profiles:
        raise MigrationError(
            f"name at least one --profile, or pass --all-profiles; available: "
            f"{', '.join(list_profiles(source)) or 'none'}"
        )
    return profiles


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source = args.source or _default_source_root()
    try:
        profiles = _resolve_profiles(args, source)
        if args.list_profiles:
            for name in profiles:
                print(name)
            return 0
        plan = plan_migration(
            source,
            args.dest,
            profiles,
            keep_free_bytes=int(args.keep_free_gb * BYTES_PER_GIB),
            hash_existing=args.hash_existing,
        )
    except MigrationError as exc:
        print(f"migration refused: {exc}", file=sys.stderr)
        return 1

    for line in plan_lines(plan, mib_per_s=args.throughput_mibps):
        print(line)

    if not args.apply:
        print("\ndry run: nothing was copied. Add --apply to run the migration.")
        for line in next_step_lines(plan):
            print(line)
        write_report(plan, args.report or _default_report_path(args.dest))
        return 0 if plan.has_space and not plan.missing_source else 1

    if not plan.has_space:
        print(
            "\nmigration refused: the destination does not have room. Nothing was copied.",
            file=sys.stderr,
        )
        return 1

    print("\napplying: each file is copied to a .part file, hashed, then renamed into place.")
    result = execute_migration(
        plan,
        overwrite=args.overwrite,
        chunk_mib=args.chunk_mib,
        low_io_priority=not args.no_low_io,
        on_progress=_progress,
    )
    counts = {
        OUTCOME_COPIED: 0,
        OUTCOME_SKIPPED: 0,
        OUTCOME_FAILED: 0,
        OUTCOME_REFUSED: 0,
    }
    for item in result.files:
        counts[item.outcome] = counts.get(item.outcome, 0) + 1
    print(
        f"\ncopied {result.bytes_copied:,} B ({format_size(result.bytes_copied)}) in "
        f"{result.seconds:.1f} s; {counts[OUTCOME_COPIED]} copied, "
        f"{counts[OUTCOME_SKIPPED]} verified and skipped, {len(result.failures)} failed"
    )
    if result.io_priority.get("supported"):
        print(
            f"Windows I/O priority lowered for the copy thread "
            f"(read back {result.io_priority['read_back']})."
        )
    elif args.no_low_io:
        print("low I/O priority not requested (--no-low-io).")
    else:
        reason = result.io_priority.get("reason", "this host rejected the call")
        print(f"low I/O priority unavailable: {reason}")
    report = write_report(result, args.report or _default_report_path(args.dest))
    print(f"report: {report.resolve()}")
    for line in result.failures[:10]:
        detail = f"{line.profile}/{line.relative_path}: {line.outcome}: {line.error}"
        print(f"  {detail}", file=sys.stderr)
    if result.failures:
        print(
            "Re-run the same command to resume; finished files verify and skip.",
            file=sys.stderr,
        )
        return 1
    for line in next_step_lines(plan):
        print(line)
    return 0


def _progress(item) -> None:
    print(f"  {item.outcome:<8} {item.profile}/{item.relative_path} {item.bytes_written:,} B")


if __name__ == "__main__":
    raise SystemExit(main())
