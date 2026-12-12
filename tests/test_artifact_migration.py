# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from literesident.models import artifact_migration as mig
from literesident.models.artifact_migration import (
    MANIFEST_NAME,
    OUTCOME_COPIED,
    OUTCOME_FAILED,
    OUTCOME_REFUSED,
    OUTCOME_SKIPPED,
    ROLE_CORE,
    ROLE_MANIFEST,
    ROLE_SHARD,
    ROLE_TEMPLATE,
    STATE_ABSENT,
    STATE_RESUMABLE,
    STATE_SIZE_MISMATCH,
    MigrationError,
    plan_migration,
    plan_profile,
    preflight,
    sha256_of,
)
from scripts import migrate_artifacts

KILOBYTE = 1024


def _manifest_data() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "model": "test-model",
        "aliases": ["test-alias"],
        "source_digest": "sha256:" + "a" * 64,
        "architecture": "llama",
        "quantization": "Q4_K_M",
        "source_size_bytes": 128 * KILOBYTE,
        "splitter_version": "llama-gguf-split test commit 115deee",
        "splitter_commit": "115deee8ecfbbacb1ab8a6137b62aac1f2f0724d",
        "core": "model.gguf-00001-of-00003.gguf",
        "files": [
            {
                "path": "model.gguf-00001-of-00003.gguf",
                "size_bytes": 64 * KILOBYTE,
                "sha256": "",
                "streamable": False,
            },
            {
                "path": "model.gguf-00002-of-00003.gguf",
                "size_bytes": 48 * KILOBYTE,
                "sha256": "",
                "streamable": True,
                "layer_start": 0,
                "layer_end": 0,
            },
            {
                "path": "model.gguf-00003-of-00003.gguf",
                "size_bytes": 16 * KILOBYTE,
                "sha256": "",
                "streamable": True,
                "layer_start": 1,
                "layer_end": 1,
            },
        ],
        "chat_template_file": "chat-template.jinja",
        "chat_template_sha256": "",
    }


def _artifacts(root: Path, *, profile: str = "test-model") -> Path:
    """Write a small but real runtime shard set, hashes filled in from the bytes on disk."""
    directory = root / profile
    directory.mkdir(parents=True)
    data = _manifest_data()
    for item in data["files"]:
        payload = item["path"].encode("utf-8")
        (directory / item["path"]).write_bytes(payload.ljust(item["size_bytes"], b"\0"))
        item["sha256"] = hashlib.sha256((directory / item["path"]).read_bytes()).hexdigest()
    template = directory / "chat-template.jinja"
    template.write_text("{{ messages }}", encoding="utf-8")
    data["chat_template_sha256"] = hashlib.sha256(template.read_bytes()).hexdigest()
    (directory / MANIFEST_NAME).write_text(json.dumps(data), encoding="utf-8")
    return directory


def _snapshot(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): sha256_of(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }


def test_plan_lists_every_manifest_file_plus_the_manifest(tmp_path: Path):
    source = tmp_path / "src"
    _artifacts(source)
    plan = plan_migration(source, tmp_path / "dst", ["test-model"], keep_free_bytes=0)
    profile = plan.profiles[0]
    roles = {item.relative_path: item.role for item in profile.files}
    assert roles == {
        "model.gguf-00001-of-00003.gguf": ROLE_CORE,
        "model.gguf-00002-of-00003.gguf": ROLE_SHARD,
        "model.gguf-00003-of-00003.gguf": ROLE_SHARD,
        "chat-template.jinja": ROLE_TEMPLATE,
        MANIFEST_NAME: ROLE_MANIFEST,
    }
    manifest_size = (source / "test-model" / MANIFEST_NAME).stat().st_size
    assert profile.total_bytes == 128 * KILOBYTE + len("{{ messages }}") + manifest_size
    assert profile.pending_bytes == profile.total_bytes
    assert all(item.state == STATE_ABSENT for item in profile.files)
    assert plan.has_space
    assert plan.missing_source == ()
    assert plan.conflicts == ()


def test_manifest_validation_rejects_a_set_the_runtime_would_refuse(tmp_path: Path):
    source = tmp_path / "src"
    directory = _artifacts(source)
    data = json.loads((directory / MANIFEST_NAME).read_text(encoding="utf-8"))
    data["files"][0]["path"] = "elsewhere.gguf"
    (directory / MANIFEST_NAME).write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(MigrationError, match="invalid runtime shard manifest"):
        plan_profile(source, tmp_path / "dst", "test-model")


def test_unknown_profile_names_the_available_ones(tmp_path: Path):
    source = tmp_path / "src"
    _artifacts(source)
    with pytest.raises(MigrationError, match="available: test-model"):
        plan_profile(source, tmp_path / "dst", "nope")


def test_dry_run_copies_nothing_and_reports_the_plan(tmp_path: Path, capsys: pytest.CaptureFixture):
    source = tmp_path / "src"
    _artifacts(source)
    before = _snapshot(source)
    dest = tmp_path / "dst"
    code = migrate_artifacts.main(
        [
            "--source", str(source),
            "--dest", str(dest),
            "--profile", "test-model",
            "--report", str(tmp_path / "report.json"),
        ]
    )
    output = capsys.readouterr().out
    assert code == 0
    assert "dry run: nothing was copied" in output
    assert "space check: ok" in output
    assert "estimate from a measured read rate" in output
    assert "    artifacts_root: " in output
    assert not dest.exists()
    assert _snapshot(source) == before
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["mode"] == "dry-run"
    assert report["source_deleted"] is False
    assert report["config_modified"] is False


def test_apply_copies_verifies_and_leaves_the_source_intact(
    tmp_path: Path, capsys: pytest.CaptureFixture
):
    source = tmp_path / "src"
    _artifacts(source)
    source_before = _snapshot(source)
    dest = tmp_path / "dst"
    code = migrate_artifacts.main(
        [
            "--source", str(source),
            "--dest", str(dest),
            "--profile", "test-model",
            "--no-low-io",
            "--report", str(tmp_path / "report.json"),
            "--apply",
        ]
    )
    assert code == 0
    assert _snapshot(dest) == source_before
    assert not list(dest.rglob("*.part"))
    assert _snapshot(source) == source_before
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["mode"] == "apply"
    assert report["failures"] == []
    assert {item["outcome"] for item in report["files"]} == {OUTCOME_COPIED}
    manifest_size = (source / "test-model" / MANIFEST_NAME).stat().st_size
    assert report["plan"]["pending_bytes"] == 128 * KILOBYTE + len("{{ messages }}") + manifest_size


def test_second_run_verifies_and_skips_without_rewriting(tmp_path: Path):
    source = tmp_path / "src"
    _artifacts(source)
    dest = tmp_path / "dst"
    plan = plan_migration(source, dest, ["test-model"], keep_free_bytes=0)
    first = mig.execute_migration(plan, low_io_priority=False)
    assert {item.outcome for item in first.files} == {OUTCOME_COPIED}

    dest_file = dest / "test-model" / "model.gguf-00002-of-00003.gguf"
    marker = dest_file.read_bytes()
    plan_again = plan_migration(source, dest, ["test-model"], keep_free_bytes=0)
    assert plan_again.pending_bytes == (source / "test-model" / MANIFEST_NAME).stat().st_size
    second = mig.execute_migration(plan_again, low_io_priority=False)
    copied_again = {item.outcome for item in second.files if item.role != ROLE_MANIFEST}
    assert copied_again == {OUTCOME_SKIPPED}
    assert dest_file.read_bytes() == marker
    assert second.bytes_copied == plan_again.pending_bytes


def test_resume_continues_an_interrupted_copy(tmp_path: Path):
    source = tmp_path / "src"
    directory = _artifacts(source)
    dest = tmp_path / "dst" / "test-model"
    dest.mkdir(parents=True)
    relative = "model.gguf-00002-of-00003.gguf"
    source_file = directory / relative
    payload = source_file.read_bytes()
    half = len(payload) // 2
    (dest / f"{relative}.part").write_bytes(payload[:half])

    plan = plan_migration(source, tmp_path / "dst", ["test-model"], keep_free_bytes=0)
    item = next(f for f in plan.profiles[0].files if f.relative_path == relative)
    assert item.state == STATE_RESUMABLE
    assert item.bytes_present == half
    assert item.bytes_to_copy == len(payload) - half

    result = mig.execute_migration(plan, low_io_priority=False)
    copied = next(f for f in result.files if f.relative_path == relative)
    assert copied.outcome == OUTCOME_COPIED
    assert copied.bytes_written == len(payload)
    assert (dest / relative).read_bytes() == payload
    assert not (dest / f"{relative}.part").exists()


def test_resume_does_not_reread_the_bytes_already_on_disk(tmp_path: Path):
    source = tmp_path / "src"
    directory = _artifacts(source)
    relative = "model.gguf-00002-of-00003.gguf"
    payload = (directory / relative).read_bytes()
    half = len(payload) // 2

    class CountingSource:
        def __init__(self, path: Path) -> None:
            self.path = path
            self.read_bytes = 0

        def open(self, mode: str):
            stream = self.path.open(mode)
            outer = self

            class Reader:
                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    stream.close()
                    return False

                def seek(self, offset):
                    return stream.seek(offset)

                def read(self, size=-1):
                    chunk = stream.read(size)
                    outer.read_bytes += len(chunk)
                    return chunk

            return Reader()

    item = mig.MigrationFile(
        profile="test-model",
        relative_path=relative,
        role=ROLE_SHARD,
        size_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        source_path=CountingSource(directory / relative),  # type: ignore[arg-type]
        dest_path=Path(f"{tmp_path}/dst/{relative}"),
        part_path=Path(f"{tmp_path}/dst/{relative}.part"),
        state=STATE_RESUMABLE,
        bytes_present=half,
        source_bytes=len(payload),
    )
    item.part_path.parent.mkdir(parents=True)
    item.part_path.write_bytes(payload[:half])
    digest, written = mig._stream_copy(item, chunk_bytes=8 * KILOBYTE)
    assert item.source_path.read_bytes == len(payload) - half
    assert digest == item.sha256
    assert written == len(payload)


def test_hash_mismatch_in_the_source_is_detected_and_the_part_discarded(tmp_path: Path):
    source = tmp_path / "src"
    directory = _artifacts(source)
    dest = tmp_path / "dst"
    plan = plan_migration(source, dest, ["test-model"], keep_free_bytes=0)
    relative = "model.gguf-00003-of-00003.gguf"
    # Simulate a source that changed after the manifest was written.
    (directory / relative).write_bytes(b"corrupted".ljust(16 * KILOBYTE, b"\1"))
    result = mig.execute_migration(plan, low_io_priority=False)
    failed = next(f for f in result.files if f.relative_path == relative)
    assert failed.outcome == OUTCOME_FAILED
    assert "hash mismatch" in (failed.error or "")
    assert not (dest / "test-model" / relative).exists()
    assert not (dest / "test-model" / f"{relative}.part").exists()
    # The manifest is the completeness marker, so it must never land beside a failed shard.
    assert not (dest / "test-model" / MANIFEST_NAME).exists()


def test_destination_that_disagrees_with_the_manifest_is_refused(tmp_path: Path):
    source = tmp_path / "src"
    _artifacts(source)
    dest = tmp_path / "dst"
    mig.execute_migration(
        plan_migration(source, dest, ["test-model"], keep_free_bytes=0), low_io_priority=False
    )
    relative = "model.gguf-00002-of-00003.gguf"
    victim = dest / "test-model" / relative
    victim.write_bytes(victim.read_bytes()[:8].ljust(48 * KILOBYTE, b"\xff"))

    plan = plan_migration(source, dest, ["test-model"], keep_free_bytes=0)
    result = mig.execute_migration(plan, low_io_priority=False)
    refused = next(f for f in result.files if f.relative_path == relative)
    assert refused.outcome == OUTCOME_REFUSED
    assert "does not match manifest" in (refused.error or "")

    hashed = plan_migration(source, dest, ["test-model"], keep_free_bytes=0, hash_existing=True)
    assert STATE_SIZE_MISMATCH in {f.state for f in hashed.profiles[0].files}
    assert hashed.conflicts == (f"test-model/{relative}",)
    with pytest.raises(MigrationError, match="--overwrite"):
        preflight(hashed)
    preflight(hashed, overwrite=True)
    repaired = mig.execute_migration(hashed, overwrite=True, low_io_priority=False)
    fixed = next(f for f in repaired.files if f.relative_path == relative)
    assert fixed.outcome == OUTCOME_COPIED
    assert fixed.sha256 == sha256_of(source / "test-model" / relative)


def test_insufficient_space_refuses_before_writing_anything(tmp_path: Path):
    source = tmp_path / "src"
    _artifacts(source)
    dest = tmp_path / "dst"
    free = mig.disk_free_bytes(dest)
    plan = plan_migration(source, dest, ["test-model"], keep_free_bytes=free + 1 * KILOBYTE)
    assert not plan.has_space
    with pytest.raises(MigrationError, match="still needs copying while keeping"):
        preflight(plan)
    with pytest.raises(MigrationError, match="still needs copying while keeping"):
        mig.execute_migration(plan, low_io_priority=False)
    assert not dest.exists()


def test_cli_reports_no_room_and_copies_nothing(tmp_path: Path, capsys: pytest.CaptureFixture):
    source = tmp_path / "src"
    _artifacts(source)
    dest = tmp_path / "dst"
    code = migrate_artifacts.main(
        [
            "--source", str(source),
            "--dest", str(dest),
            "--profile", "test-model",
            "--keep-free-gb", "100000",
            "--apply",
            "--report", str(tmp_path / "report.json"),
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "REFUSED - not enough free space" in captured.out
    assert "the destination does not have room" in captured.err
    assert not dest.exists()


def test_files_not_in_the_manifest_are_reported_and_left_behind(tmp_path: Path):
    source = tmp_path / "src"
    directory = _artifacts(source)
    (directory / "stray.bin").write_bytes(b"junk")
    plan = plan_migration(source, tmp_path / "dst", ["test-model"], keep_free_bytes=0)
    assert plan.profiles[0].unexpected == ("stray.bin",)
    mig.execute_migration(plan, low_io_priority=False)
    assert not (tmp_path / "dst" / "test-model" / "stray.bin").exists()


def test_a_missing_source_file_is_refused(tmp_path: Path):
    source = tmp_path / "src"
    directory = _artifacts(source)
    (directory / "model.gguf-00003-of-00003.gguf").unlink()
    plan = plan_migration(source, tmp_path / "dst", ["test-model"], keep_free_bytes=0)
    assert plan.missing_source == ("test-model/model.gguf-00003-of-00003.gguf",)
    with pytest.raises(MigrationError, match="source artifacts are missing"):
        preflight(plan)


def test_destination_inside_the_source_is_refused(tmp_path: Path):
    source = tmp_path / "src"
    _artifacts(source)
    with pytest.raises(MigrationError, match="overwrite the source"):
        plan_migration(source, source / "copy", ["test-model"])
    with pytest.raises(MigrationError, match="overwrite the source"):
        plan_migration(source, source, ["test-model"])
    with pytest.raises(MigrationError, match="source root does not exist"):
        plan_migration(tmp_path / "nowhere", tmp_path / "dst", ["test-model"])


def test_plan_estimate_is_labelled_as_a_model(tmp_path: Path):
    source = tmp_path / "src"
    _artifacts(source)
    plan = plan_migration(source, tmp_path / "dst", ["test-model"], keep_free_bytes=0)
    payload = plan.to_dict(mib_per_s=40.7)
    assert payload["estimate_is_model"] is True
    assert payload["estimate_mib_per_s"] == 40.7
    assert payload["estimate_seconds"] == round(plan.estimate_seconds(40.7), 1)
    assert plan.estimate_seconds(40.7) == pytest.approx(
        payload["pending_bytes"] / 1024 / 1024 / 40.7, rel=1e-6
    )
    assert "estimate from a measured read rate" in "\n".join(mig.plan_lines(plan))


def test_all_profiles_flag_picks_up_every_manifest(tmp_path: Path, capsys: pytest.CaptureFixture):
    source = tmp_path / "src"
    _artifacts(source, profile="alpha")
    _artifacts(source, profile="beta")
    listed = migrate_artifacts.main(
        [
            "--source", str(source),
            "--dest", str(tmp_path / "d"),
            "--all-profiles",
            "--list-profiles",
        ]
    )
    assert listed == 0
    assert capsys.readouterr().out.split() == ["alpha", "beta"]
    assert migrate_artifacts.main(["--source", str(source), "--dest", str(tmp_path / "d")]) == 1
    assert "name at least one --profile" in capsys.readouterr().err


def test_an_unqueryable_destination_volume_is_refused(tmp_path: Path):
    source = tmp_path / "src"
    _artifacts(source)
    (tmp_path / "nested").mkdir()
    # A destination that does not exist yet is fine: the volume is what must answer.
    assert mig.disk_free_bytes(tmp_path / "nested" / "deeper" / "still") > 0
    with pytest.raises(MigrationError, match="cannot be queried"):
        plan_migration(source, "Q:/never/mounted", ["test-model"])


def test_an_unknown_profile_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture):
    source = tmp_path / "src"
    _artifacts(source)
    code = migrate_artifacts.main(
        ["--source", str(source), "--dest", str(tmp_path / "d"), "--profile", "ghost"]
    )
    assert code == 1
    assert "available: test-model" in capsys.readouterr().err
    assert not (tmp_path / "d").exists()


def test_low_io_priority_is_proven_by_reading_the_value_back():
    if __import__("os").name != "nt":
        pytest.skip("SetThreadInformation is a Windows call")
    status = mig.set_low_io_priority()
    try:
        assert status["set_ok"] is True
        assert status["read_back"] == 1
        assert status["supported"] is True
    finally:
        mig.restore_io_priority(status)
    assert mig._thread_io_call("GetThreadInformation", None)[1] == 2


def test_manifest_lands_last_so_an_interrupted_profile_stays_invisible(tmp_path: Path):
    source = tmp_path / "src"
    directory = _artifacts(source)
    dest = tmp_path / "dst"
    plan = plan_migration(source, dest, ["test-model"], keep_free_bytes=0)
    order: list[str] = []
    mig.execute_migration(
        plan,
        low_io_priority=False,
        on_progress=lambda item: order.append(item.relative_path),
    )
    assert order[-1] == MANIFEST_NAME
    assert order.index("model.gguf-00001-of-00003.gguf") < order.index("chat-template.jinja")
    assert (dest / "test-model" / MANIFEST_NAME).read_text(encoding="utf-8") == (
        directory / MANIFEST_NAME
    ).read_text(encoding="utf-8")
