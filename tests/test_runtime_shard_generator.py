import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import generate_runtime_shards as generator
from scripts.build_sharded_llama_cpp import DEFAULT_PATCH, validate_patch


def inventory(source_size=128 * 1024, architecture="llama", layer_count=1, source_path=None):
    metadata = {"installed_names": ["test-model:latest", "test-alias:latest"]}
    if source_path is not None:
        metadata["source_path"] = str(source_path)
    return SimpleNamespace(
        name="test-model:latest",
        source_digest="sha256:" + "a" * 64,
        digest=None,
        source_size_bytes=source_size,
        architecture=architecture,
        quantization="Q4_K_M",
        shards=(
            SimpleNamespace(kind="dense_layer", layer_start=None, layer_end=None),
            *(
                SimpleNamespace(kind="dense_layer", layer_start=layer, layer_end=layer)
                for layer in range(layer_count)
            ),
        ),
        metadata=metadata,
    )


def arguments(tmp_path: Path, source: Path, architecture="llama", layer_count=1):
    models_root = tmp_path / "ollama"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"source")
    source_size = source.stat().st_size
    return {
        "catalog": SimpleNamespace(
            get=lambda model: inventory(source_size, architecture, layer_count)
        ),
        "models_root": models_root,
        "artifacts_root": tmp_path / "artifacts",
        "splitter": tmp_path / "llama-gguf-split.exe",
        "splitter_version": "test commit 115deee8ecfbbacb1ab8a6137b62aac1f2f0724d",
        "splitter_commit": "115deee8ecfbbacb1ab8a6137b62aac1f2f0724d",
        "force": False,
    }


def test_runtime_generator_splits_each_layer_hashes_files_and_uses_embedded_template(
    tmp_path, monkeypatch, capsys
):
    digest = "a" * 64
    source = tmp_path / "ollama" / "blobs" / f"sha256-{digest}"
    args = arguments(tmp_path, source, layer_count=2)
    commands = []

    def split(command, **kwargs):
        commands.append(command)
        prefix = Path(command[-1])
        prefix.with_name("model.gguf-00001-of-00003.gguf").write_bytes(b"core")
        prefix.with_name("model.gguf-00002-of-00003.gguf").write_bytes(
            b"layer-0".ljust(64 * 1024, b"\0")
        )
        prefix.with_name("model.gguf-00003-of-00003.gguf").write_bytes(
            b"layer-1".ljust(64 * 1024, b"\0")
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(generator.subprocess, "run", split)

    target = generator._generate_one("test-model:latest", **args)

    assert commands[0][1:4] == ["--split", "--split-max-layers", "1"]
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model"] == "test-model:latest"
    assert manifest["source_digest"] == "sha256:" + digest
    assert manifest["core"] == manifest["files"][0]["path"]
    assert [item["layer_start"] for item in manifest["files"][1:]] == [0, 1]
    assert all(item["streamable"] for item in manifest["files"][1:])
    assert manifest["chat_template_file"] is None
    assert manifest["chat_template_sha256"] is None
    for item in manifest["files"]:
        payload = (target / item["path"]).read_bytes()
        assert item["size_bytes"] == len(payload)
        assert item["sha256"] == hashlib.sha256(payload).hexdigest()
    assert "2 stream shards" in capsys.readouterr().out


def test_runtime_generator_groups_layers_and_requires_matching_grouping(
    tmp_path, monkeypatch
):
    digest = "a" * 64
    source = tmp_path / "ollama" / "blobs" / f"sha256-{digest}"
    args = arguments(tmp_path, source, layer_count=5)
    args["split_max_layers"] = 2
    commands = []

    def split(command, **kwargs):
        commands.append(command)
        prefix = Path(command[-1])
        prefix.with_name("model.gguf-00001-of-00004.gguf").write_bytes(b"core")
        for index in range(2, 5):
            prefix.with_name(f"model.gguf-{index:05d}-of-00004.gguf").write_bytes(
                f"layers-{index}".encode().ljust(64 * 1024, b"\0")
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(generator.subprocess, "run", split)
    target = generator._generate_one("test-model:latest", **args)

    assert commands[0][1:4] == ["--split", "--split-max-layers", "2"]
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["split_max_layers"] == 2
    assert [
        (item["layer_start"], item["layer_end"]) for item in manifest["files"][1:]
    ] == [(0, 1), (2, 3), (4, 4)]
    assert generator._existing_artifact(
        target,
        f"sha256:{digest}",
        generator.PINNED_COMMIT,
        (),
        split_max_layers=2,
    )
    assert not generator._existing_artifact(
        target,
        f"sha256:{digest}",
        generator.PINNED_COMMIT,
        (),
        split_max_layers=1,
    )


def test_runtime_generator_excludes_unsupported_qwen35_vision_tensors(
    tmp_path, monkeypatch
):
    digest = "a" * 64
    source = tmp_path / "ollama" / "blobs" / f"sha256-{digest}"
    args = arguments(tmp_path, source, architecture="qwen35")
    commands = []

    def split(command, **kwargs):
        commands.append(command)
        prefix = Path(command[-1])
        prefix.with_name("model.gguf-00001-of-00002.gguf").write_bytes(b"core")
        prefix.with_name("model.gguf-00002-of-00002.gguf").write_bytes(
            b"layer".ljust(64 * 1024, b"\0")
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(generator.subprocess, "run", split)
    target = generator._generate_one("test-model:latest", **args)

    assert commands[0][4:8] == [
        "--drop-prefix",
        "v.",
        "--drop-prefix",
        "mtp.",
    ]
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["excluded_tensor_prefixes"] == ["v.", "mtp."]


<<<<<<< HEAD
def test_runtime_generator_excludes_non_text_modality_tensors(tmp_path, monkeypatch):
=======
def test_runtime_generator_excludes_unsupported_gemma4_modality_tensors(
    tmp_path, monkeypatch
):
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    digest = "a" * 64
    source = tmp_path / "ollama" / "blobs" / f"sha256-{digest}"
    args = arguments(tmp_path, source, architecture="gemma4")
    commands = []

    def split(command, **kwargs):
        commands.append(command)
        prefix = Path(command[-1])
        prefix.with_name("model.gguf-00001-of-00002.gguf").write_bytes(b"core")
        prefix.with_name("model.gguf-00002-of-00002.gguf").write_bytes(
            b"layer".ljust(64 * 1024, b"\0")
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(generator.subprocess, "run", split)
    target = generator._generate_one("test-model:latest", **args)

    assert commands[0][4:10] == [
        "--drop-prefix",
        "a.",
        "--drop-prefix",
        "v.",
        "--drop-prefix",
        "mm.",
    ]
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["excluded_tensor_prefixes"] == ["a.", "v.", "mm."]
<<<<<<< HEAD
    # Qwen CPU ships no chat-template assets; Qwen GGUFs carry their own template.
    assert manifest["chat_template_file"] is None
    assert manifest["chat_template_sha256"] is None

    # A stale or corrupted artifact must be refused, not silently reused.
    stream_path = target / manifest["files"][-1]["path"]
    stream_path.write_bytes(stream_path.read_bytes() + b"\0")
=======
    template_name, template = generator._chat_template("gemma4")
    assert manifest["chat_template_file"] == template_name
    assert manifest["chat_template_sha256"] == hashlib.sha256(template).hexdigest()
    assert (target / template_name).read_bytes() == template

    (target / template_name).write_bytes(template + b"\n")
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    with pytest.raises(generator.GenerationError, match="artifact target already exists"):
        generator._generate_one("test-model:latest", **args)


def test_runtime_generator_reuses_verified_artifacts_without_resplitting(
    tmp_path, monkeypatch, capsys
):
    digest = "a" * 64
    source = tmp_path / "ollama" / "blobs" / f"sha256-{digest}"
    args = arguments(tmp_path, source)

    def split(command, **kwargs):
        prefix = Path(command[-1])
        prefix.with_name("model.gguf-00001-of-00002.gguf").write_bytes(b"core")
        prefix.with_name("model.gguf-00002-of-00002.gguf").write_bytes(
            b"layer".ljust(64 * 1024, b"\0")
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(generator.subprocess, "run", split)
    target = generator._generate_one("test-model:latest", **args)

    def unexpected_split(*args, **kwargs):
        raise AssertionError("verified artifacts must not be split again")

    monkeypatch.setattr(generator.subprocess, "run", unexpected_split)
    reused = generator._generate_one("test-model:latest", **args)
    assert reused == target
    assert "skip test-model:latest" in capsys.readouterr().out


def test_runtime_generator_rejects_missing_source_blob(tmp_path):
    args = arguments(tmp_path, tmp_path / "ollama" / "blobs" / ("sha256-" + "a" * 64))
    (tmp_path / "ollama" / "blobs" / ("sha256-" + "a" * 64)).unlink()
    with pytest.raises(generator.GenerationError, match="GGUF blob is missing"):
        generator._generate_one("test-model:latest", **args)


def test_runtime_generator_rejects_unaligned_stream_shard(tmp_path, monkeypatch):
    digest = "a" * 64
    source = tmp_path / "ollama" / "blobs" / f"sha256-{digest}"
    args = arguments(tmp_path, source)

    def split(command, **kwargs):
        prefix = Path(command[-1])
        prefix.with_name("model.gguf-00001-of-00002.gguf").write_bytes(b"core")
        prefix.with_name("model.gguf-00002-of-00002.gguf").write_bytes(b"unaligned")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(generator.subprocess, "run", split)
    with pytest.raises(generator.GenerationError, match="not Windows-aligned"):
        generator._generate_one("test-model:latest", **args)
    assert not args["artifacts_root"].joinpath("test-model-latest").exists()
    assert not list(args["artifacts_root"].glob(".test-model-latest-*"))


def test_runtime_generator_rejects_stream_shard_larger_than_window(tmp_path, monkeypatch):
    digest = "a" * 64
    source = tmp_path / "ollama" / "blobs" / f"sha256-{digest}"
    args = arguments(tmp_path, source)
    args["shard_window_mib"] = 1

    def split(command, **kwargs):
        prefix = Path(command[-1])
        prefix.with_name("model.gguf-00001-of-00002.gguf").write_bytes(b"core")
        prefix.with_name("model.gguf-00002-of-00002.gguf").write_bytes(
            b"layer".ljust(2 * 1024 * 1024, b"\0")
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(generator.subprocess, "run", split)
    with pytest.raises(generator.GenerationError, match="above the 1 MiB runtime window"):
        generator._generate_one("test-model:latest", **args)
    assert not list(args["artifacts_root"].glob(".test-model-latest-*"))


def test_runtime_generator_does_not_reuse_same_size_corrupted_artifact(
    tmp_path, monkeypatch
):
    digest = "a" * 64
    source = tmp_path / "ollama" / "blobs" / f"sha256-{digest}"
    args = arguments(tmp_path, source)

    def split(command, **kwargs):
        prefix = Path(command[-1])
        prefix.with_name("model.gguf-00001-of-00002.gguf").write_bytes(b"core")
        prefix.with_name("model.gguf-00002-of-00002.gguf").write_bytes(
            b"layer".ljust(64 * 1024, b"\0")
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(generator.subprocess, "run", split)
    target = generator._generate_one("test-model:latest", **args)
    core = target / "model.gguf-00001-of-00002.gguf"
    core.write_bytes(b"X" * core.stat().st_size)

    with pytest.raises(generator.GenerationError, match="artifact target already exists"):
        generator._generate_one("test-model:latest", **args)


def test_runtime_generator_artifact_slug_is_filesystem_safe():
    assert generator._artifact_slug("hf.co/org/model:Q4_K_M") == "hf.co-org-model-Q4_K_M"
    with pytest.raises(generator.GenerationError, match="cannot form"):
        generator._artifact_slug("///")


@pytest.mark.parametrize(
    ("size_bytes", "window_mib"),
    [(64 * 1024 - 1, 512), (2 * 1024 * 1024, 1)],
)
def test_runtime_generator_reuse_requires_aligned_bounded_stream_shards(
    tmp_path, monkeypatch, size_bytes, window_mib
):
    digest = "a" * 64
    source = tmp_path / "ollama" / "blobs" / f"sha256-{digest}"
    args = arguments(tmp_path, source)

    def split(command, **kwargs):
        prefix = Path(command[-1])
        prefix.with_name("model.gguf-00001-of-00002.gguf").write_bytes(b"core")
        prefix.with_name("model.gguf-00002-of-00002.gguf").write_bytes(b"layer")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(generator.subprocess, "run", split)
    with pytest.raises(generator.GenerationError, match="not Windows-aligned"):
        generator._generate_one("test-model:latest", **args)

    target = tmp_path / "artifacts" / "test-model-latest"
    target.mkdir(parents=True)
    stream = target / "model.gguf-00002-of-00002.gguf"
    stream.write_bytes(b"x" * size_bytes)
    core = target / "model.gguf-00001-of-00002.gguf"
    core.write_bytes(b"core")
    raw = {
        "schema_version": 1,
        "model": "test-model:latest",
        "source_digest": f"sha256:{digest}",
        "architecture": "llama",
        "quantization": "Q4_K_M",
        "source_size_bytes": source.stat().st_size,
        "splitter_commit": generator.PINNED_COMMIT,
        "splitter_version": f"test commit {generator.PINNED_COMMIT}",
        "core": core.name,
        "files": [
            {
                "path": core.name,
                "size_bytes": core.stat().st_size,
                "sha256": hashlib.sha256(core.read_bytes()).hexdigest(),
                "streamable": False,
            },
            {
                "path": stream.name,
                "size_bytes": stream.stat().st_size,
                "sha256": hashlib.sha256(stream.read_bytes()).hexdigest(),
                "streamable": True,
                "layer_start": 0,
                "layer_end": 0,
            },
        ],
    }
    (target / "manifest.json").write_text(json.dumps(raw), encoding="utf-8")

    assert not generator._existing_artifact(
        target, f"sha256:{digest}", generator.PINNED_COMMIT, (), window_mib
    )


def test_native_patch_is_pinned_and_preserves_lease_optimization():
    validate_patch(DEFAULT_PATCH)
    patch = DEFAULT_PATCH.read_text(encoding="utf-8")
    assert "ggml_shard_nodes_prepare" in patch
    assert "ggml_shard_lease_release" in patch
    assert "std::lower_bound" in patch
    assert "ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan, false)" in patch
    assert "nodes[1] = cgraph->nodes[node_n + n_fused]" in patch


def _direct_arguments(tmp_path, source, *, models_root=None, project_root=None, source_path=None):
    return {
        "catalog": SimpleNamespace(
            get=lambda model: inventory(
                source.stat().st_size, "qwen4exp", 1, source_path
            )
        ),
        "models_root": models_root,
        "artifacts_root": tmp_path / "artifacts",
        "splitter": tmp_path / "llama-gguf-split.exe",
        "splitter_version": "test commit 115deee8ecfbbacb1ab8a6137b62aac1f2f0724d",
        "splitter_commit": "115deee8ecfbbacb1ab8a6137b62aac1f2f0724d",
        "force": False,
        "project_root": project_root,
    }


def _two_file_split(command):
    prefix = Path(command[-1])
    prefix.with_name("model.gguf-00001-of-00002.gguf").write_bytes(b"core")
    prefix.with_name("model.gguf-00002-of-00002.gguf").write_bytes(
        b"layer".ljust(64 * 1024, b"\0")
    )
    return SimpleNamespace(returncode=0, stdout="", stderr="")


def test_runtime_generator_splits_a_recorded_gguf_without_an_ollama_root(
    tmp_path, monkeypatch
):
    source = tmp_path / "models" / "Qwen4-35B-A3B.gguf"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"source")
    commands = []

    def split(command, **kwargs):
        commands.append(command)
        return _two_file_split(command)

    monkeypatch.setattr(generator.subprocess, "run", split)
    args = _direct_arguments(tmp_path, source, source_path=source)
    target = generator._generate_one("test-model:latest", **args)

    assert commands[0][-2] == str(source)
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["architecture"] == "qwen4exp"
    assert len(manifest["files"]) == 2


def test_runtime_generator_resolves_a_relative_recorded_path(tmp_path, monkeypatch):
    project = tmp_path / "project"
    source = project / "models" / "Qwen4.gguf"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"source")
    commands = []

    def split(command, **kwargs):
        commands.append(command)
        return _two_file_split(command)

    monkeypatch.setattr(generator.subprocess, "run", split)
    args = _direct_arguments(
        tmp_path, source, project_root=project, source_path=Path("models/Qwen4.gguf")
    )
    generator._generate_one("test-model:latest", **args)
    assert commands[0][-2] == str(source)


def test_runtime_generator_reports_a_missing_recorded_gguf_file(tmp_path):
    source = tmp_path / "models" / "Qwen4.gguf"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"source")
    args = _direct_arguments(tmp_path, source, source_path=tmp_path / "moved.gguf")
    with pytest.raises(generator.GenerationError, match="GGUF source file is missing"):
        generator._generate_one("test-model:latest", **args)


def test_runtime_generator_needs_an_ollama_root_without_a_recorded_path(tmp_path):
    source = tmp_path / "models" / "Qwen4.gguf"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"source")
    args = _direct_arguments(tmp_path, source)
    with pytest.raises(generator.GenerationError, match="no Ollama model root"):
        generator._generate_one("test-model:latest", **args)
