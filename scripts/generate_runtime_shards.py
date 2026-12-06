"""Generate native runtime-shard artifacts from installed Ollama GGUF blobs."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from importlib.resources import files
from pathlib import Path

<<<<<<< HEAD
from qwencpu.config import load_settings
from qwencpu.models.registry import ModelRegistry, normalize_model_name
from qwencpu.models.sharded_llama_cpp import RuntimeShardFile, RuntimeShardManifest
from qwencpu.models.sharding import ShardCatalog
=======
from literesident.config import load_settings
from literesident.models.registry import ModelRegistry, normalize_model_name
from literesident.models.sharded_llama_cpp import RuntimeShardFile, RuntimeShardManifest
from literesident.models.sharding import ShardCatalog
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)

PINNED_COMMIT = "115deee8ecfbbacb1ab8a6137b62aac1f2f0724d"
TEXT_ONLY_TENSOR_PREFIXES = {
    "qwen35": ("v.", "mtp."),
    "gemma4": ("a.", "v.", "mm."),
}
<<<<<<< HEAD
# No chat-template assets ship with Qwen CPU: Qwen GGUFs embed their own template, which
# llama-server reads directly. The map stays so a future architecture can add one.
CHAT_TEMPLATE_ASSETS: dict[str, str] = {}
=======
CHAT_TEMPLATE_ASSETS = {
    "gemma4": "chat_templates/gemma4_e4b.jinja",
}
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)


class GenerationError(RuntimeError):
    pass


def _chat_template(architecture: str) -> tuple[str | None, bytes | None]:
    asset = CHAT_TEMPLATE_ASSETS.get(architecture)
    if asset is None:
        return None, None
    try:
<<<<<<< HEAD
        payload = files("qwencpu").joinpath(asset).read_bytes()
=======
        payload = files("literesident").joinpath(asset).read_bytes()
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    except (FileNotFoundError, ModuleNotFoundError) as exc:
        raise GenerationError(f"packaged chat template is missing: {asset}") from exc
    return Path(asset).name, payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _splitter_identity(splitter: Path) -> tuple[str, str]:
    try:
        result = subprocess.run(
            [str(splitter), "--version"], check=True, capture_output=True, text=True
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise GenerationError(f"cannot read splitter version from {splitter}: {exc}") from exc
    output = (result.stdout + result.stderr).strip()
    match = re.search(r"commit\s+([0-9a-f]{7,40})", output, re.IGNORECASE)
    if match is None:
        raise GenerationError(f"splitter version does not identify its commit: {output}")
    commit = match.group(1)
    if not PINNED_COMMIT.startswith(commit):
        raise GenerationError(
            f"splitter commit {commit} does not match pinned commit {PINNED_COMMIT}"
        )
    return output, PINNED_COMMIT


def _artifact_slug(model: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", model).strip(".-")
    if not slug:
        raise GenerationError(f"model name cannot form an artifact directory: {model!r}")
    return slug


def _inference_layer_count(inventory) -> int:
    ranges = sorted(
        {
            (shard.layer_start, shard.layer_end)
            for shard in inventory.shards
            if shard.kind == "dense_layer"
            and shard.layer_start is not None
            and shard.layer_end is not None
        }
    )
    next_layer = 0
    for start, end in ranges:
        if start != next_layer or end < start:
            raise GenerationError(
                f"inventory for {inventory.name} has incomplete inference layer ranges"
            )
        next_layer = end + 1
    if next_layer == 0:
        raise GenerationError(f"inventory for {inventory.name} has no inference layers")
    return next_layer


def _existing_artifact(
    target: Path,
    source_digest: str,
    commit: str,
    excluded_tensor_prefixes: tuple[str, ...],
    shard_window_mib: int = 512,
    chat_template_file: str | None = None,
    chat_template_sha256: str | None = None,
    split_max_layers: int = 1,
) -> bool:
    manifest_file = target / "manifest.json"
    if not manifest_file.is_file():
        return False
    try:
        raw = json.loads(manifest_file.read_text(encoding="utf-8"))
        manifest = RuntimeShardManifest.model_validate(raw)
    except (OSError, ValueError):
        return False
    if manifest.source_digest != source_digest or manifest.splitter_commit != commit:
        return False
    if manifest.split_max_layers != split_max_layers:
        return False
    if tuple(manifest.excluded_tensor_prefixes) != excluded_tensor_prefixes:
        return False
    if (
        manifest.chat_template_file != chat_template_file
        or manifest.chat_template_sha256 != chat_template_sha256
    ):
        return False
    for item in manifest.files:
        path = target / item.path
        if not path.is_file() or path.stat().st_size != item.size_bytes:
            return False
        if item.streamable:
            if item.size_bytes % (64 * 1024):
                return False
            if item.size_bytes > shard_window_mib * 1024 * 1024:
                return False
        if _sha256(path) != item.sha256:
            return False
    if chat_template_file:
        template = target / chat_template_file
        if not template.is_file() or _sha256(template) != chat_template_sha256:
            return False
    return True


def _generate_one(
    model: str,
    *,
    catalog: ShardCatalog,
    models_root: Path | None,
    artifacts_root: Path,
    splitter: Path,
    splitter_version: str,
    splitter_commit: str,
    force: bool,
    shard_window_mib: int = 512,
    split_max_layers: int = 1,
    project_root: Path | None = None,
) -> Path:
    if split_max_layers < 1:
        raise GenerationError("split_max_layers must be at least 1")
    inventory = catalog.get(model)
    source_digest = inventory.source_digest or inventory.digest
    if not source_digest:
        raise GenerationError(f"inventory manifest for {model} has no source digest")
    recorded_path = inventory.metadata.get("source_path")
    if recorded_path:
        source = Path(str(recorded_path))
        if not source.is_absolute() and project_root is not None:
            source = project_root / source
        missing = "GGUF source file is missing"
    else:
        if models_root is None:
            raise GenerationError(
                f"inventory for {model} has no recorded GGUF path and no Ollama model root "
                "is configured"
            )
        source = models_root / "blobs" / f"sha256-{source_digest.removeprefix('sha256:')}"
        missing = "Ollama GGUF blob is missing"
    if not source.is_file():
        raise GenerationError(f"{missing}: {source}")
    if source.stat().st_size != inventory.source_size_bytes:
        raise GenerationError(
            f"source size mismatch for {model}: inventory says "
            f"{inventory.source_size_bytes}, found {source.stat().st_size}"
        )

    layer_count = _inference_layer_count(inventory)
    target = artifacts_root / _artifact_slug(model)
    excluded_tensor_prefixes = TEXT_ONLY_TENSOR_PREFIXES.get(inventory.architecture, ())
    chat_template_file, chat_template = _chat_template(inventory.architecture)
    chat_template_sha256 = (
        hashlib.sha256(chat_template).hexdigest() if chat_template is not None else None
    )
    if not force and _existing_artifact(
        target,
        source_digest,
        splitter_commit,
        excluded_tensor_prefixes,
        shard_window_mib=shard_window_mib,
        chat_template_file=chat_template_file,
        chat_template_sha256=chat_template_sha256,
        split_max_layers=split_max_layers,
    ):
        print(f"skip {model}: verified artifacts already exist at {target}")
        return target
    if target.exists() and not force:
        raise GenerationError(f"artifact target already exists: {target}")

    artifacts_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=artifacts_root))
    try:
        output_prefix = temporary / "model.gguf"
        command = [
            str(splitter),
            "--split",
            "--split-max-layers",
            str(split_max_layers),
        ]
        for prefix in excluded_tensor_prefixes:
            command.extend(["--drop-prefix", prefix])
        command.extend([str(source), str(output_prefix)])
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise GenerationError(
                f"layer split failed for {model}: {(result.stdout + result.stderr)[-4000:]}"
            )
        splits = sorted(temporary.glob("model.gguf-*.gguf"))
        if len(splits) < 2:
            raise GenerationError(f"layer split for {model} produced no streamable shards")
        expected_stream_shards = (layer_count + split_max_layers - 1) // split_max_layers
        if len(splits) - 1 != expected_stream_shards:
            raise GenerationError(
                f"layer split for {model} produced {len(splits) - 1} stream shards; "
                f"expected {expected_stream_shards} for {layer_count} layers"
            )

        files: list[RuntimeShardFile] = []
        for index, path in enumerate(splits):
            streamable = index > 0
            size = path.stat().st_size
            if streamable and size % (64 * 1024):
                raise GenerationError(f"stream shard is not Windows-aligned: {path}")
            if streamable and size > shard_window_mib * 1024 * 1024:
                raise GenerationError(
                    f"stream shard {path.name} for {model} is {size / 1024**2:.1f} MiB, "
                    f"above the {shard_window_mib} MiB runtime window"
                )
            layer_start = (index - 1) * split_max_layers if streamable else None
            layer_end = (
                min(layer_start + split_max_layers, layer_count) - 1
                if streamable
                else None
            )
            files.append(
                RuntimeShardFile(
                    path=path.name,
                    size_bytes=size,
                    sha256=_sha256(path),
                    streamable=streamable,
                    layer_start=layer_start,
                    layer_end=layer_end,
                )
            )

        if chat_template_file and chat_template is not None:
            (temporary / chat_template_file).write_bytes(chat_template)

        raw = {
            "schema_version": 1,
            "model": model,
            "aliases": sorted(
                {
                    normalize_model_name(model),
                    inventory.name,
                    *inventory.metadata.get("installed_names", ()),
                }
            ),
            "source_digest": source_digest,
            "architecture": inventory.architecture,
            "quantization": inventory.quantization,
            "source_size_bytes": inventory.source_size_bytes,
            "splitter_version": splitter_version,
            "splitter_commit": splitter_commit,
            "split_max_layers": split_max_layers,
            "core": files[0].path,
            "files": [item.model_dump() for item in files],
            "chat_template_file": chat_template_file,
            "chat_template_sha256": chat_template_sha256,
            "excluded_tensor_prefixes": list(excluded_tensor_prefixes),
        }
        manifest = RuntimeShardManifest.model_validate(raw)
        (temporary / "manifest.json").write_text(
            json.dumps(manifest.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"
        )

        if target.exists():
            shutil.rmtree(target)
        temporary.rename(target)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)

    stream_bytes = sum(item.size_bytes for item in manifest.files if item.streamable)
    print(
        f"generated {model}: {len(manifest.files) - 1} stream shards, "
        f"{stream_bytes / 1024**3:.2f} GiB streamed, target {target}"
    )
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--settings", default="config/settings.yaml")
    parser.add_argument(
        "--splitter", default=".scratch/llama.cpp/build/bin/Release/llama-gguf-split.exe"
    )
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument(
        "--artifacts-root", help="override the configured runtime artifact directory"
    )
    parser.add_argument(
        "--split-max-layers",
        type=int,
        default=1,
        help="maximum transformer layers per streamable shard (default: 1)",
    )
    parser.add_argument(
        "--shard-window-mib",
        type=int,
        help="override the configured native mapping window in MiB",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if args.split_max_layers < 1:
        parser.error("--split-max-layers must be at least 1")
    if args.shard_window_mib is not None and args.shard_window_mib < 1:
        parser.error("--shard-window-mib must be at least 1")

    settings_path = Path(args.settings).resolve()
    settings = load_settings(settings_path, environ={})
    root = settings.project_paths.root
    splitter = Path(args.splitter)
    splitter = splitter.resolve() if splitter.is_absolute() else (root / splitter).resolve()
    if not splitter.is_file():
        raise GenerationError(f"splitter executable not found: {splitter}")
    models_root_value = settings.sharding.ollama_models_root or os.environ.get(
        "OLLAMA_MODELS", ""
    )
    models_root: Path | None = None
    if models_root_value:
        models_root = Path(models_root_value)
        if not models_root.is_absolute():
            models_root = (root / models_root).resolve()
    manifest_path = settings.sharding.manifest_path
    if not manifest_path.is_absolute():
        manifest_path = root / manifest_path
    catalog = ShardCatalog.load(manifest_path)
    artifacts_value = (
        Path(args.artifacts_root)
        if args.artifacts_root
        else settings.backends.llama_cpp_sharded.artifacts_root
    )
    artifacts_root = (
        artifacts_value.resolve()
        if artifacts_value.is_absolute()
        else (root / artifacts_value).resolve()
    )
    shard_window_mib = (
        args.shard_window_mib
        if args.shard_window_mib is not None
        else settings.backends.llama_cpp_sharded.shard_window_mib
    )
    splitter_version, splitter_commit = _splitter_identity(splitter)

    registry_path = settings.project_paths.config_dir / "models.yaml"
    registry = ModelRegistry.load(registry_path)
    models = args.models or registry.names()
    for model in models:
        _generate_one(
            model,
            catalog=catalog,
            models_root=models_root,
            artifacts_root=artifacts_root,
            splitter=splitter,
            splitter_version=splitter_version,
            splitter_commit=splitter_commit,
            force=args.force,
            shard_window_mib=shard_window_mib,
            split_max_layers=args.split_max_layers,
            project_root=root,
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GenerationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
