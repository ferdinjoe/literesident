<<<<<<< HEAD
<<<<<<< HEAD
=======
import hashlib
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
import hashlib
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
import struct
from pathlib import Path

import pytest
<<<<<<< HEAD
<<<<<<< HEAD
=======
import yaml
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)

from literesident.models.sharding import ShardCatalog
from scripts.inventory_shards import (
    InventoryError,
    TensorInfo,
    _blob_path,
    _group_key,
    _kv_profile,
    _manifest_index,
    _manifest_name,
    _merge_models,
    _shard_runs,
    _tensor_size,
<<<<<<< HEAD
=======
import yaml

from qwencpu.models.sharding import ShardCatalog
from scripts.inventory_shards import (
    InventoryError,
    TensorInfo,
    _blob_path,
    _group_key,
    _kv_profile,
    _manifest_index,
    _manifest_name,
    _merge_models,
    _shard_runs,
    _tensor_size,
    build_manifest_from_gguf,
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
    build_manifest_from_gguf,
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    read_gguf_tensors,
)

ROOT = Path(__file__).resolve().parents[1]


def _gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


<<<<<<< HEAD
<<<<<<< HEAD
def _write_gguf(tmp_path, tensors, *, alignment=None) -> Path:
=======
def _write_gguf(tmp_path, tensors, *, alignment=None, metadata_values=()) -> Path:
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
def _write_gguf(tmp_path, tensors, *, alignment=None, metadata_values=()) -> Path:
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    metadata = b""
    metadata_count = 0
    if alignment is not None:
        metadata = (
            _gguf_string("general.alignment")
            + struct.pack("<II", 4, alignment)
        )
        metadata_count = 1
<<<<<<< HEAD
<<<<<<< HEAD
=======
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    for key, value_type, value in metadata_values:
        encoded = _gguf_string(value) if value_type == 8 else struct.pack("<I", value)
        metadata += _gguf_string(key) + struct.pack("<I", value_type) + encoded
        metadata_count += 1
<<<<<<< HEAD
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    records = b""
    for name, dimensions, tensor_type, offset, _payload_size in tensors:
        records += _gguf_string(name)
        records += struct.pack("<I", len(dimensions))
        records += struct.pack(f"<{len(dimensions)}Q", *dimensions)
        records += struct.pack("<IQ", tensor_type, offset)
    header = b"GGUF" + struct.pack("<IQQ", 2, len(tensors), metadata_count)
    header += metadata + records
    data_alignment = alignment or 32
    data_offset = (len(header) + data_alignment - 1) // data_alignment * data_alignment
    payload_size = max(
        (offset + size for _, _, _, offset, size in tensors), default=0
    )
    path = tmp_path / "fixture.gguf"
    path.write_bytes(header + bytes(data_offset - len(header) + payload_size))
    return path


@pytest.mark.parametrize(
    ("tensor_type", "dimensions", "expected"),
    [
        (41, [128], 18),
        (41, [256], 36),
        (42, [64], 18),
        (39, [32], 17),
        (40, [64], 36),
        (43, [16], 16),
        (34, [256], 54),
        (35, [256], 66),
    ],
)
def test_verified_ggml_type_sizes(tensor_type, dimensions, expected):
    assert _tensor_size(dimensions, tensor_type) == expected


def test_quantized_tensor_must_be_block_aligned():
    with pytest.raises(InventoryError, match="not block-aligned"):
        _tensor_size([127], 41)


def test_fused_expert_tensor_is_not_guessed_into_expert_shards():
    with pytest.raises(InventoryError, match="explicit expert-range manifest"):
        _group_key("blk.0.ffn_gate_exps.weight", "qwen2")
    with pytest.raises(InventoryError, match="explicit expert-range manifest"):
        _group_key("blk.0.ffn_gate_exp.weight", "qwen2")


def test_unrecognized_block_tensor_requires_an_explicit_manifest():
    with pytest.raises(InventoryError, match="unrecognized block tensor"):
        _group_key("blk.0.mystery_tensor.weight", "qwen2")
    with pytest.raises(InventoryError, match="unrecognized block tensor"):
        _group_key("blk.0.attn_q.weight", "unknown_architecture")
    assert _group_key("blk.12.attn_q.weight", "qwen2") == ("dense", 12, ())


<<<<<<< HEAD
<<<<<<< HEAD
=======
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
def test_manifest_index_reads_legacy_and_v2_layouts_with_v2_precedence(tmp_path):
    def write(base: Path, relative: str) -> Path:
        path = base / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
        return path

    legacy = write(tmp_path, "manifests/registry.ollama.ai/library/legacy-model/latest")
    v2 = write(tmp_path, "manifests-v2/ollama.com/library/new-model/8b")
    hf = write(tmp_path, "manifests-v2/hf.co/vendor/repo/UD-Q2_K_XL")
    duplicate = write(tmp_path, "manifests/registry.ollama.ai/library/new-model/8b")

    assert _manifest_name(legacy, tmp_path / "manifests") == "legacy-model:latest"
    assert _manifest_name(v2, tmp_path / "manifests-v2") == "new-model:8b"
    assert _manifest_name(hf, tmp_path / "manifests-v2") == "hf.co/vendor/repo:UD-Q2_K_XL"

    index = _manifest_index(tmp_path)
    assert index["legacy-model:latest"] == legacy
    assert index["new-model:8b"] == v2
    assert index["hf.co/vendor/repo:UD-Q2_K_XL"] == hf
    assert index["new-model:8b"] != duplicate


<<<<<<< HEAD
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
def test_generated_inventory_covers_every_installed_name_and_groups_aliases():
    catalog = ShardCatalog.load(ROOT / "config" / "shard_manifest.yaml")
    installed_names = sorted(
        name
        for manifest in catalog.manifests
        for name in manifest.metadata["installed_names"]
    )
<<<<<<< HEAD
<<<<<<< HEAD
    assert len(catalog.manifests) == 13
    assert len(installed_names) == 14
    assert len(set(installed_names)) == 14
=======
    assert len(catalog.manifests) == 7
    assert len(installed_names) == 8
    assert len(set(installed_names)) == 8
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
    assert len(catalog.manifests) == 15
    assert len(installed_names) == 16
    assert len(set(installed_names)) == 16
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    assert catalog.get("qwen38-27b-cpu").digest == catalog.get(
        "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL"
    ).digest
    assert all(
        shard.provenance == "measured"
        for manifest in catalog.manifests
        for shard in manifest.shards
    )
<<<<<<< HEAD
<<<<<<< HEAD
=======
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)


def test_generated_inventory_routes_qwen4_fused_experts_without_guessed_bytes():
    catalog = ShardCatalog.load(ROOT / "config" / "shard_manifest.yaml")
    qwen4 = catalog.get("qwen4-35b-a3b-cpu")
    experts = [shard for shard in qwen4.shards if shard.kind == "moe_expert"]
    assert experts, "the Qwen4 inventory must expose measured expert ranges"
    assert {len(shard.expert_ids) for shard in experts} == {256}
    assert {len(range(shard.layer_start, shard.layer_end + 1)) for shard in experts} == {1}
    lazy = [
        shard
        for shard in qwen4.shards
        if shard.metadata.get("first_tensor") == "per_layer_token_embd.weight"
    ]
    assert len(lazy) == 1
    assert lazy[0].residency == "stream"
    assert lazy[0].evictable is True
    pinned = [shard for shard in qwen4.shards if shard.residency == "resident"]
    assert pinned and all(
        shard.metadata.get("first_tensor") != "per_layer_token_embd.weight"
        for shard in pinned
    )


def test_generated_inventory_bounds_every_shard_inside_its_source_blob():
    catalog = ShardCatalog.load(ROOT / "config" / "shard_manifest.yaml")
<<<<<<< HEAD
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    for manifest in catalog.manifests:
        sizes = manifest.metadata["inference_layer_size_bytes"]
        digests = manifest.metadata["inference_layer_digests"]
        assert manifest.source_size_bytes == sizes[0]
        assert manifest.source_size_bytes == manifest.metadata["source_blob_size_bytes"]
        assert manifest.metadata["aggregate_inference_layer_size_bytes"] == sum(sizes)
        assert len(sizes) == len(digests)
        blob_sizes = dict(zip(digests, sizes, strict=True))
        assert all(
            shard.offset_bytes + shard.size_bytes <= blob_sizes[shard.source_digest]
            for shard in manifest.shards
        )


@pytest.mark.parametrize("dimensions", [[], [0], [1, 0], [1, 2, 3, 4, 5]])
def test_malformed_tensor_dimensions_are_rejected(dimensions):
    with pytest.raises(InventoryError, match="dimension"):
        _tensor_size(dimensions, 0)


def test_quantized_row_must_be_block_aligned_even_when_total_is_aligned():
    with pytest.raises(InventoryError, match="row is not block-aligned"):
        _tensor_size([1, 256], 10)


def test_gguf_honors_declared_data_alignment(tmp_path):
    path = _write_gguf(
        tmp_path,
        [("x", [1], 0, 0, 4)],
        alignment=64,
    )
    assert len(path.read_bytes()) - 4 == 128
    tensors = read_gguf_tensors(path)
    assert [(tensor.name, tensor.offset, tensor.size) for tensor in tensors] == [
        ("x", 128, 4)
    ]


def test_gguf_rejects_tensor_beyond_source_blob(tmp_path):
    path = _write_gguf(tmp_path, [("x", [1], 0, 0, 0)])
    with pytest.raises(InventoryError, match="beyond the source blob"):
        read_gguf_tensors(path)


def test_gguf_rejects_unaligned_tensor_offset(tmp_path):
    path = _write_gguf(
        tmp_path,
        [("x", [1], 0, 4, 4)],
        alignment=64,
    )
    with pytest.raises(InventoryError, match="not aligned"):
        read_gguf_tensors(path)


def test_gguf_rejects_overlapping_tensor_ranges(tmp_path):
    path = _write_gguf(
        tmp_path,
        [("a", [2], 0, 0, 8), ("b", [1], 0, 4, 4)],
        alignment=1,
    )
    with pytest.raises(InventoryError, match="overlap"):
        read_gguf_tensors(path)


def test_gguf_rejects_zero_dimension_count_in_file(tmp_path):
    path = _write_gguf(tmp_path, [("x", [], 0, 0, 4)])
    with pytest.raises(InventoryError, match="dimension count"):
        read_gguf_tensors(path)


@pytest.mark.parametrize(
    "digest",
    [
        "sha256:" + "a" * 63,
        "sha256:" + "A" * 64,
        "sha256:" + "../" + "a" * 61,
        "sha512:" + "a" * 64,
    ],
)
def test_blob_digest_must_be_a_plain_lowercase_sha256(tmp_path, digest):
    with pytest.raises(InventoryError, match="unsupported blob digest"):
        _blob_path(tmp_path, digest)


def _kv_info(architecture="unknown", **overrides):
    prefix = f"{architecture}."
    info = {
        "general.architecture": architecture,
        f"{prefix}block_count": 2,
        f"{prefix}attention.head_count": 2,
        f"{prefix}attention.head_count_kv": 1,
        f"{prefix}attention.key_length": 4,
        f"{prefix}attention.value_length": 4,
        f"{prefix}embedding_length": 8,
    }
    info.update(overrides)
    return info


def test_incomplete_kv_geometry_fails_closed():
    info = _kv_info()
    del info["unknown.attention.value_length"]
    with pytest.raises(InventoryError, match="incomplete KV key/value geometry"):
        _kv_profile("unknown:1b", info, 8)


def test_unknown_kv_geometry_is_not_guessed():
    info = _kv_info()
    del info["unknown.attention.head_count_kv"]
    with pytest.raises(InventoryError, match="KV head count is unknown"):
        _kv_profile("unknown:1b", info, 8)
    info = _kv_info()
    del info["unknown.attention.key_length"]
    del info["unknown.attention.value_length"]
    with pytest.raises(InventoryError, match="KV key/value lengths are unknown"):
        _kv_profile("unknown:1b", info, 8)


def test_supported_dense_architecture_can_derive_standard_kv_geometry():
    info = _kv_info("qwen2")
    del info["qwen2.attention.head_count_kv"]
    del info["qwen2.attention.key_length"]
    del info["qwen2.attention.value_length"]
    profile = _kv_profile("qwen2:1b", info, 8)
    assert profile.bytes_per_token == 64
    assert profile.source == "configured_upper_bound"


def test_hybrid_kv_profile_uses_largest_positive_head_count():
    info = _kv_info(
        "qwen35",
        **{
            "qwen35.attention.head_count": 8,
            "qwen35.attention.head_count_kv": [0, 4],
            "qwen35.attention.key_length": 2,
            "qwen35.attention.value_length": 2,
        },
    )
    profile = _kv_profile("qwen35:1b", info, 8)
    assert profile.bytes_per_token == 64


def test_incomplete_per_layer_kv_heads_are_rejected():
    info = _kv_info("qwen35", **{"qwen35.attention.head_count_kv": [4]})
    with pytest.raises(InventoryError, match="per-layer KV head geometry"):
        _kv_profile("qwen35:1b", info, 8)
<<<<<<< HEAD
<<<<<<< HEAD
=======
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)


QWEN4_MEASURED_SUFFIXES = (
    "attn_k.weight",
    "attn_k_norm.weight",
    "attn_output.weight",
    "attn_q.weight",
    "attn_q_norm.weight",
    "attn_qkv_gate.weight",
    "attn_v.weight",
    "ffn_down_exps.weight",
    "ffn_down_shexp.weight",
    "ffn_gate_exps.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_inp_shexp.weight",
    "ffn_gate_shexp.weight",
    "ffn_up_exps.weight",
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
)

QWEN4_METADATA = (
    ("general.architecture", 8, "qwen4exp"),
    ("general.file_type", 4, 19),
    ("qwen4exp.block_count", 4, 2),
    ("qwen4exp.context_length", 4, 1024),
    ("qwen4exp.expert_count", 4, 256),
    ("qwen4exp.attention.head_count", 4, 2),
    ("qwen4exp.attention.head_count_kv", 4, 1),
    ("qwen4exp.attention.key_length", 4, 4),
    ("qwen4exp.attention.value_length", 4, 4),
)

# Ordered so that core and expert runs interleave the way a real converter writes them,
# which keeps per_layer_token_embd.weight alone in its own run.
QWEN4_FIXTURE_TENSORS = (
    ("token_embd.weight", 0),
    ("blk.0.attn_q.weight", 1),
    ("blk.0.ffn_gate_exps.weight", 2),
    ("blk.0.ffn_up_exps.weight", 3),
    ("blk.0.ssm_out.weight", 4),
    ("blk.1.attn_q.weight", 5),
    ("blk.1.ffn_gate_exps.weight", 6),
    ("output.weight", 7),
    ("blk.1.ffn_down_exps.weight", 8),
    ("per_layer_token_embd.weight", 9),
    ("blk.1.ssm_out.weight", 10),
)


def _qwen4_gguf(tmp_path, *, extra_metadata=()):
    tensors = [
        (name, [8, 4], 0, slot * 128, 128) for name, slot in QWEN4_FIXTURE_TENSORS
    ]
    return _write_gguf(
        tmp_path, tensors, metadata_values=QWEN4_METADATA + tuple(extra_metadata)
    )


def test_declared_expert_range_routes_fused_qwen4exp_experts():
    expected = ("expert", 7, tuple(range(256)))
    assert _group_key("blk.7.ffn_gate_exps.weight", "qwen4exp", 256) == expected
    assert _group_key("blk.7.ffn_up_exps.weight", "qwen4exp", 256) == expected
    assert _group_key("blk.7.ffn_down_exps.weight", "qwen4exp", 256) == expected


@pytest.mark.parametrize("expert_count", [None, 0, -3])
def test_fused_experts_without_a_declared_count_stay_fail_closed(expert_count):
    with pytest.raises(InventoryError, match="explicit expert-range manifest"):
        _group_key("blk.7.ffn_gate_exps.weight", "qwen4exp", expert_count)


def test_qwen4exp_routing_only_widens_the_declared_architecture():
    with pytest.raises(InventoryError, match="explicit expert-range manifest"):
        _group_key("blk.7.ffn_gate_exps.weight", "qwen35", 256)


def test_every_measured_qwen4exp_block_tensor_is_inventoried():
    for suffix in QWEN4_MEASURED_SUFFIXES:
        kind = _group_key(f"blk.3.{suffix}", "qwen4exp", 256)[0]
        expected = "expert" if suffix.endswith("_exps.weight") else "dense"
        assert kind == expected, suffix
    assert len(QWEN4_MEASURED_SUFFIXES) == 43


def test_qwen4exp_expert_shards_declare_the_full_expert_range():
    tensors = [
        TensorInfo(name=name, offset=slot * 128, size=128, elements=32)
        for name, slot in QWEN4_FIXTURE_TENSORS
    ]
    shards = _shard_runs(
        "qwen4-35b-a3b-cpu",
        "qwen4exp",
        "model",
        "sha256:" + "b" * 64,
        tensors,
        expert_count=256,
    )
    experts = [shard for shard in shards if shard.kind == "moe_expert"]
    assert [len(shard.expert_ids) for shard in experts] == [256, 256, 256]
    assert {shard.layer_start for shard in experts} == {0, 1}
    assert all(shard.residency == "stream" and shard.evictable for shard in experts)


def test_lazy_per_layer_embedding_is_not_pinned_as_resident(tmp_path):
    manifest = build_manifest_from_gguf(
        [_qwen4_gguf(tmp_path)], name="qwen4-35b-a3b-cpu", context_tokens=64
    )["models"][0]
    by_first = {shard["metadata"]["first_tensor"]: shard for shard in manifest["shards"]}
    lazy = by_first["per_layer_token_embd.weight"]
    assert lazy["residency"] == "stream"
    assert lazy["evictable"] is True
    for name in ("token_embd.weight", "output.weight"):
        assert by_first[name]["residency"] == "resident"
        assert by_first[name]["evictable"] is False


def test_lazy_table_splits_a_pinned_core_run_at_its_boundary(tmp_path):
    path = _write_gguf(
        tmp_path,
        [
            ("token_embd.weight", [8, 4], 0, 0, 128),
            ("per_layer_token_embd.weight", [8, 4], 0, 128, 128),
            ("output.weight", [8, 4], 0, 256, 128),
        ],
        metadata_values=QWEN4_METADATA,
    )
    manifest = build_manifest_from_gguf(
        [path], name="qwen4-35b-a3b-cpu", context_tokens=64
    )["models"][0]
    by_first = {shard["metadata"]["first_tensor"]: shard for shard in manifest["shards"]}
    assert by_first["per_layer_token_embd.weight"]["residency"] == "stream"
    assert by_first["per_layer_token_embd.weight"]["evictable"] is True
    for name in ("token_embd.weight", "output.weight"):
        assert by_first[name]["residency"] == "resident"
        assert by_first[name]["evictable"] is False


def test_direct_gguf_inventory_measures_the_local_file(tmp_path):
    path = _qwen4_gguf(tmp_path)
    manifest = build_manifest_from_gguf(
        [path],
        name="qwen4-35b-a3b-cpu",
        context_tokens=64,
        quantization="UD-IQ2_XXS",
    )["models"][0]
    assert manifest["architecture"] == "qwen4exp"
    assert manifest["quantization"] == "UD-IQ2_XXS"
    assert manifest["parameter_count"] == 32 * len(QWEN4_FIXTURE_TENSORS)
    assert manifest["source_size_bytes"] == path.stat().st_size
    assert manifest["source_uri"] == f"file://{path.as_posix()}"
    assert manifest["metadata"]["source_path"] == str(path.resolve())
    assert manifest["metadata"]["inference_layer_digests"] == [manifest["source_digest"]]
    assert manifest["metadata"]["aggregate_inference_layer_size_bytes"] == path.stat().st_size
    assert manifest["source_digest"] == "sha256:" + hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
    assert manifest["context_tokens"] == 64
    assert manifest["kv_profile"]["bytes_per_token"] == 32
    dense = {
        shard["layer_start"]
        for shard in manifest["shards"]
        if shard["kind"] == "dense_layer" and shard["layer_start"] is not None
    }
    assert dense == {0, 1}


def test_direct_gguf_inventory_refuses_an_unmerged_split(tmp_path):
    path = _qwen4_gguf(tmp_path, extra_metadata=(("split.count", 4, 2), ("split.no", 4, 0)))
    with pytest.raises(InventoryError, match="merge the split"):
        build_manifest_from_gguf([path], name="qwen4-35b-a3b-cpu", context_tokens=64)


def test_direct_gguf_inventory_without_expert_count_leaves_experts_rejected(tmp_path):
    tensors = [
        TensorInfo(name=name, offset=slot * 128, size=128, elements=32)
        for name, slot in QWEN4_FIXTURE_TENSORS
    ]
    with pytest.raises(InventoryError, match="explicit expert-range manifest"):
        _shard_runs("qwen4-35b-a3b-cpu", "qwen4exp", "model", "sha256:" + "b" * 64, tensors)


def test_merging_an_inventory_entry_keeps_the_other_models(tmp_path):
    existing = tmp_path / "shard_manifest.yaml"
    existing.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "models": [{"name": "qwen38-27b-cpu"}, {"name": "llama31-8b-cpu"}],
            }
        ),
        encoding="utf-8",
    )
    merged = _merge_models(existing, [{"name": "llama31-8b-cpu", "updated": True}])
    assert [item["name"] for item in merged] == ["qwen38-27b-cpu", "llama31-8b-cpu"]
    assert merged[1]["updated"] is True


def test_merging_into_a_missing_file_only_keeps_the_new_models(tmp_path):
    assert _merge_models(tmp_path / "absent.yaml", [{"name": "a"}]) == [{"name": "a"}]
<<<<<<< HEAD
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
