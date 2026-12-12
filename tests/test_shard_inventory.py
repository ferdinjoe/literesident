# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

import hashlib
import struct
from pathlib import Path

import pytest
import yaml

from literesident.models.sharding import ShardCatalog
from scripts.apply_watermark import MARK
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
    read_gguf_tensors,
    write_manifest,
)

ROOT = Path(__file__).resolve().parents[1]


def _gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _write_gguf(tmp_path, tensors, *, alignment=None, metadata_values=()) -> Path:
    metadata = b""
    metadata_count = 0
    if alignment is not None:
        metadata = (
            _gguf_string("general.alignment")
            + struct.pack("<II", 4, alignment)
        )
        metadata_count = 1
    for key, value_type, value in metadata_values:
        encoded = _gguf_string(value) if value_type == 8 else struct.pack("<I", value)
        metadata += _gguf_string(key) + struct.pack("<I", value_type) + encoded
        metadata_count += 1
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


def test_generated_inventory_covers_every_installed_name_and_groups_aliases():
    catalog = ShardCatalog.load(ROOT / "config" / "shard_manifest.yaml")
    installed_names = sorted(
        name
        for manifest in catalog.manifests
        for name in manifest.metadata["installed_names"]
    )
    assert len(catalog.manifests) == 20
    assert len(installed_names) == 22
    assert len(set(installed_names)) == 22
    assert catalog.get("nemotron-mini:4b").architecture == "nemotron"
    assert catalog.get("param2-17b-a2-4b-cpu").architecture == "bailingmoe2"
    assert catalog.get("deepseek-r1:14b").architecture == "qwen2"
    assert catalog.get("gpt-oss:20b").architecture == "gpt-oss"
    assert catalog.get("twil-8b-cpu").architecture == "granite"
    assert catalog.get("twil-8b-cpu").digest == catalog.get(
        "hf.co/webAI-Official/TwIL-8B:Q4_K_M-balanced"
    ).digest
    assert catalog.get("qwen38-27b-cpu").digest == catalog.get(
        "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL"
    ).digest
    assert all(
        shard.provenance == "measured"
        for manifest in catalog.manifests
        for shard in manifest.shards
    )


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


# Measured from Param2-17B-A2.4B-Thinking-Q4_K_M.gguf on 2026-12-09: 292 tensors over 21
# blocks, 64 routed experts fused per projection, 2 shared experts as unstacked weights,
# and one leading dense block (bailingmoe2.leading_dense_block_count = 1) whose FFN triple
# only appears in blk.0.
PARAM2_MEASURED_SUFFIXES = (
    "attn_k_norm.weight",
    "attn_norm.weight",
    "attn_output.weight",
    "attn_q_norm.weight",
    "attn_qkv.weight",
    "exp_probs_b.bias",
    "ffn_down.weight",
    "ffn_down_exps.weight",
    "ffn_down_shexp.weight",
    "ffn_gate.weight",
    "ffn_gate_exps.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_shexp.weight",
    "ffn_norm.weight",
    "ffn_up.weight",
    "ffn_up_exps.weight",
    "ffn_up_shexp.weight",
)

PARAM2_METADATA = (
    ("general.architecture", 8, "bailingmoe2"),
    ("general.file_type", 4, 15),
    ("bailingmoe2.block_count", 4, 21),
    ("bailingmoe2.context_length", 4, 32768),
    ("bailingmoe2.expert_count", 4, 64),
    ("bailingmoe2.expert_used_count", 4, 6),
    ("bailingmoe2.attention.head_count", 4, 32),
    ("bailingmoe2.attention.head_count_kv", 4, 8),
    ("bailingmoe2.attention.key_length", 4, 64),
    ("bailingmoe2.attention.value_length", 4, 64),
)

# Ordered exactly as the converter wrote blk.1 in the real file (offsets 406,757,888 ->
# 953,328,896): the three routed stacks are separated by dense weights, so each becomes its
# own contiguous expert shard rather than one fused block.
PARAM2_FIXTURE_TENSORS = (
    ("token_embd.weight", 0),
    ("blk.0.attn_qkv.weight", 1),
    ("blk.0.ffn_gate.weight", 2),
    ("blk.0.ffn_down.weight", 3),
    ("blk.0.ffn_up.weight", 4),
    ("blk.1.attn_k_norm.weight", 5),
    ("blk.1.attn_norm.weight", 6),
    ("blk.1.attn_output.weight", 7),
    ("blk.1.attn_q_norm.weight", 8),
    ("blk.1.attn_qkv.weight", 9),
    ("blk.1.exp_probs_b.bias", 10),
    ("blk.1.ffn_down_exps.weight", 11),
    ("blk.1.ffn_down_shexp.weight", 12),
    ("blk.1.ffn_gate_exps.weight", 13),
    ("blk.1.ffn_gate_inp.weight", 14),
    ("blk.1.ffn_gate_shexp.weight", 15),
    ("blk.1.ffn_norm.weight", 16),
    ("blk.1.ffn_up_exps.weight", 17),
    ("blk.1.ffn_up_shexp.weight", 18),
    ("output.weight", 19),
)


def _param2_gguf(tmp_path):
    tensors = [
        (name, [8, 4], 0, slot * 128, 128) for name, slot in PARAM2_FIXTURE_TENSORS
    ]
    return _write_gguf(tmp_path, tensors, metadata_values=PARAM2_METADATA)


def test_declared_expert_range_routes_fused_bailingmoe2_experts():
    expected = ("expert", 1, tuple(range(64)))
    for suffix in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"):
        assert _group_key(f"blk.1.{suffix}", "bailingmoe2", 64) == expected, suffix


def test_every_measured_bailingmoe2_block_tensor_is_inventoried():
    for suffix in PARAM2_MEASURED_SUFFIXES:
        kind = _group_key(f"blk.1.{suffix}", "bailingmoe2", 64)[0]
        expected = "expert" if suffix.endswith("_exps.weight") else "dense"
        assert kind == expected, suffix
    assert len(PARAM2_MEASURED_SUFFIXES) == 17


def test_bailingmoe2_shared_experts_are_dense_not_expert():
    # "shexp" must not trip the fused-expert guard, which matches the substring "exp".
    for suffix in ("ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"):
        assert _group_key(f"blk.1.{suffix}", "bailingmoe2", 64)[0] == "dense", suffix


def test_bailingmoe2_routing_only_widens_the_declared_architecture():
    with pytest.raises(InventoryError, match="explicit expert-range manifest"):
        _group_key("blk.1.ffn_gate_exps.weight", "qwen35", 64)
    with pytest.raises(InventoryError, match="explicit expert-range manifest"):
        _group_key("blk.1.ffn_gate_exps.weight", "bailingmoe2", None)


def test_bailingmoe2_expert_shards_declare_the_full_expert_range():
    tensors = [
        TensorInfo(name=name, offset=slot * 128, size=128, elements=32)
        for name, slot in PARAM2_FIXTURE_TENSORS
    ]
    shards = _shard_runs(
        "param2-17b-a2-4b-cpu",
        "bailingmoe2",
        "model",
        "sha256:" + "c" * 64,
        tensors,
        expert_count=64,
    )
    experts = [shard for shard in shards if shard.kind == "moe_expert"]
    assert [shard.metadata["first_tensor"] for shard in experts] == [
        "blk.1.ffn_down_exps.weight",
        "blk.1.ffn_gate_exps.weight",
        "blk.1.ffn_up_exps.weight",
    ]
    assert [len(shard.expert_ids) for shard in experts] == [64, 64, 64]
    assert [shard.layer_start for shard in experts] == [1, 1, 1]
    assert all(shard.residency == "stream" and shard.evictable for shard in experts)


def test_bailingmoe2_kv_profile_comes_from_declared_geometry(tmp_path):
    path = _param2_gguf(tmp_path)
    manifest = build_manifest_from_gguf(
        [path], name="param2-17b-a2-4b-cpu", context_tokens=32768
    )["models"][0]
    assert manifest["architecture"] == "bailingmoe2"
    # 21 blocks x 8 KV heads x (64 + 64) x f16, all four factors read from the header.
    assert manifest["kv_profile"]["bytes_per_token"] == 21 * 8 * 128 * 2
    assert manifest["kv_profile"]["context_tokens"] == 32768
    dense_layers = {
        shard["layer_start"]
        for shard in manifest["shards"]
        if shard["kind"] == "dense_layer" and shard["layer_start"] is not None
    }
    assert dense_layers == {0, 1}


def test_dense_table_outranks_the_expert_name_guard():
    # A name listed as dense is a measured declaration; the guard only stops guessed ranges.
    assert _group_key("blk.1.exp_probs_b.bias", "bailingmoe2", 64) == ("dense", 1, ())
    # Unlisted expert-looking names still refuse, for a declared and an undeclared arch alike.
    for architecture in ("bailingmoe2", "qwen35"):
        with pytest.raises(InventoryError, match="explicit expert-range manifest"):
            _group_key("blk.1.ffn_hidden_exps.weight", architecture, 64)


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


NEMOTRON_MEASURED_SUFFIXES = (
    "attn_k.weight",
    "attn_norm.bias",
    "attn_norm.weight",
    "attn_output.weight",
    "attn_q.weight",
    "attn_v.weight",
    "ffn_down.weight",
    "ffn_norm.bias",
    "ffn_norm.weight",
    "ffn_up.weight",
)

# Mirrors the nemotron-mini:4b Ollama blob read on 2026-12-07: 32 blocks, 24 attention
# heads, 8 KV heads, 3,072 wide, 4,096 native context.
NEMOTRON_METADATA = (
    ("general.architecture", 8, "nemotron"),
    ("general.file_type", 4, 15),
    ("nemotron.block_count", 4, 32),
    ("nemotron.context_length", 4, 4096),
    ("nemotron.attention.head_count", 4, 24),
    ("nemotron.attention.head_count_kv", 4, 8),
    ("nemotron.embedding_length", 4, 3072),
)


def _nemotron_gguf(tmp_path):
    tensors = [("token_embd.weight", [8, 4], 0, 0, 128)]
    slot = 1
    for layer in range(32):
        for suffix in NEMOTRON_MEASURED_SUFFIXES:
            tensors.append((f"blk.{layer}.{suffix}", [8, 4], 0, slot * 128, 128))
            slot += 1
    tensors.append(("output.weight", [8, 4], 0, slot * 128, 128))
    return _write_gguf(tmp_path, tensors, metadata_values=NEMOTRON_METADATA)


def test_every_measured_nemotron_block_tensor_is_inventoried():
    for suffix in NEMOTRON_MEASURED_SUFFIXES:
        assert _group_key(f"blk.3.{suffix}", "nemotron")[0] == "dense", suffix
    assert len(NEMOTRON_MEASURED_SUFFIXES) == 10


def test_nemotron_does_not_assume_a_fused_attention_projection():
    with pytest.raises(InventoryError, match="unrecognized block tensor"):
        _group_key("blk.3.attn_qkv.weight", "nemotron")


def test_nemotron_kv_geometry_is_derived_from_head_counts(tmp_path):
    manifest = build_manifest_from_gguf(
        [_nemotron_gguf(tmp_path)], name="nemotron-mini:4b", context_tokens=4096
    )["models"][0]
    assert manifest["architecture"] == "nemotron"
    assert manifest["context_tokens"] == 4096
    assert manifest["kv_profile"]["bytes_per_token"] == 131072
    streams = [shard for shard in manifest["shards"] if shard["residency"] == "stream"]
    assert {shard["layer_start"] for shard in streams} == set(range(32))
    by_first = {shard["metadata"]["first_tensor"]: shard for shard in manifest["shards"]}
    for name in ("token_embd.weight", "output.weight"):
        assert by_first[name]["residency"] == "resident"
        assert by_first[name]["evictable"] is False


# Read off the webAI-Official/TwIL-8B Q4_K_M-balanced GGUF on 2026-12-12: 40 blocks, 363
# tensors, 9 per block, 4,096 wide with 32 attention heads, 8 KV heads and a 131,072 native
# window.  Granite carries no per-block bias of any kind.
GRANITE_MEASURED_SUFFIXES = (
    "attn_k.weight",
    "attn_norm.weight",
    "attn_output.weight",
    "attn_q.weight",
    "attn_v.weight",
    "ffn_down.weight",
    "ffn_gate.weight",
    "ffn_norm.weight",
    "ffn_up.weight",
)

GRANITE_METADATA = (
    ("general.architecture", 8, "granite"),
    ("general.file_type", 4, 15),
    ("granite.block_count", 4, 40),
    ("granite.context_length", 4, 131072),
    ("granite.attention.head_count", 4, 32),
    ("granite.attention.head_count_kv", 4, 8),
    ("granite.embedding_length", 4, 4096),
)


def _granite_gguf(tmp_path):
    tensors = [("token_embd.weight", [8, 4], 0, 0, 128)]
    slot = 1
    for layer in range(40):
        for suffix in GRANITE_MEASURED_SUFFIXES:
            tensors.append((f"blk.{layer}.{suffix}", [8, 4], 0, slot * 128, 128))
            slot += 1
    tensors.append(("output.weight", [8, 4], 0, slot * 128, 128))
    return _write_gguf(tmp_path, tensors, metadata_values=GRANITE_METADATA)


def test_every_measured_granite_block_tensor_is_inventoried():
    for suffix in GRANITE_MEASURED_SUFFIXES:
        assert _group_key(f"blk.7.{suffix}", "granite")[0] == "dense", suffix
    assert len(GRANITE_MEASURED_SUFFIXES) == 9


def test_granite_declares_no_attention_bias():
    with pytest.raises(InventoryError, match="unrecognized block tensor"):
        _group_key("blk.7.attn_q.bias", "granite")


def test_granite_kv_geometry_is_derived_from_head_counts(tmp_path):
    manifest = build_manifest_from_gguf(
        [_granite_gguf(tmp_path)], name="twil-8b-cpu", context_tokens=4096
    )["models"][0]
    assert manifest["architecture"] == "granite"
    # The blob's native window is 131,072 tokens; the budget clamps to what was asked.
    assert manifest["context_tokens"] == 4096
    # 40 layers x 8 KV heads x (128 + 128) x 2 bytes, with 4,096 / 32 derived head width.
    assert manifest["kv_profile"]["bytes_per_token"] == 163840
    streams = [shard for shard in manifest["shards"] if shard["residency"] == "stream"]
    assert {shard["layer_start"] for shard in streams} == set(range(40))
    assert all(shard["kind"] == "dense_layer" for shard in streams)
    by_first = {shard["metadata"]["first_tensor"]: shard for shard in manifest["shards"]}
    for name in ("token_embd.weight", "output.weight"):
        assert by_first[name]["residency"] == "resident"
        assert by_first[name]["evictable"] is False


# Read off the gpt-oss:20b Ollama blob on 2026-12-07: 24 blocks, 459 tensors, of which 19
# per block.  Three of the block projections hold all 32 routed experts fused together.
GPT_OSS_MEASURED_DENSE_SUFFIXES = (
    "attn_k.bias",
    "attn_k.weight",
    "attn_norm.weight",
    "attn_output.bias",
    "attn_output.weight",
    "attn_q.bias",
    "attn_q.weight",
    "attn_sinks.weight",
    "attn_v.bias",
    "attn_v.weight",
    "ffn_gate_inp.bias",
    "ffn_gate_inp.weight",
    "post_attention_norm.weight",
)

GPT_OSS_MEASURED_EXPERT_SUFFIXES = (
    "ffn_down_exps.bias",
    "ffn_down_exps.weight",
    "ffn_gate_exps.bias",
    "ffn_gate_exps.weight",
    "ffn_up_exps.bias",
    "ffn_up_exps.weight",
)

GPT_OSS_METADATA = (
    ("general.architecture", 8, "gpt-oss"),
    ("general.file_type", 4, 4),
    ("gpt-oss.block_count", 4, 24),
    ("gpt-oss.context_length", 4, 131072),
    ("gpt-oss.expert_count", 4, 32),
    ("gpt-oss.expert_used_count", 4, 4),
    ("gpt-oss.attention.head_count", 4, 64),
    ("gpt-oss.attention.head_count_kv", 4, 8),
    ("gpt-oss.attention.key_length", 4, 64),
    ("gpt-oss.attention.value_length", 4, 64),
    ("gpt-oss.embedding_length", 4, 2880),
)


def _gpt_oss_gguf(tmp_path):
    tensors = [("token_embd.weight", [8, 4], 0, 0, 128)]
    slot = 1
    for layer in range(24):
        for suffix in GPT_OSS_MEASURED_DENSE_SUFFIXES + GPT_OSS_MEASURED_EXPERT_SUFFIXES:
            tensors.append((f"blk.{layer}.{suffix}", [8, 4], 0, slot * 128, 128))
            slot += 1
    tensors.append(("output.weight", [8, 4], 0, slot * 128, 128))
    return _write_gguf(tmp_path, tensors, metadata_values=GPT_OSS_METADATA)


def test_every_measured_gpt_oss_block_tensor_is_inventoried():
    for suffix in GPT_OSS_MEASURED_DENSE_SUFFIXES:
        assert _group_key(f"blk.3.{suffix}", "gpt-oss", 32)[0] == "dense", suffix
    expected_expert = ("expert", 3, tuple(range(32)))
    for suffix in GPT_OSS_MEASURED_EXPERT_SUFFIXES:
        assert _group_key(f"blk.3.{suffix}", "gpt-oss", 32) == expected_expert, suffix
    assert len(GPT_OSS_MEASURED_DENSE_SUFFIXES) == 13
    assert len(GPT_OSS_MEASURED_EXPERT_SUFFIXES) == 6


def test_gpt_oss_fused_experts_stay_fail_closed_without_a_declared_count():
    with pytest.raises(InventoryError, match="explicit expert-range manifest"):
        _group_key("blk.3.ffn_gate_exps.weight", "gpt-oss", None)


def test_gpt_oss_declares_no_dense_block_mlp(tmp_path):
    # The measured blob keeps 19 block tensors, so a bmlp projection is not assumed here.
    with pytest.raises(InventoryError, match="unrecognized block tensor"):
        _group_key("blk.3.bmlp_gate_up.weight", "gpt-oss", 32)


def test_gpt_oss_inventory_routes_every_fused_expert_shard(tmp_path):
    manifest = build_manifest_from_gguf(
        [_gpt_oss_gguf(tmp_path)],
        name="gpt-oss:20b",
        context_tokens=4096,
        quantization="MXFP4",
    )["models"][0]
    assert manifest["architecture"] == "gpt-oss"
    assert manifest["quantization"] == "MXFP4"
    assert manifest["context_tokens"] == 4096
    assert manifest["kv_profile"]["bytes_per_token"] == 49152
    experts = [shard for shard in manifest["shards"] if shard["kind"] == "moe_expert"]
    assert len(experts) == 24
    assert all(len(shard["expert_ids"]) == 32 for shard in experts)
    assert all(shard["residency"] == "stream" and shard["evictable"] for shard in experts)
    dense_layers = {
        shard["layer_start"]
        for shard in manifest["shards"]
        if shard["kind"] == "dense_layer" and shard["layer_start"] is not None
    }
    assert dense_layers == set(range(24))


def test_gpt_oss_falls_back_to_the_file_type_without_a_quantization_label(tmp_path):
    # The measured 13 GB blob carries general.file_type = 4 and no general.quantization
    # string, so the MXFP4 name in config/shard_manifest.yaml comes from --quantization.
    manifest = build_manifest_from_gguf(
        [_gpt_oss_gguf(tmp_path)], name="gpt-oss:20b", context_tokens=4096
    )["models"][0]
    assert manifest["quantization"] == "gguf-file-type-4"


def test_write_manifest_restatement_keeps_the_watermark(tmp_path):
    # ``yaml.safe_dump`` emits no comment, so a plain rewrite of
    # config/shard_manifest.yaml dropped the attribution the whole-tree watermark
    # test requires. The writer, not the operator, has to restore it.
    target = tmp_path / "shard_manifest.yaml"
    write_manifest(target, {"schema_version": 1, "models": []})
    text = target.read_text(encoding="utf-8")
    assert MARK in text
    assert text.index(MARK) < text.index("schema_version")
    assert yaml.safe_load(text) == {"schema_version": 1, "models": []}


