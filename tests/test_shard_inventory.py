import struct
from pathlib import Path

import pytest

from literesident.models.sharding import ShardCatalog
from scripts.inventory_shards import (
    InventoryError,
    _blob_path,
    _group_key,
    _kv_profile,
    _tensor_size,
    read_gguf_tensors,
)

ROOT = Path(__file__).resolve().parents[1]


def _gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _write_gguf(tmp_path, tensors, *, alignment=None) -> Path:
    metadata = b""
    metadata_count = 0
    if alignment is not None:
        metadata = (
            _gguf_string("general.alignment")
            + struct.pack("<II", 4, alignment)
        )
        metadata_count = 1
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


def test_generated_inventory_covers_every_installed_name_and_groups_aliases():
    catalog = ShardCatalog.load(ROOT / "config" / "shard_manifest.yaml")
    installed_names = sorted(
        name
        for manifest in catalog.manifests
        for name in manifest.metadata["installed_names"]
    )
    assert len(catalog.manifests) == 13
    assert len(installed_names) == 14
    assert len(set(installed_names)) == 14
    assert catalog.get("qwen38-27b-cpu").digest == catalog.get(
        "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL"
    ).digest
    assert all(
        shard.provenance == "measured"
        for manifest in catalog.manifests
        for shard in manifest.shards
    )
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
