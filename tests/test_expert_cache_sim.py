# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Tests for the offline expert-cache model.

The simulator is the evidence behind the leasing go/no-go, so these tests pin the parts a
prediction is built from: the trace byte layout, the GGUF geometry walk, LRU eviction order,
the arithmetic from bytes per token to a tokens/s ceiling.
"""

import collections
import io
import json
import struct
from dataclasses import asdict
from pathlib import Path

import pytest

from scripts import expert_cache_sim as sim
from scripts.expert_cache_sim import (
    DEFAULT_NVME_MIB_S,
    DEFAULT_VOLUME_MIB_S,
    GIB,
    MIB,
    ExpertGeometry,
    RoutingRecord,
    TraceFormatError,
    crosscheck_traces,
    gguf_layer_bytes,
    main,
    read_gguf_tensors,
    read_trace,
    simulate,
    token_events,
    write_trace,
)

KB = 1024


def routing_record(step: int, layer: int, ids: list[int]) -> RoutingRecord:
    """One id per token, which is what a decode step looks like."""
    return RoutingRecord(step=step, layer=layer, n_tokens=len(ids), n_used=1, ids=tuple(ids))


def trace_file(path: Path, task: str, ids: list[int], expert_bytes: int = KB) -> Path:
    geometry = [
        ExpertGeometry(0, "blk.0.ffn_gate_exps.weight", 39, 4, expert_bytes, expert_bytes * 4)
    ]
    write_trace(path, task, geometry, [routing_record(0, 0, ids)])
    return path


# ------------------------------------------------------------------------------- trace format


def test_trace_round_trips_geometry_and_ids(tmp_path):
    path = trace_file(tmp_path / "a.lret", "lesson planning", [1, 3, 0, 3])
    trace = read_trace(path)
    assert trace.task == "lesson planning"
    assert trace.source == str(path)
    assert trace.layers() == [0]
    assert trace.expert_bytes_per_layer() == {0: KB}
    assert trace.n_expert_per_layer() == {0: 4}
    assert [r.ids for r in trace.records] == [(1, 3, 0, 3)]


def test_trace_reader_rejects_a_foreign_magic(tmp_path):
    path = tmp_path / "bad.lret"
    path.write_bytes(b"GGUF" + b"\0" * 64)
    with pytest.raises(TraceFormatError, match="not an LRET"):
        read_trace(path)


def test_trace_reader_rejects_an_unknown_version(tmp_path):
    path = tmp_path / "v2.lret"
    path.write_bytes(b"LRET" + struct.pack("<III", 7, 0, 1))
    with pytest.raises(TraceFormatError, match="unsupported trace version 7"):
        read_trace(path)


def test_trace_reader_rejects_unknown_flags(tmp_path):
    path = tmp_path / "flags.lret"
    path.write_bytes(b"LRET" + struct.pack("<III", sim.TRACE_VERSION, 0, 4))
    with pytest.raises(TraceFormatError, match="unsupported trace flags"):
        read_trace(path)


def test_trace_reader_rejects_a_torn_record(tmp_path):
    path = tmp_path / "torn.lret"
    write_trace(
        path, "qa",
        [ExpertGeometry(0, "blk.0.ffn_gate_exps.weight", 39, 4, KB, KB * 4)],
        [routing_record(0, 0, [1, 2])],
    )
    raw = path.read_bytes()
    path.write_bytes(raw[:-1])  # drop one id byte
    with pytest.raises(TraceFormatError, match="torn id data"):
        read_trace(path)


def test_trace_reader_rejects_an_unknown_record_kind(tmp_path):
    path = tmp_path / "kind.lret"
    path.write_bytes(
        b"LRET" + struct.pack("<IIII", sim.TRACE_VERSION, 0, 1, 99)
    )  # last u32 is the record kind
    with pytest.raises(TraceFormatError, match="unknown record kind 99"):
        read_trace(path)


def test_trace_reader_rejects_a_geometry_record_that_is_not_an_even_stride(tmp_path):
    path = tmp_path / "ragged.lret"
    name = b"blk.0.ffn_gate_exps.weight"
    path.write_bytes(
        b"LRET"
        + struct.pack("<III", sim.TRACE_VERSION, 0, 1)
        + struct.pack("<III", sim.RECORD_GEOMETRY, 0, len(name))
        + name
        + struct.pack("<IIQQ", 39, 4, 1000, 4001)
    )
    with pytest.raises(TraceFormatError, match="not a whole number"):
        read_trace(path)


def test_trace_reader_rejects_a_trace_without_geometry(tmp_path):
    path = tmp_path / "empty.lret"
    write_trace(path, "qa", [], [])
    with pytest.raises(TraceFormatError, match="no geometry records"):
        read_trace(path)


def test_token_events_splits_a_prefill_record_per_token(tmp_path):
    record = RoutingRecord(step=0, layer=3, n_tokens=2, n_used=2, ids=(1, 2, 3, 4))
    trace = _written(
        [ExpertGeometry(3, "blk.3.ffn_gate_exps.weight", 39, 8, KB, KB * 8)],
        [record], tmp_path / "prefill.lret",
    )
    events = token_events(trace)
    assert [(e.layer, e.experts) for e in events] == [(3, (1, 2)), (3, (3, 4))]


def _written(geometry, records, tmp: Path) -> sim.ExpertTrace:
    """Round-trip through the real byte layout, which is what the reader must accept."""
    write_trace(tmp, "scratch", geometry, records)
    return read_trace(tmp)


def _geometry_trace(tmp_path: Path, expert_bytes: int) -> sim.ExpertTrace:
    return _written(
        [ExpertGeometry(0, "blk.0.ffn_gate_exps.weight", 39, 4, expert_bytes, expert_bytes * 4)],
        [routing_record(0, 0, [0])],
        tmp_path / "geo.lret",
    )


# ---------------------------------------------------------------------------------- cache LRU


def test_capacity_zero_misses_everything(tmp_path):
    trace = read_trace(trace_file(tmp_path / "a.lret", "qa", [0, 1, 2, 3]))
    row = simulate([trace], capacity_bytes=0, expert_bytes_per_layer={0: KB})[0]
    assert (row.tokens, row.accesses, row.misses) == (4, 4, 4)
    assert row.model_hit_rate == 0.0
    assert row.model_miss_bytes_per_token == 4 * KB / 4


def test_a_cache_larger_than_the_working_set_only_misses_cold_experts(tmp_path):
    trace = read_trace(trace_file(tmp_path / "a.lret", "qa", [0, 1, 2, 0, 1, 2]))
    row = simulate([trace], capacity_bytes=4 * KB, expert_bytes_per_layer={0: KB})[0]
    assert row.misses == 3
    assert row.model_hit_rate == pytest.approx(0.5)
    assert row.resident_bytes == 3 * KB


def test_lru_evicts_the_least_recently_used_block(tmp_path):
    # ids 0,1,0,1,2 with room for two blocks: 0 and 1 are both hot, so 2 displaces 0's slot
    trace = read_trace(trace_file(tmp_path / "a.lret", "qa", [0, 1, 0, 1, 2]))
    row = simulate([trace], capacity_bytes=2 * KB, expert_bytes_per_layer={0: KB})[0]
    assert (row.accesses, row.misses) == (5, 3)
    assert row.model_hit_rate == pytest.approx(2 / 5, abs=1e-6)
    assert row.model_miss_bytes_per_token == pytest.approx(3 * KB / 5)
    assert row.resident_bytes == 2 * KB


def test_a_cyclic_working_set_one_block_too_small_never_hits(tmp_path):
    trace = read_trace(trace_file(tmp_path / "a.lret", "qa", [0, 1, 2, 0, 1, 2]))
    row = simulate([trace], capacity_bytes=2 * KB, expert_bytes_per_layer={0: KB})[0]
    assert row.model_hit_rate == 0.0
    assert row.resident_bytes == 2 * KB


def test_bytes_per_token_adds_the_unavoidable_layer_bytes(tmp_path):
    trace = read_trace(trace_file(tmp_path / "a.lret", "qa", [0, 1, 0, 1]))
    row = simulate(
        [trace], capacity_bytes=2 * KB, expert_bytes_per_layer={0: KB},
        fixed_bytes_per_token=7 * KB,
    )[0]
    assert row.model_miss_bytes_per_token == pytest.approx(2 * KB / 4)
    assert row.model_bytes_per_token == pytest.approx(2 * KB / 4 + 7 * KB)


def test_throughput_is_a_ceiling_divided_from_the_measured_byte_path(tmp_path):
    trace = read_trace(trace_file(tmp_path / "a.lret", "qa", [0, 1, 0, 1]))
    row = simulate(
        [trace], capacity_bytes=0, expert_bytes_per_layer={0: KB},
        fixed_bytes_per_token=3 * KB, volume_mib_s=100.0, nvme_mib_s=1000.0,
    )[0]
    assert row.model_tokens_per_s_volume == pytest.approx(
        round(100.0 * MIB / row.model_bytes_per_token, 4)
    )
    assert row.model_tokens_per_s_nvme == pytest.approx(
        round(1000.0 * MIB / row.model_bytes_per_token, 4)
    )


def test_throughput_is_unbounded_when_no_bytes_have_to_come_off_disk(tmp_path):
    first = read_trace(trace_file(tmp_path / "a.lret", "doc-qa", [0, 0, 0]))
    again = read_trace(trace_file(tmp_path / "b.lret", "doc-qa", [0, 0, 0]))
    row = simulate(
        [first, again], capacity_bytes=KB, expert_bytes_per_layer={0: KB}, shared_cache=True
    )[1]
    assert row.misses == 0
    assert row.model_bytes_per_token == 0
    assert row.model_tokens_per_s_volume is None
    assert row.model_tokens_per_s_nvme is None


def test_page_granularity_rounds_each_lease_up(tmp_path):
    trace = read_trace(trace_file(tmp_path / "a.lret", "qa", [0, 1], expert_bytes=4_406_400))
    row = simulate(
        [trace], capacity_bytes=8 * KB, expert_bytes_per_layer={0: 4_406_400}, page_bytes=4096
    )[0]
    assert row.model_miss_bytes_per_token == pytest.approx(2 * 4_407_296 / 2)
    assert 4_406_400 % 4096 != 0  # the real gpt-oss stride is not page aligned


def test_layers_without_geometry_do_not_create_accesses(tmp_path):
    trace = read_trace(trace_file(tmp_path / "a.lret", "qa", [0, 1]))
    row = simulate([trace], capacity_bytes=4 * KB, expert_bytes_per_layer={7: KB})[0]
    assert row.accesses == 0
    assert row.model_hit_rate == 0.0


def test_unknown_policy_is_an_error(tmp_path):
    trace = read_trace(trace_file(tmp_path / "a.lret", "qa", [0]))
    with pytest.raises(ValueError, match="unknown policy"):
        simulate([trace], capacity_bytes=KB, policy="fifo")


# --------------------------------------------------------------------------- multi-trace replay


def test_separate_caches_each_start_cold(tmp_path):
    a = read_trace(trace_file(tmp_path / "a.lret", "doc-qa", [0, 1, 0, 1]))
    b = read_trace(trace_file(tmp_path / "b.lret", "lesson-planning", [0, 1, 0, 1]))
    rows = simulate([a, b], capacity_bytes=2 * KB, expert_bytes_per_layer={0: KB})
    assert [row.task for row in rows] == ["doc-qa", "lesson-planning"]
    assert all(row.misses == 2 for row in rows)


def test_shared_cache_carries_a_warm_set_into_the_next_task(tmp_path):
    a = read_trace(trace_file(tmp_path / "a.lret", "doc-qa", [0, 1, 0, 1]))
    b = read_trace(trace_file(tmp_path / "b.lret", "tamil-english", [0, 1, 0, 1]))
    rows = simulate([a, b], capacity_bytes=2 * KB, expert_bytes_per_layer={0: KB},
                    shared_cache=True)
    assert rows[0].misses == 2
    assert rows[1].misses == 0
    assert rows[1].model_hit_rate == pytest.approx(1.0)


def test_task_affinity_beats_plain_lru_when_tasks_alternate(tmp_path):
    a_ids, b_ids = [0, 1], [2, 3]
    traces = []
    for index, (task, ids) in enumerate([("a", a_ids), ("b", b_ids)] * 2):
        traces.append(read_trace(trace_file(tmp_path / f"{task}{index}.lret", task, ids)))
    by_policy = {
        policy: simulate(traces, capacity_bytes=3 * KB, expert_bytes_per_layer={0: KB},
                         policy=policy, shared_cache=True)
        for policy in ("lru", "lru_affinity")
    }
    plain = sum(row.misses for row in by_policy["lru"])
    sticky = sum(row.misses for row in by_policy["lru_affinity"])
    assert plain == 8
    assert sticky == 6


# ------------------------------------------------------------------------------- gguf geometry


def _pad(n: int, alignment: int) -> int:
    return -(-n // alignment) * alignment


def _gguf_string(value: str) -> bytes:
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def _gguf_kv(key: str, value_type: int, value) -> bytes:
    out = _gguf_string(key) + struct.pack("<I", value_type)
    if value_type == sim.GGUF_STRING:
        out += _gguf_string(value)
    elif value_type == 4:
        out += struct.pack("<I", value)
    elif value_type == 5:
        out += struct.pack("<i", value)
    elif value_type == 2:
        out += struct.pack("<H", value)
    elif value_type == 7:
        out += struct.pack("<?", value)
    else:  # pragma: no cover - the helper is only used with the types above
        raise AssertionError(f"unsupported KV type {value_type}")
    return out


def build_gguf(
    path: Path, tensors, meta=(), *, dim_fmt: str = "<Q", alignment: int = 32, tail: int = 0
) -> None:
    """Write a shard-shaped GGUF: tensors back to back, offsets as this fork records them."""
    body = io.BytesIO()
    body.write(b"GGUF")
    body.write(struct.pack("<I", 3))
    body.write(struct.pack("<Q", len(tensors)))
    body.write(struct.pack("<Q", len(meta)))
    for key, value_type, value in meta:
        body.write(_gguf_kv(key, value_type, value))

    offset = 0
    for name, dims, ggml_type, size in tensors:
        body.write(_gguf_string(name))
        body.write(struct.pack("<I", len(dims)))
        for dim in dims:
            body.write(struct.pack(dim_fmt, dim))
        body.write(struct.pack("<I", ggml_type))
        body.write(struct.pack("<Q", offset))
        offset += size

    data_start = _pad(body.tell(), alignment)
    body.write(b"\0" * (data_start - body.tell()))
    body.write(b"\0" * (offset + tail))
    path.write_bytes(body.getvalue())


MOE_TENSORS = [
    ("blk.0.attn_norm.weight", (16,), 0, 64),
    ("blk.0.ffn_gate_exps.weight", (16, 16, 4), 39, 4096),
    ("blk.0.ffn_down_exps.weight", (16, 16, 4), 39, 4096),
    ("blk.0.ffn_gate_exps.bias", (16, 4), 0, 1024),
]


def test_read_gguf_tensors_walks_this_forks_int64_dims(tmp_path):
    path = tmp_path / "model.gguf-00002-of-00003.gguf"
    build_gguf(path, MOE_TENSORS, meta=[("gpt-oss.expert_count", 4, 32)])
    shard = read_gguf_tensors(path)
    assert shard.meta["gpt-oss.expert_count"] == 32
    by_name = {t.name: t for t in shard.tensors}
    assert by_name["blk.0.ffn_gate_exps.weight"].dims == (16, 16, 4)
    # sizes come from consecutive offsets, so a stacked tensor reports its real span
    assert by_name["blk.0.ffn_gate_exps.weight"].offset == 64
    assert by_name["blk.0.ffn_gate_exps.weight"].size_bytes == 4096
    assert by_name["blk.0.ffn_gate_exps.bias"].offset == 8256
    # the last tensor runs to the end of the data section, not to the end of the file
    assert by_name["blk.0.ffn_gate_exps.bias"].size_bytes == 1024


def test_read_gguf_tensors_also_reads_upstream_uint32_dims(tmp_path):
    path = tmp_path / "upstream.gguf"
    build_gguf(path, MOE_TENSORS, dim_fmt="<I")
    shard = read_gguf_tensors(path)
    assert [t.name for t in shard.tensors][:2] == [
        "blk.0.attn_norm.weight", "blk.0.ffn_gate_exps.weight",
    ]


def test_read_gguf_tensors_rejects_a_file_that_is_not_gguf(tmp_path):
    path = tmp_path / "junk.gguf"
    path.write_bytes(b"NOTGGUF" + b"\0" * 200)
    with pytest.raises(ValueError, match="not a GGUF file"):
        read_gguf_tensors(path)


def test_layer_bytes_splits_routed_from_always_streamed(tmp_path):
    path = tmp_path / "layer.gguf"
    build_gguf(path, MOE_TENSORS)
    layers = gguf_layer_bytes([read_gguf_tensors(path)])
    layer = layers[0]
    assert layer.n_expert == 4
    assert layer.routed_bytes == 4096 + 4096 + 1024
    assert layer.expert_bytes == 1024 + 1024 + 256  # weights and bias all split by 4
    # fixed bytes are the whole shard file minus the expert stack, so the header and tensor
    # table count as unavoidable too, exactly as they do for a real layer shard
    assert layer.fixed_bytes == path.stat().st_size - layer.routed_bytes == 384
    assert layer.tensors == (
        "blk.0.ffn_down_exps.weight", "blk.0.ffn_gate_exps.bias", "blk.0.ffn_gate_exps.weight",
    )


def test_layer_bytes_ignores_a_tensor_whose_last_axis_is_not_the_expert_count(tmp_path):
    path = tmp_path / "odd.gguf"
    build_gguf(path, [
        ("blk.0.ffn_gate_exps.weight", (16, 16, 4), 39, 4096),
        ("blk.0.ffn_up_exps.weight", (4, 16), 39, 256),  # expert axis not last
    ])
    layer = gguf_layer_bytes([read_gguf_tensors(path)])[0]
    assert layer.n_expert == 16  # the widest last axis seen
    assert layer.expert_bytes == 256 // 16


def test_layer_bytes_refuses_a_ragged_expert_stack(tmp_path):
    path = tmp_path / "ragged.gguf"
    build_gguf(path, [("blk.0.ffn_gate_exps.weight", (16, 16, 4), 39, 4095)])
    with pytest.raises(ValueError, match="not a whole number of 4 experts"):
        gguf_layer_bytes([read_gguf_tensors(path)])


def test_layer_bytes_refuses_a_layer_split_over_two_files(tmp_path):
    first = tmp_path / "a.gguf"
    second = tmp_path / "b.gguf"
    build_gguf(first, [("blk.0.ffn_gate_exps.weight", (16, 16, 4), 39, 4096)])
    build_gguf(second, [("blk.0.ffn_up_exps.weight", (16, 16, 4), 39, 4096)])
    with pytest.raises(ValueError, match="layer 0 appears in two shard files"):
        gguf_layer_bytes([read_gguf_tensors(first), read_gguf_tensors(second)])


def test_dense_profile_yields_no_layers(tmp_path):
    path = tmp_path / "dense.gguf"
    build_gguf(path, [("blk.0.ffn_down.weight", (16, 16), 0, 1024)])
    assert gguf_layer_bytes([read_gguf_tensors(path)]) == {}


# ------------------------------------------------------------------------------ cross-checking


def test_crosscheck_accepts_matching_strides(tmp_path):
    path = tmp_path / "model.gguf"
    build_gguf(path, [("blk.0.ffn_gate_exps.weight", (16, 16, 4), 39, 4096)])
    shards = [read_gguf_tensors(path)]
    trace = _geometry_trace(tmp_path, 1024)
    assert crosscheck_traces([trace], shards) == []


def test_crosscheck_reports_a_stride_disagreement(tmp_path):
    path = tmp_path / "model.gguf"
    build_gguf(path, [("blk.0.ffn_gate_exps.weight", (16, 16, 4), 39, 4096)])
    trace = _geometry_trace(tmp_path, 999)
    problems = crosscheck_traces([trace], [read_gguf_tensors(path)])
    assert len(problems) == 1
    assert "stride is 999 in the trace and 1024 in the GGUF" in problems[0]


def test_crosscheck_reports_a_tensor_missing_from_the_artifact(tmp_path):
    path = tmp_path / "model.gguf"
    build_gguf(path, [("blk.0.attn_norm.weight", (16,), 0, 64)])
    problems = crosscheck_traces([_geometry_trace(tmp_path, 1024)], [read_gguf_tensors(path)])
    assert problems and "is not in the artifact" in problems[0]


# ---------------------------------------------------------------------------------------- CLI


def test_main_prints_a_prediction_disclaimer(tmp_path, capsys):
    trace = trace_file(tmp_path / "a.lret", "doc-qa", [0, 1, 2, 0])
    assert main(["--trace", str(trace), "--capacities", "0,1"]) == 0
    out = capsys.readouterr().out
    assert "MODEL OUTPUT, NOT MEASUREMENTS" in out
    assert "doc-qa" in out
    assert out.count("lru_affinity") == 2  # one row per capacity


def test_main_requires_a_trace(tmp_path, capsys):
    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert excinfo.value.code == 2


def test_main_warns_when_a_trace_has_geometry_but_no_selections(tmp_path, capsys):
    # this is what a hook that matched no evaluated node produces, and it must not read as a
    # perfect cache result
    trace = _written(
        [ExpertGeometry(0, "blk.0.ffn_gate_exps.weight", 39, 4, KB, KB * 4)],
        [], tmp_path / "geometry-only.lret",
    )
    assert main(["--trace", trace.source, "--policies", "lru"]) == 0
    captured = capsys.readouterr()
    assert "no routing records" in captured.err
    assert "accesses" not in captured.out  # the table still prints, with zeros
    assert "0.00%" in captured.out


def test_main_dump_geometry_needs_a_manifest(tmp_path, capsys):
    assert main(["--dump-geometry"]) == 2
    assert "needs a MoE profile" in capsys.readouterr().err


def test_main_dump_geometry_prints_measured_bytes(tmp_path, capsys):
    gguf = tmp_path / "model.gguf-00002-of-00003.gguf"
    build_gguf(gguf, MOE_TENSORS, meta=[("gpt-oss.expert_used_count", 4, 4)])
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"files": [{"path": gguf.name, "bytes": gguf.stat().st_size}]}),
        encoding="utf-8",
    )
    assert main(["--dump-geometry", "--manifest", str(manifest)]) == 0
    out = capsys.readouterr().out
    assert "blk" not in out  # geometry is reported as numbers, not as a tensor dump
    assert "stacked experts" in out
    assert "top-4 experts" in out


def test_main_writes_json_and_csv_and_crosschecks(tmp_path, capsys):
    gguf = tmp_path / "model.gguf"
    build_gguf(gguf, [("blk.0.ffn_gate_exps.weight", (16, 16, 4), 39, 4096)])
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": [{"path": gguf.name}]}), encoding="utf-8")
    trace = _geometry_trace(tmp_path, 4096)  # deliberately wrong: whole tensor, not one expert
    out_json = tmp_path / "rows.json"
    out_csv = tmp_path / "rows.csv"
    assert main([
        "--trace", trace.source, "--manifest", str(manifest), "--capacities", "1",
        "--policies", "lru", "--json", str(out_json), "--csv", str(out_csv),
    ]) == 0
    assert "cross-check" in capsys.readouterr().err
    rows = json.loads(out_json.read_text(encoding="utf-8"))
    assert rows[0]["capacity_bytes"] == GIB
    assert rows[0]["model_hit_rate"] == 0.0
    header = out_csv.read_text(encoding="utf-8").splitlines()[0]
    assert header.startswith("task,policy,capacity_bytes")


def test_default_throughputs_are_the_measured_byte_paths():
    assert DEFAULT_VOLUME_MIB_S == pytest.approx(40.7)
    assert DEFAULT_NVME_MIB_S == pytest.approx(4586.7)


# --------------------------------------------------------------------- synthesised routing


def _moe_shards(tmp_path, name="model.gguf-00002-of-00003.gguf"):
    path = tmp_path / name
    build_gguf(path, MOE_TENSORS, meta=[("gpt-oss.expert_used_count", 4, 4)])
    return [read_gguf_tensors(path)]


def test_synthesize_trace_carries_the_measured_geometry(tmp_path):
    shards = _moe_shards(tmp_path)
    trace = sim.synthesize_trace("doc", shards, tokens=3, model="zipf")
    assert [g.name for g in trace.geometry] == [
        "blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight", "blk.0.ffn_gate_exps.bias",
    ]
    assert [g.expert_bytes for g in trace.geometry] == [1024, 1024, 256]
    assert trace.expert_bytes_per_layer()[0] == 2304
    assert trace.n_expert_per_layer() == {0: 4}
    assert len(trace.records) == 3  # one step per token, one layer here
    assert all(r.n_used == 4 and len(r.ids) == 4 for r in trace.records)
    assert all(len(set(r.ids)) == r.n_used for r in trace.records)  # no expert picked twice
    assert all(0 <= i < 4 for r in trace.records for i in r.ids)
    assert trace.task.startswith("synthetic:zipf:")


def test_synthesize_trace_is_a_byte_round_trip_and_crosschecks(tmp_path):
    shards = _moe_shards(tmp_path)
    trace = sim.synthesize_trace("doc", shards, tokens=2, model="uniform", seed=7)
    path = tmp_path / "synthetic.lret"
    write_trace(path, trace.task, trace.geometry, trace.records)
    assert sim.crosscheck_traces([read_trace(path)], shards) == []


def test_synthesize_is_seeded_so_a_table_can_be_reproduced(tmp_path):
    shards = _moe_shards(tmp_path)
    a = sim.synthesize_trace("doc", shards, tokens=4, model="zipf", seed=1)
    b = sim.synthesize_trace("doc", shards, tokens=4, model="zipf", seed=1)
    c = sim.synthesize_trace("doc", shards, tokens=4, model="zipf", seed=2)
    assert [r.ids for r in a.records] == [r.ids for r in b.records]
    assert [r.ids for r in a.records] != [r.ids for r in c.records]


def test_synthesize_temporal_routing_beats_uniform_hits(tmp_path):
    # half of a temporal token's picks carry over, so a cache no larger than one token's working
    # set should hit more often than under routing with no locality at all
    shards = _moe_shards(tmp_path)
    rows = {}
    for model in ("uniform", "temporal"):
        trace = sim.synthesize_trace("doc", shards, tokens=24, model=model, seed=3, n_used=2)
        rows[model] = sim.simulate(
            [trace], capacity_bytes=2*2304, policy="lru",
            expert_bytes_per_layer=trace.expert_bytes_per_layer(),
        )[0]
    assert rows["uniform"].model_hit_rate < rows["temporal"].model_hit_rate


def test_synthesize_task_affinity_prefers_a_fixed_subset(tmp_path):
    shards = _moe_shards(tmp_path)
    trace = sim.synthesize_trace("doc", shards, tokens=40, model="task_affine", seed=5, n_used=1)
    counts = collections.Counter(r.ids[0] for r in trace.records)
    # 25% of 4 experts is preferred for 75% of the picks, so two experts should dominate
    top = sorted(counts.values(), reverse=True)[:2]
    assert sum(top) > sum(sorted(counts.values(), reverse=True)[2:])


def test_synthesize_rejects_bad_inputs(tmp_path):
    shards = _moe_shards(tmp_path)
    with pytest.raises(ValueError, match="unknown routing model"):
        sim.synthesize_trace("doc", shards, tokens=1, model="bernoulli")
    dense = tmp_path / "dense.gguf"
    build_gguf(dense, [("blk.0.ffn_gate_weight.weight", (16, 16), 0, 256)])
    with pytest.raises(ValueError, match="no stacked expert tensors"):
        sim.synthesize_trace("doc", [read_gguf_tensors(dense)], tokens=1)
    with pytest.raises(ValueError, match="expert_used_count"):
        path = tmp_path / "nokv.gguf"
        build_gguf(path, MOE_TENSORS)
        sim.synthesize_trace("doc", [read_gguf_tensors(path)], tokens=1)


def test_main_synthesizes_a_sweep_without_a_capture(tmp_path, capsys):
    gguf = tmp_path / "model.gguf-00002-of-00003.gguf"
    build_gguf(gguf, MOE_TENSORS, meta=[("gpt-oss.expert_used_count", 4, 2)])
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"files": [{"path": gguf.name, "bytes": gguf.stat().st_size}]}),
        encoding="utf-8",
    )
    assert main([
        "--manifest", str(manifest), "--synthesize", "document-qa:temporal",
        "--capacities", "0.001", "--policies", "lru", "--synth-tokens", "12",
    ]) == 0
    out = capsys.readouterr().out
    assert "generated, not traced" in out
    assert "cannot be leased away" in out
    # format_row clips the label at 18 columns, but it still says the row was generated
    assert "synthetic:temporal" in out


def test_main_synthesize_needs_a_manifest(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--synthesize", "document-qa:zipf"])
    assert excinfo.value.code == 2
    assert "needs --manifest" in capsys.readouterr().err


def test_main_skips_a_trace_that_recorded_nothing(tmp_path, capsys):
    """A dense capture is a valid file and an unusable input: say so, and fail rather than lie."""
    path = tmp_path / "dense.lret"
    write_trace(path, "dense-noop", [], [])
    with pytest.raises(SystemExit) as excinfo:  # nothing readable is a hard stop
        main(["--trace", str(path), "--capacities", "1"])
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "skipped" in err
    assert "no geometry records" in err


def test_main_replays_the_traces_it_can_read(tmp_path, capsys):
    good = trace_file(tmp_path / "good.lret", "qa", [0, 1, 0, 1])
    empty = tmp_path / "dense.lret"
    write_trace(empty, "dense-noop", [], [])
    assert main(["--trace", str(empty), "--trace", str(good), "--capacities", "1",
                 "--policies", "lru"]) == 0
    captured = capsys.readouterr()
    assert "skipped" in captured.err
    assert "qa" in captured.out


# ------------------------------------------------------------------- lru_hotset: pinned experts
#
# The golden rows below are hand-derived from the eviction rules, not copied from a run: they are
# what the two pre-existing policies must still print now that a third policy exists.


def _ids_trace(tmp_path, ids, task="qa", expert_bytes=KB):
    return read_trace(trace_file(tmp_path / f"{task}.lret", task, ids, expert_bytes))


def test_three_policies_are_advertised_and_hotset_is_opt_in():
    assert sim.POLICIES == ("lru", "lru_affinity", "lru_hotset")


def test_lru_golden_row_is_unchanged_by_the_hotset_work(tmp_path):
    trace = _ids_trace(tmp_path, [0, 1, 0, 2, 0, 1, 0, 2])
    row = simulate(
        [trace], capacity_bytes=2 * KB, policy="lru", expert_bytes_per_layer={0: KB},
        fixed_bytes_per_token=512,
    )[0]
    assert (row.tokens, row.accesses, row.misses) == (8, 8, 5)
    assert row.model_hit_rate == pytest.approx(3 / 8)
    assert row.model_miss_bytes_per_token == pytest.approx(640.0)
    assert row.model_bytes_per_token == pytest.approx(1152.0)
    assert row.resident_bytes == 2 * KB
    assert row.hotset_pinned_blocks == 0  # nothing is pinned outside the hot-set policy


def test_lru_affinity_golden_row_is_unchanged_for_a_single_task(tmp_path):
    # one task owns every block, so affinity's "evict another task first" rule falls back to LRU
    trace = _ids_trace(tmp_path, [0, 1, 0, 2, 0, 1, 0, 2])
    row = simulate(
        [trace], capacity_bytes=2 * KB, policy="lru_affinity", expert_bytes_per_layer={0: KB},
        fixed_bytes_per_token=512,
    )[0]
    assert (row.accesses, row.misses) == (8, 5)
    assert row.model_hit_rate == pytest.approx(3 / 8)
    assert row.model_bytes_per_token == pytest.approx(1152.0)
    assert row.hotset_pinned_blocks == 0


def test_hotset_pinned_blocks_survive_lru(tmp_path):
    # expert 0 is the warm-up's only clear winner, then the tail cycles through 1-3 often enough
    # that plain LRU always throws it away before it is needed again
    trace = _ids_trace(tmp_path, [0, 1, 2, 3, 0, 1, 2, 0, 0, 0])
    kwargs = dict(capacity_bytes=2 * KB, expert_bytes_per_layer={0: KB})
    plain = simulate([trace], policy="lru", **kwargs)[0]
    pinned = simulate([trace], policy="lru_hotset", **kwargs)[0]
    assert pinned.model_hit_rate > plain.model_hit_rate
    assert pinned.hotset_pinned_blocks == 1
    assert plain.hotset_pinned_blocks == 0


def test_expert_usage_counts_only_the_warm_up_prefix():
    events = [sim.TokenEvent(0, (expert,)) for expert in (0, 0, 0, 1)]
    counts = sim.expert_usage(events, {0: KB}, 0.5)
    assert counts == {0: {0: 2}}  # int(4 * 0.5) == 2 events, both expert 0


def test_expert_usage_skips_layers_without_geometry():
    events = [sim.TokenEvent(0, (0,)), sim.TokenEvent(7, (3,))]
    assert sim.expert_usage(events, {0: KB}, 1.0) == {0: {0: 1}}


def test_hotset_pins_split_the_budget_evenly_across_layers():
    counts = {0: {0: 5, 1: 4}, 1: {0: 5, 1: 4}}
    pins = sim.hotset_pins(counts, {0: KB, 1: KB}, 4 * KB, pin_fraction=0.5)
    # half of 4 KiB over two layers is 1 KiB each: exactly the top expert of every layer
    assert pins == frozenset({(0, 0), (1, 0)})


def test_hotset_pins_break_ties_on_the_lower_expert_id():
    counts = {0: {3: 1, 2: 1, 1: 1, 0: 1}}
    assert sim.hotset_pins(counts, {0: KB}, 2 * KB, pin_fraction=0.5) == frozenset({(0, 0)})


def test_hotset_pins_nothing_when_a_block_cannot_fit_the_pin_budget():
    counts = {0: {0: 9, 1: 9}}
    assert sim.hotset_pins(counts, {0: KB}, KB, pin_fraction=0.5) == frozenset()


def test_hotset_ignores_layers_the_trace_never_selected():
    counts = {0: {0: 4}, 9: {3: 4}}
    assert sim.hotset_pins(counts, {0: KB}, 4 * KB, pin_fraction=1.0) == frozenset({(0, 0)})


def test_a_zero_warm_up_makes_hotset_reproduce_lru_exactly(tmp_path):
    traces = [_ids_trace(tmp_path, [0, 1, 2, 0, 3, 1, 0, 2], task="qa")]
    plain = simulate(traces, capacity_bytes=2 * KB, policy="lru",
                     expert_bytes_per_layer={0: KB})[0]
    learned = simulate(traces, capacity_bytes=2 * KB, policy="lru_hotset",
                       expert_bytes_per_layer={0: KB}, hotset_warmup=0.0)[0]
    assert asdict(learned)["model_hit_rate"] == asdict(plain)["model_hit_rate"]
    assert learned.model_bytes_per_token == plain.model_bytes_per_token
    assert learned.resident_bytes == plain.resident_bytes
    assert learned.hotset_pinned_blocks == 0


def test_hotset_beats_lru_when_two_tasks_share_one_usage_table(tmp_path):
    first = _ids_trace(tmp_path, [0, 0, 0, 0], task="doc-qa")
    second = _ids_trace(tmp_path, [1, 2, 0, 1, 2, 0, 1, 2], task="tamil-qa")
    plain = simulate([first, second], capacity_bytes=2 * KB, policy="lru",
                     expert_bytes_per_layer={0: KB}, shared_cache=True)[1]
    learned = simulate([first, second], capacity_bytes=2 * KB, policy="lru_hotset",
                       expert_bytes_per_layer={0: KB}, shared_cache=True)[1]
    assert plain.model_hit_rate == pytest.approx(0.0)
    assert learned.model_hit_rate == pytest.approx(0.5)
    assert learned.hotset_pinned_blocks == 2  # expert 0 was hot for the first task only


# ------------------------------------------------------------------------ router lookahead


def _two_layer_trace(tmp_path):
    geometry = [
        ExpertGeometry(0, "blk.0.ffn_gate_exps.weight", 39, 4, KB, KB * 4),
        ExpertGeometry(1, "blk.1.ffn_gate_exps.weight", 39, 4, KB, KB * 4),
    ]
    records = [
        RoutingRecord(step=0, layer=0, n_tokens=1, n_used=2, ids=(0, 1)),
        RoutingRecord(step=0, layer=1, n_tokens=1, n_used=2, ids=(1, 2)),
        RoutingRecord(step=1, layer=0, n_tokens=1, n_used=2, ids=(0, 1)),
        RoutingRecord(step=1, layer=1, n_tokens=1, n_used=2, ids=(2, 3)),
    ]
    return _written(geometry, records, tmp_path / "lookahead.lret")


def test_lookahead_reports_both_predictability_ceilings(tmp_path):
    row = sim.lookahead_stats(_two_layer_trace(tmp_path))
    assert (row.frames, row.layers) == (2, 2)
    # layer 1's four picks across two tokens include one expert layer 0 also chose
    assert (row.cross_layer_hits, row.cross_layer_total) == (1, 4)
    # against the previous token, three of the four picks were already selected at that layer
    assert (row.cross_token_hits, row.cross_token_total) == (3, 4)
    assert row.cross_layer_rate == pytest.approx(0.25)
    assert row.cross_token_rate == pytest.approx(0.75)
    assert row.as_row()["model_cross_token_rate"] == pytest.approx(0.75)


def test_lookahead_of_a_trace_without_routing_is_zero_not_an_error(tmp_path):
    trace = _written(
        [ExpertGeometry(0, "blk.0.ffn_gate_exps.weight", 39, 4, KB, KB * 4)], [],
        tmp_path / "none.lret",
    )
    row = sim.lookahead_stats(trace)
    assert (row.frames, row.cross_layer_total, row.cross_token_total) == (0, 0, 0)
    assert (row.cross_layer_rate, row.cross_token_rate) == (0.0, 0.0)


def test_token_frames_splits_a_prefill_record_into_one_frame_per_token(tmp_path):
    trace = _written(
        [ExpertGeometry(0, "blk.0.ffn_gate_exps.weight", 39, 4, KB, KB * 4)],
        [RoutingRecord(step=0, layer=0, n_tokens=2, n_used=2, ids=(1, 2, 3, 4))],
        tmp_path / "prefill.lret",
    )
    assert sim.token_frames(trace) == [{0: (1, 2)}, {0: (3, 4)}]


def _uniform_baseline_shards(tmp_path):
    """A two-layer MoE artifact: cross-layer lookahead needs at least two layers to exist."""
    path = tmp_path / "two-layer.gguf"
    build_gguf(path, MOE_TENSORS + [
        ("blk.1.ffn_gate_exps.weight", (16, 16, 4), 39, 4096),
        ("blk.1.ffn_down_exps.weight", (16, 16, 4), 39, 4096),
    ], meta=[("gpt-oss.expert_used_count", 4, 2)])
    return [read_gguf_tensors(path)]


def test_uniform_lookahead_sits_at_the_chance_baseline(tmp_path):
    # top-2 of 4 experts picked at random: a lookahead learns nothing, so both ceilings ~= 0.5
    shards = _uniform_baseline_shards(tmp_path)
    row = sim.lookahead_stats(
        sim.synthesize_trace("doc", shards, tokens=200, model="uniform", seed=11, n_used=2))
    assert row.layers == 2
    assert abs(row.cross_layer_rate - 0.5) < 0.08
    assert abs(row.cross_token_rate - 0.5) < 0.08


def test_temporal_routing_is_what_a_next_token_prefetch_could_hit(tmp_path):
    shards = _uniform_baseline_shards(tmp_path)
    rows = {
        model: sim.lookahead_stats(
            sim.synthesize_trace("doc", shards, tokens=60, model=model, seed=2, n_used=2))
        for model in ("uniform", "zipf", "task_affine", "temporal")
    }
    assert rows["temporal"].cross_token_rate > rows["uniform"].cross_token_rate
    assert rows["zipf"].cross_layer_rate > rows["uniform"].cross_layer_rate


def test_lookahead_summary_groups_by_model_and_by_workload(tmp_path):
    shards = _moe_shards(tmp_path)
    rows = [
        sim.lookahead_stats(
            sim.synthesize_trace(task, shards, tokens=6, model=model, seed=4, n_used=1))
        for task in ("document-qa", "lesson-plan")
        for model in ("uniform", "zipf")
    ]
    assert {sim.lookahead_group(row) for row in rows} == {"uniform", "zipf"}
    assert {sim.lookahead_workload(row) for row in rows} == {"document-qa", "lesson-plan"}
    by_model = sim.summarize_lookahead(rows)
    assert sum(v[1] for v in by_model.values()) == sum(r.cross_layer_total for r in rows)
    assert set(sim.summarize_lookahead(rows, sim.lookahead_workload)) == {
        "document-qa", "lesson-plan"}


def test_lookahead_group_of_a_capture_is_labelled_traced(tmp_path):
    row = sim.lookahead_stats(_ids_trace(tmp_path, [0, 1], task="document-qa"))
    assert sim.lookahead_group(row) == "traced"
    assert sim.lookahead_workload(row) == "document-qa"


# --------------------------------------------------------------------------------------- CLI


def test_main_defaults_do_not_run_the_hotset_policy(tmp_path, capsys):
    trace = trace_file(tmp_path / "a.lret", "qa", [0, 1, 2, 0])
    assert main(["--trace", str(trace), "--capacities", "1"]) == 0
    out = capsys.readouterr().out
    assert "lru_hotset" not in out
    assert "lru_affinity" in out


def test_main_prints_hotset_rows_when_named(tmp_path, capsys):
    trace = trace_file(tmp_path / "a.lret", "qa", [0, 1, 2, 3, 0, 1, 2, 0, 0, 0])
    assert main(["--trace", str(trace), "--capacities", "0.000002", "--policies",
                 "lru,lru_hotset"]) == 0
    out = capsys.readouterr().out
    assert "lru_hotset" in out
    assert out.count("lru_affinity") == 0


def _comparable(rows):
    """Cache rows minus the two columns a policy name and a pin table are allowed to change."""
    return [{k: v for k, v in row.items() if k not in ("policy", "hotset_pinned_blocks")}
            for row in rows]


def test_main_pin_fraction_zero_makes_hotset_print_lru_rows(tmp_path, capsys):
    trace = trace_file(tmp_path / "a.lret", "qa", [0, 1, 2, 3, 0, 1, 2, 0, 0, 0])
    plain = tmp_path / "plain.json"
    pinned = tmp_path / "pinned.json"
    assert main(["--trace", str(trace), "--capacities", "0.000002", "--policies", "lru",
                 "--json", str(plain)]) == 0
    assert main(["--trace", str(trace), "--capacities", "0.000002", "--policies", "lru_hotset",
                 "--hotset-pin-fraction", "0", "--json", str(pinned)]) == 0
    assert json.loads(pinned.read_text(encoding="utf-8"))[0]["hotset_pinned_blocks"] == 0
    assert _comparable(json.loads(pinned.read_text(encoding="utf-8"))) == _comparable(
        json.loads(plain.read_text(encoding="utf-8")))


def test_main_lookahead_prints_both_axes(tmp_path, capsys):
    gguf = tmp_path / "model.gguf-00002-of-00003.gguf"
    build_gguf(gguf, MOE_TENSORS, meta=[("gpt-oss.expert_used_count", 4, 2)])
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"files": [{"path": gguf.name, "bytes": gguf.stat().st_size}]}),
        encoding="utf-8",
    )
    assert main([
        "--manifest", str(manifest), "--synthesize", "document-qa:zipf",
        "--synthesize", "lesson-plan:temporal", "--capacities", "0.000002",
        "--policies", "lru", "--lookahead", "--synth-tokens", "8",
    ]) == 0
    out = capsys.readouterr().out
    assert "ROUTER-LOOKAHEAD PREDICTABILITY" in out
    assert "layer->layer" in out and "token->token" in out
    assert "routing model" in out and "workload" in out
    assert "zipf" in out and "temporal" in out


def test_main_without_lookahead_prints_no_predictability_table(tmp_path, capsys):
    trace = trace_file(tmp_path / "a.lret", "qa", [0, 1, 0, 1])
    assert main(["--trace", str(trace), "--capacities", "1", "--policies", "lru"]) == 0
    assert "ROUTER-LOOKAHEAD" not in capsys.readouterr().out

