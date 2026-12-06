import asyncio
import json
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest

<<<<<<< HEAD
from qwencpu.config import ConfigError, RollingMemorySettings, load_settings
from qwencpu.memory import (
=======
from literesident.config import ConfigError, RollingMemorySettings, load_settings
from literesident.memory import (
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    CompactionError,
    CompactionRequiredError,
    CompactionResult,
    ConservativeTokenCounter,
    ContextBudgetError,
    ContextBuilder,
    ExtractiveCompactor,
    LexicalRetrievalBridge,
    LocalResidentCompactor,
    LongGenerationController,
    ProtectedContextOverflowError,
    QualityChecker,
    QualityRejectedError,
    RetrievalError,
    RetrievedChunk,
    RollingWindow,
    TokenBudgetManager,
    TokenizerTokenCounter,
    TranscriptCorruptError,
    TranscriptEntry,
    TranscriptError,
    TranscriptStore,
)
<<<<<<< HEAD
from qwencpu.memory.rolling_memory import _SessionLease
from qwencpu.models.base import FinishReason, GenerationResult, GenerationStats
from qwencpu.models.context import fit_to_context
=======
from literesident.memory.rolling_memory import _SessionLease
from literesident.models.base import FinishReason, GenerationResult, GenerationStats
from literesident.models.context import fit_to_context
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)

ROOT = Path(__file__).resolve().parents[1]
COUNTER = ConservativeTokenCounter()


def memory_settings(**overrides):
    values = {
        "context_tokens": 4096,
        "output_reserve_tokens": 1200,
        "recent_window_tokens": 1200,
        "digest_token_limit": 400,
        "retrieval_token_limit": 800,
        "compaction_trigger_ratio": 0.80,
        "max_transcript_file_mb": 500,
        "embedding_batch_size": 32,
        "summarizer": "extractive",
    }
    values.update(overrides)
    return RollingMemorySettings(**values)


def make_entry(
    session_id="session-a",
    role="assistant",
    text="Remember the launch constraint.",
    *,
    type="message",
    metadata=None,
    entry_id=None,
):
    values = {
        "session_id": session_id,
        "role": role,
        "type": type,
        "text": text,
        "token_count": COUNTER.count(text),
        "metadata": metadata or {},
    }
    if entry_id is not None:
        values["id"] = entry_id
    return TranscriptEntry(**values)


class ScriptedResident:
    def __init__(self, responses, *, context_tokens=4096, system_prompt="Local system prompt."):
        self.responses = list(responses)
        self.requests = []
        self.settings = SimpleNamespace(
            resident_model=SimpleNamespace(
                context_tokens=context_tokens,
                system_prompt=system_prompt,
            ),
            project_paths=SimpleNamespace(memory_dir=Path("unused")),
        )

    async def generate(self, prompt, **options):
        self.requests.append({"prompt": prompt, **options})
        if not self.responses:
            raise AssertionError("scripted resident received an unexpected generation call")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if isinstance(response, GenerationResult):
            return response
        text, finish_reason, tokens = response
        return GenerationResult(
            text=text,
            finish_reason=finish_reason,
            stats=GenerationStats(
                model="scripted-local",
                backend="fake",
                prompt_tokens=COUNTER.count(prompt),
                completion_tokens=tokens,
                token_counts="estimated",
                total_latency_s=0.1,
                tokens_per_second=tokens / 0.1,
                backend_tokens_per_second=tokens / 0.1,
            ),
        )


class FixedRetrieval:
    def __init__(self, chunks=()):
        self.chunks = tuple(chunks)
        self.indexed = []

    async def index(self, entries):
        self.indexed.extend(entries)

    async def retrieve(self, query, *, session_id, token_limit, exclude_ids=()):
        return tuple(chunk for chunk in self.chunks if chunk.token_count <= token_limit)


def fixed_chunk(
    source_id="source-1", text="The launch deadline is 2030-05-01.", session_id="session-a"
):
    return RetrievedChunk(
        source_id=source_id,
        session_id=session_id,
        text=text,
        token_count=COUNTER.count(text),
        score=1.0,
        role="tool",
        type="tool_result",
    )


def _hold_session_lease(root, ready, release):
    async def run():
        store = TranscriptStore(root)
        async with _SessionLease(store.session_lease_path("shared")):
            ready.set()
            if not release.wait(10):
                raise TimeoutError("test lease was not released")

    asyncio.run(run())


def test_rolling_memory_defaults_and_memory_directory(settings):
    assert settings.rolling_memory.context_tokens == 4096
    assert settings.rolling_memory.output_reserve_tokens == 1200
    assert settings.rolling_memory.recent_window_tokens == 1200
    assert settings.rolling_memory.digest_token_limit == 400
    assert settings.rolling_memory.retrieval_token_limit == 800
    assert settings.rolling_memory.compaction_trigger_ratio == 0.80
    assert settings.rolling_memory.max_transcript_file_mb == 500
    assert settings.rolling_memory.embedding_batch_size == 32
    assert settings.project_paths.memory_dir == ROOT / "data" / "memory"


def test_rolling_memory_environment_override():
    settings = load_settings(
        ROOT / "config" / "settings.yaml",
<<<<<<< HEAD
        environ={"QWENCPU__ROLLING_MEMORY__DIGEST_TOKEN_LIMIT": "300"},
=======
        environ={"LITERESIDENT__ROLLING_MEMORY__DIGEST_TOKEN_LIMIT": "300"},
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    )
    assert settings.rolling_memory.digest_token_limit == 300


def test_output_reserve_below_twenty_five_percent_is_rejected():
    with pytest.raises(ConfigError, match="at least 25%"):
        load_settings(
            ROOT / "config" / "settings.yaml",
<<<<<<< HEAD
            environ={"QWENCPU__ROLLING_MEMORY__OUTPUT_RESERVE_TOKENS": "1023"},
=======
            environ={"LITERESIDENT__ROLLING_MEMORY__OUTPUT_RESERVE_TOKENS": "1023"},
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
        )


def test_rolling_context_cannot_exceed_resident_context():
    with pytest.raises(ConfigError, match="cannot exceed resident_model.context_tokens"):
        load_settings(
            ROOT / "config" / "settings.yaml",
<<<<<<< HEAD
            environ={"QWENCPU__RESIDENT_MODEL__CONTEXT_TOKENS": "2048"},
=======
            environ={"LITERESIDENT__RESIDENT_MODEL__CONTEXT_TOKENS": "2048"},
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
        )


def test_conservative_counter_is_more_conservative_than_four_characters():
    assert COUNTER.count("abcdef") == 6
    assert COUNTER.count("世界") == 8
    assert COUNTER.count("") == 0
    assert COUNTER.count_message("user", "abcdef") > COUNTER.count("abcdef")


def test_actual_tokenizer_adapter_uses_local_encode():
    class FakeTokenizer:
        def encode(self, text, add_special_tokens=False):
            return list(range(len(text)))

        def apply_chat_template(self, messages, **options):
            return [0] * sum(len(message["content"]) for message in messages)

    counter = TokenizerTokenCounter(FakeTokenizer())
    assert counter.count("abcd") == 4
    assert counter.count_messages([SimpleNamespace(role="user", content="abcd")]) == 4


def test_transcript_append_is_immutable_inspectable_and_session_isolated(tmp_path):
    store = TranscriptStore(tmp_path)
    first = store.append(
        "session-a",
        role="user",
        text="Use 2030-05-01.",
        parent_ids=("parent-1",),
        embedding_id="embed-1",
        metadata={"essential": True},
    )
    store.append("session-b", role="assistant", text="Other session.")
    loaded = store.read_session("session-a")
    assert loaded == [first]
    assert loaded[0].token_count == COUNTER.count(loaded[0].text)
    assert loaded[0].parent_ids == ("parent-1",)
    assert loaded[0].embedding_id == "embed-1"
    assert store.status("session-a").entries == 1
    assert store.status("session-b").entries == 1
    assert len(list(tmp_path.glob("*.jsonl"))) == 2


def test_transcript_session_ids_are_hashed_not_used_as_paths(tmp_path):
    store = TranscriptStore(tmp_path)
    store.append("../escape", role="user", text="safe")
    assert store.read_session("../escape")[0].session_id == "../escape"
    assert all("escape" not in path.name for path in tmp_path.iterdir())
    assert not (tmp_path.parent / "escape").exists()


def test_transcript_rotates_without_deleting_prior_segments(tmp_path):
    store = TranscriptStore(tmp_path, max_file_mb=0.0005)
    for index in range(5):
        store.append("rotate", role="assistant", text=f"Record {index}: " + "x" * 120)
    status = store.status("rotate")
    assert status.segments >= 2
    assert status.entries == 5
    assert [entry.text[:8] for entry in store.read_session("rotate")] == [
        f"Record {index}" for index in range(5)
    ]


def test_malformed_transcript_fails_closed(tmp_path):
    store = TranscriptStore(tmp_path)
    store.append("broken", role="user", text="valid")
    path = next(tmp_path.glob("*.jsonl"))
    path.write_bytes(b"{not-json}\n")
    with pytest.raises(TranscriptCorruptError, match="invalid transcript record"):
        store.read_session("broken")


def test_rejected_chunks_remain_in_raw_transcript_but_not_active_memory(tmp_path):
    store = TranscriptStore(tmp_path)
    accepted = store.append("quality", role="assistant", text="accepted")
    rejected = store.append(
        "quality", role="assistant", text="rejected", metadata={"accepted": False}
    )
    assert [entry.id for entry in store.read_session("quality")] == [accepted.id, rejected.id]
    assert [entry.id for entry in store.accepted_entries("quality")] == [accepted.id]
    assert store.status("quality").rejected_entries == 1


def test_concurrent_appends_do_not_interleave_jsonl(tmp_path):
    store = TranscriptStore(tmp_path)

    def append(index):
        return store.append("threads", role="assistant", text=f"message-{index}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        entries = list(pool.map(append, range(20)))
    loaded = store.read_session("threads")
    assert len(loaded) == 20
    assert {entry.id for entry in loaded} == {entry.id for entry in entries}
    assert all(json.loads(line) for line in next(tmp_path.glob("*.jsonl")).read_text().splitlines())


def test_budget_reserves_output_and_compacts_before_hard_limit():
    manager = TokenBudgetManager(memory_settings())
    assert manager.budget.prompt_budget_tokens == 2896
    assert manager.budget.compaction_threshold_tokens == 2316
    assert manager.output_tokens() == 1200
    assert manager.should_compact(2316)
    assert not manager.should_compact(2315)
    with pytest.raises(ContextBudgetError, match="exceeds"):
        manager.output_tokens(1201)


def test_window_protects_constraints_and_latest_user(tmp_path):
    store = TranscriptStore(tmp_path)
    window = RollingWindow(store)
    window.load("window")
    constraint = make_entry(
        session_id="window",
        role="tool",
        text="The launch budget must not exceed 100 GB.",
        metadata={"constraint": True},
    )
    old = make_entry(session_id="window", text="Old background detail. " * 100)
    user = make_entry(session_id="window", role="user", text="Finish the launch plan.")
    assistant = make_entry(session_id="window", text="The launch plan is in progress.")
    for entry in (constraint, old, user, assistant):
        store.append_entry(entry)
        window.append(entry)
    selection = window.fit(200)
    selected = {item.id for item in selection.items}
    assert {constraint.id, user.id, assistant.id} <= selected
    assert old.id not in selected
    assert old.id in {entry.id for entry in selection.queued_entries}


def test_window_uses_bounded_assistant_tail_instead_of_full_output(tmp_path):
    store = TranscriptStore(tmp_path)
    window = RollingWindow(store)
    window.load("tail")
    user = make_entry(session_id="tail", role="user", text="Write the launch report.")
    assistant = make_entry(session_id="tail", text=("launch detail sentence. " * 200))
    for entry in (user, assistant):
        store.append_entry(entry)
        window.append(entry)
    selection = window.fit(300)
    tail = next(item for item in selection.items if item.id == assistant.id)
    assert tail.excerpt
    assert tail.token_count <= 300
    assert "external memory" in tail.text
    assert tail.text != assistant.text


def test_window_refuses_oversized_current_instruction(tmp_path):
    store = TranscriptStore(tmp_path)
    window = RollingWindow(store)
    window.load("oversized")
    user = make_entry(session_id="oversized", role="user", text="Launch " * 1000)
    store.append_entry(user)
    window.append(user)
    with pytest.raises(ProtectedContextOverflowError, match="protected recent context"):
        window.fit(100)


def test_window_restores_digest_and_compacted_ids(tmp_path):
    store = TranscriptStore(tmp_path)
    window = RollingWindow(store)
    window.load("restore")
    old = make_entry(session_id="restore", text="Old launch note.")
    store.append_entry(old)
    window.append(old)
    window.fit(1)
    result = CompactionResult("Launch remains open.", 8, (old.id,), "test")
    digest_entry = store.append(
        "restore",
        role="summary",
        type="summary",
        text=result.digest,
        metadata={"kind": "digest", "covered_entry_ids": [old.id]},
    )
    window.mark_compacted([old.id], digest_entry)
    restored = RollingWindow(store)
    restored.load("restore")
    assert restored.digest == result.digest
    assert restored.active_entries == ()
    assert restored.digest_entry_id == digest_entry.id


def test_extractive_compactor_enforces_limit_and_preserves_constraints():
    async def run():
        compactor = ExtractiveCompactor(COUNTER)
        entry = make_entry(
            role="user",
            text=(
                "The user goal is a launch report. The deadline is 2030-05-01. "
                "The budget must never exceed 100 GB. An open question is the venue."
            ),
            metadata={"essential": True},
        )
        result = await compactor.compact("Prior decision: local-first.", [entry], 80)
        assert result.token_count <= 80
        assert "2030-05-01" in result.digest
        assert "must never exceed 100 GB" in result.digest
        assert result.source_ids == (entry.id,)

    asyncio.run(run())


def test_extractive_compactor_refuses_impossible_essential_digest():
    async def run():
        entry = make_entry(
            role="user",
            text="The non-negotiable constraint is " + "x" * 500,
            metadata={"essential": True},
        )
        with pytest.raises(CompactionError, match="digest token limit"):
            await ExtractiveCompactor(COUNTER).compact("", [entry], 20)

    asyncio.run(run())


def test_local_compactor_uses_bounded_local_resident_calls(tmp_path):
    resident = ScriptedResident(
        [(f"Merged digest {index}.", FinishReason.STOP, 20) for index in range(10)]
    )
    compactor = LocalResidentCompactor(resident, COUNTER)
    entries = [make_entry(text=("launch evidence sentence. " * 300)) for _ in range(3)]

    async def run():
        return await compactor.compact("", entries, 100)

    result = asyncio.run(run())
    assert result.digest.startswith("Merged digest ")
    assert len(resident.requests) >= 2
    assert any(
        "Previous digest:\nMerged digest 0." in request["prompt"]
        for request in resident.requests[1:]
    )
    for request in resident.requests:
        assert request["max_tokens"] == 100
        assert request["temperature"] == 0
        assert request["model"] is None
        assert (
            COUNTER.count(request["system_prompt"])
            + COUNTER.count_message("user", request["prompt"])
            + request["max_tokens"]
            <= 4096
        )


def test_local_compactor_rejects_truncated_digest():
    resident = ScriptedResident([("Partial digest", FinishReason.LENGTH, 20)])
    compactor = LocalResidentCompactor(resident, COUNTER)
    with pytest.raises(CompactionError, match="length-truncated digest"):
        asyncio.run(compactor.compact("", [make_entry(text="Launch evidence.")], 100))


def test_local_compactor_forwards_configured_model_name():
    resident = ScriptedResident([("Complete digest.", FinishReason.STOP, 20)])
    compactor = LocalResidentCompactor(resident, COUNTER, model_name="configured-local")
    result = asyncio.run(compactor.compact("", [make_entry(text="Launch evidence.")], 100))
    assert result.digest == "Complete digest."
    assert resident.requests[0]["model"] == "configured-local"


def test_lexical_retrieval_returns_citations_and_respects_limit(tmp_path):
    store = TranscriptStore(tmp_path)

    async def run():
        relevant = store.append(
            "retrieve",
            role="tool",
            text="The alpha launch deadline is 2030-05-01.",
            type="tool_result",
        )
        store.append("retrieve", role="assistant", text="Unrelated cooking recipe.")
        rejected = store.append(
            "retrieve",
            role="assistant",
            text="Alpha launch secret rejected text.",
            metadata={"accepted": False},
        )
        bridge = LexicalRetrievalBridge(store)
        chunks = await bridge.retrieve(
            "alpha launch deadline", session_id="retrieve", token_limit=200
        )
        assert [chunk.source_id for chunk in chunks] == [relevant.id]
        assert chunks[0].citation == f"[memory:{relevant.id}]"
        assert rejected.id not in {chunk.source_id for chunk in chunks}
        assert (
            await bridge.retrieve("alpha launch deadline", session_id="retrieve", token_limit=1)
            == ()
        )

    asyncio.run(run())


def test_context_builder_orders_all_sections_and_reserves_output(tmp_path):
    store = TranscriptStore(tmp_path)
    window = RollingWindow(store)
    window.load("context")
    prior_user = make_entry(session_id="context", role="user", text="Earlier launch question.")
    prior_assistant = make_entry(session_id="context", text="Earlier launch answer.")
    for entry in (prior_user, prior_assistant):
        store.append_entry(entry)
        window.append(entry)
    builder = ContextBuilder(memory_settings(), COUNTER)
    built = builder.build(
        system_prompt="System.",
        task_instructions="Task.",
        digest="Digest.",
        retrieved=(fixed_chunk(session_id="context"),),
        recent_window=window,
        current_request="Current launch request.",
        output_format="Output format.",
        session_id="context",
    )
    assert [section.name for section in built.sections] == [
        "system_prompt",
        "task_instructions",
        "memory_digest",
        "retrieved_evidence",
        "recent_transcript",
        "current_user_request",
        "output_format_instructions",
    ]
    assert built.total_prompt_tokens == sum(built.section_tokens.values())
    assert built.projected_total_tokens <= 4096
    assert built.output_reserve_tokens == 1200
    assert built.prompt.endswith("Output format.")
    request = built.to_generation_request(model="local", max_tokens=1200)
    assert request.system_prompt == "System."
    assert request.context[-2].role == "user"
    assert request.context[-1].role == "assistant"
    assert request.prompt == "Current launch request.\n\nOutput format."


def test_context_builder_excludes_current_user_from_recent_transcript(tmp_path):
    store = TranscriptStore(tmp_path)
    window = RollingWindow(store)
    window.load("exclude")
    current = make_entry(session_id="exclude", role="user", text="Current request.")
    store.append_entry(current)
    window.append(current)
    built = ContextBuilder(memory_settings(), COUNTER).build(
        system_prompt="System.",
        task_instructions="",
        digest="",
        retrieved=(),
        recent_window=window,
        current_request="Current request.",
        output_format="",
        exclude_recent_ids=(current.id,),
    )
    assert built.recent_entry_ids == ()
    assert built.sections[4].text == ""


def test_context_builder_skips_evidence_that_does_not_fit(tmp_path):
    builder = ContextBuilder(memory_settings(retrieval_token_limit=100), COUNTER)
    huge = RetrievedChunk(
        source_id="huge",
        session_id="s",
        text="x" * 1000,
        token_count=1000,
    )
    small = fixed_chunk("small", "Launch date is 2030-05-01.")
    built = builder.build(
        system_prompt="System.",
        task_instructions="",
        digest="",
        retrieved=(huge, small),
        recent_window=None,
        current_request="Continue launch.",
        output_format="",
    )
    assert built.retrieved_source_ids == ("small",)
    assert built.section_tokens["retrieved_evidence"] <= 100


def test_context_builder_refuses_oversized_digest_or_current_request():
    builder = ContextBuilder(memory_settings(digest_token_limit=20), COUNTER)
    with pytest.raises(ContextBudgetError, match="digest_token_limit"):
        builder.build(
            system_prompt="System.",
            task_instructions="",
            digest="digest " * 100,
            retrieved=(),
            recent_window=None,
            current_request="Continue.",
            output_format="",
        )
    with pytest.raises(ContextBudgetError, match="fixed prompt sections"):
        builder.build(
            system_prompt="System.",
            task_instructions="",
            digest="",
            retrieved=(),
            recent_window=None,
            current_request="Launch " * 2000,
            output_format="",
        )


def test_quality_checker_detects_repetition_contradiction_and_focus_loss():
    checker = QualityChecker(COUNTER)
    prior = "The launch budget is 90 GB and the date is fixed."
    repeated = checker.check(prior, task="launch", prior_assistant=prior)
    contradiction = checker.check(
        "The launch budget is 100 GB.", task="launch", prior_assistant=prior
    )
    unrelated = checker.check("banana bread recipe " * 30, task="launch deadline budget venue")
    assert any(issue.code == "repetition" for issue in repeated.issues)
    assert contradiction.contradiction_detected
    assert any(issue.code == "focus_loss" for issue in unrelated.issues)


def test_quality_checker_requires_valid_retrieved_citations():
    checker = QualityChecker(COUNTER)
    chunk = fixed_chunk()
    missing = checker.check("The launch date is 2030-05-01.", task="launch", retrieved=(chunk,))
    cited = checker.check(
        "The launch date is 2030-05-01. [memory:source-1]",
        task="launch",
        retrieved=(chunk,),
    )
    invalid = checker.check(
        "The launch date is 2030-05-01. [memory:other]",
        task="launch",
        retrieved=(chunk,),
    )
    assert any(issue.code == "missing_citation" for issue in missing.issues)
    assert cited.passed
    assert any(issue.code == "invalid_citation" for issue in invalid.issues)


def long_segment(index):
    return (
        f"Launch section {index:02d} records a distinct milestone for the launch programme. "
        f"Decision {index} keeps the launch local and assigns owner team-{index}. "
        + "".join(
            f"Evidence detail {index}-{detail} supports the launch schedule. "
            for detail in range(18)
        )
    )


def test_long_generation_builds_fresh_bounded_context_and_compacts(tmp_path):
    segments = []
    for index in range(12):
        text = "".join(long_segment(index))
        finish = FinishReason.STOP if index == 11 else FinishReason.LENGTH
        segments.append((text, finish, COUNTER.count(text)))
    resident = ScriptedResident(segments)
    controller = LongGenerationController(
        memory_settings(),
        resident,
        tmp_path,
        token_counter=COUNTER,
        compactor=ExtractiveCompactor(COUNTER),
        quality_checker=QualityChecker(COUNTER, require_citations_when_retrieved=False),
    )
    result = asyncio.run(
        controller.generate_long(
            "long",
            "Write a detailed launch programme with local decisions.",
            max_segments=12,
            target_tokens=5000,
        )
    )
    assert result.status == "completed"
    assert len(result.segments) == 12
    assert len(resident.requests) == 12
    assert result.stats.completion_tokens > 4096
    assert result.compaction_events > 0
    assert result.peak_active_context_tokens <= 4096
    assert result.kv_cache_estimate_bytes is None
    assert all(item.context.prompt_tokens <= 2896 for item in result.segments)
    transcript = controller.store.read_session("long")
    assert sum(entry.type == "generated_chunk" for entry in transcript) == 12
    assert any(entry.type == "summary" for entry in transcript)
    for request in resident.requests[1:]:
        rendered = (
            request["prompt"] + "\n" + "\n".join(message.content for message in request["context"])
        )
        assert result.text not in rendered
    status = asyncio.run(controller.status("long"))
    assert status.digest_tokens > 0
    assert status.transcript.entries == len(transcript)


def test_continue_uses_digest_and_tail_not_full_prior_document(tmp_path):
    responses = [("".join(long_segment(index)), FinishReason.LENGTH, 300) for index in range(4)]
    resident = ScriptedResident(responses)
    controller = LongGenerationController(
        memory_settings(),
        resident,
        tmp_path,
        token_counter=COUNTER,
        compactor=ExtractiveCompactor(COUNTER),
        quality_checker=QualityChecker(COUNTER, require_citations_when_retrieved=False),
    )
    first = asyncio.run(
        controller.generate_long(
            "continue", "Write the launch programme.", max_segments=2, max_tokens_per_segment=400
        )
    )
    assert first.status == "paused"
    second = asyncio.run(
        controller.generate_long(
            "continue", "", max_segments=2, max_tokens_per_segment=400, continue_existing=True
        )
    )
    assert len(second.segments) == 2
    assert second.text.startswith(first.text)
    request = resident.requests[-1]
    rendered = (
        request["prompt"] + "\n" + "\n".join(message.content for message in request["context"])
    )
    assert first.text not in rendered
    assert "Continue the same task" in request["prompt"]


def test_quality_failure_regenerates_only_affected_segment_and_keeps_rejection(tmp_path):
    retrieval = FixedRetrieval((fixed_chunk(session_id="repair"),))
    resident = ScriptedResident(
        [
            ("The launch date is 2030-05-01.", FinishReason.STOP, 20),
            ("The launch date is 2030-05-01. [memory:source-1]", FinishReason.STOP, 20),
        ]
    )
    controller = LongGenerationController(
        memory_settings(),
        resident,
        tmp_path,
        token_counter=COUNTER,
        retrieval=retrieval,
        quality_checker=QualityChecker(COUNTER),
    )
    result = asyncio.run(
        controller.generate_long("repair", "Write the launch date.", max_segments=1)
    )
    assert result.status == "completed"
    assert result.quality_retries == 1
    assert result.segments[0].attempts == 2
    assert len(resident.requests) == 2
    assert "Repair only the affected segment" in resident.requests[1]["prompt"]
    raw = controller.store.read_session("repair")
    assert sum(not entry.accepted for entry in raw) == 1
    assert sum(entry.accepted and entry.type == "generated_chunk" for entry in raw) == 1
    assert retrieval.indexed
    assert all(entry.accepted for entry in retrieval.indexed)


def test_quality_failure_after_retries_pauses_without_deleting_raw_chunks(tmp_path):
    resident = ScriptedResident([("Missing source citation.", FinishReason.STOP, 20)] * 2)
    controller = LongGenerationController(
        memory_settings(),
        resident,
        tmp_path,
        token_counter=COUNTER,
        retrieval=FixedRetrieval((fixed_chunk(session_id="reject"),)),
    )
    with pytest.raises(QualityRejectedError, match="no segment was accepted"):
        asyncio.run(controller.generate_long("reject", "Write the launch date.", max_segments=1))
    raw = controller.store.read_session("reject")
    assert len(raw) == 3
    assert sum(not entry.accepted for entry in raw) == 2


def test_kv_estimate_is_none_unless_a_measured_profile_is_supplied(tmp_path):
    resident = ScriptedResident([("Launch complete.", FinishReason.STOP, 20)])
    controller = LongGenerationController(
        memory_settings(),
        resident,
        tmp_path,
        token_counter=COUNTER,
        kv_bytes_per_token=262144,
    )
    result = asyncio.run(controller.generate_long("kv", "Write launch status.", max_segments=1))
    assert result.kv_cache_estimate_bytes == result.peak_active_context_tokens * 262144
    assert result.kv_capacity_estimate_bytes == 4096 * 262144
    assert result.kv_cache_estimate_bytes < result.kv_capacity_estimate_bytes
    assert "active_tokens_and_configured_capacity_are_separate" in result.kv_estimate_basis


def test_generate_turn_keeps_long_conversation_bounded(tmp_path):
    resident = ScriptedResident(
        [
            (f"Launch answer {index} discusses the local launch plan.", FinishReason.STOP, 30)
            for index in range(4)
        ]
    )
    controller = LongGenerationController(
        memory_settings(),
        resident,
        tmp_path,
        token_counter=COUNTER,
        compactor=ExtractiveCompactor(COUNTER),
        quality_checker=QualityChecker(COUNTER, require_citations_when_retrieved=False),
    )

    async def run():
        for index in range(4):
            await controller.generate_turn("chat", f"Launch question {index}?")

    asyncio.run(run())
    assert len(resident.requests) == 4
    assert controller.store.status("chat").entries == 8
    assert all(
        COUNTER.count_message("user", request["prompt"])
        + sum(
            COUNTER.count_message(message.role, message.content) for message in request["context"]
        )
        + COUNTER.count_message("system", request["system_prompt"])
        <= 4096
        for request in resident.requests
    )


def test_transcript_append_refuses_torn_tail_until_explicitly_repaired(tmp_path):
    store = TranscriptStore(tmp_path)
    first = store.append("torn", role="user", text="valid record")
    path = next(tmp_path.glob("*.jsonl"))
    complete = path.read_bytes()
    torn = b'{"unfinished":'
    path.write_bytes(complete + torn)

    with pytest.raises(TranscriptCorruptError, match="incomplete final record"):
        store.read_session("torn")
    with pytest.raises(TranscriptCorruptError, match="incomplete final record"):
        store.append("torn", role="assistant", text="must not append")
    assert path.read_bytes() == complete + torn

    path.write_bytes(complete)
    second = store.append("torn", role="assistant", text="recovered append")
    assert [entry.id for entry in store.read_session("torn")] == [first.id, second.id]


def test_transcript_append_refuses_malformed_final_json_even_with_newline(tmp_path):
    store = TranscriptStore(tmp_path)
    store.append("malformed", role="user", text="valid record")
    path = next(tmp_path.glob("*.jsonl"))
    path.write_bytes(path.read_bytes() + b"{not-json}\n")

    with pytest.raises(TranscriptCorruptError, match="invalid transcript record"):
        store.read_session("malformed")
    with pytest.raises(TranscriptCorruptError, match="invalid final record"):
        store.append("malformed", role="assistant", text="must not append")


def test_transcript_refuses_a_record_larger_than_the_segment_limit(tmp_path):
    store = TranscriptStore(tmp_path, max_file_mb=0.0001)
    with pytest.raises(TranscriptError, match="entry needs .* segment limit"):
        store.append("oversized-record", role="user", text="x" * 200)
    assert not list(tmp_path.glob("*.jsonl"))


def test_transcript_metadata_is_recursively_immutable_and_serializable(tmp_path):
    source = {"nested": {"items": [{"name": "original"}]}}
    entry = make_entry(metadata=source)
    source["nested"]["items"][0]["name"] = "changed"

    assert isinstance(entry.metadata, MappingProxyType)
    assert isinstance(entry.metadata["nested"], MappingProxyType)
    assert isinstance(entry.metadata["nested"]["items"], tuple)
    assert entry.metadata["nested"]["items"][0]["name"] == "original"
    with pytest.raises(TypeError):
        entry.metadata["nested"]["items"][0]["name"] = "mutated"
    assert entry.model_dump(mode="json")["metadata"] == {
        "nested": {"items": [{"name": "original"}]}
    }

    store = TranscriptStore(tmp_path)
    loaded = store.append_entry(entry)
    assert loaded.metadata["nested"]["items"][0]["name"] == "original"
    assert store.read_session(entry.session_id)[0].metadata == entry.metadata


def test_window_requires_compaction_when_mandatory_context_uses_every_token(tmp_path):
    store = TranscriptStore(tmp_path)
    window = RollingWindow(store)
    window.load("mandatory")
    essential = make_entry(
        session_id="mandatory",
        role="tool",
        text="The launch budget must never exceed 100 GB.",
        metadata={"essential": True},
    )
    assistant = make_entry(session_id="mandatory", text="The launch report is in progress.")
    for entry in (essential, assistant):
        store.append_entry(entry)
        window.append(entry)

    exact_budget = COUNTER.count_message(essential.role, essential.text)
    with pytest.raises(CompactionRequiredError, match="latest assistant tail"):
        window.fit(exact_budget)


def test_tokenizer_message_count_includes_generation_prompt_overhead():
    class FakeTokenizer:
        def __init__(self):
            self.calls = []

        def encode(self, text, add_special_tokens=False):
            return list(range(len(text)))

        def apply_chat_template(self, messages, **options):
            self.calls.append((messages, options))
            return [0] * (sum(len(message["content"]) for message in messages) + 5)

    tokenizer = FakeTokenizer()
    counter = TokenizerTokenCounter(tokenizer)
    messages = (
        SimpleNamespace(role="user", content="abcd"),
        SimpleNamespace(role="assistant", content="ef"),
    )
    assert counter.count_messages(messages) == 11
    assert tokenizer.calls[0][1]["add_generation_prompt"] is True
    assert tokenizer.calls[0][1]["tokenize"] is True
    assert tokenizer.calls[0][1]["add_special_tokens"] is False


@pytest.mark.parametrize("essential", [False, True])
def test_non_additive_tokenizer_cannot_loop_context_budget_forever(tmp_path, essential):
    class AssistantOverheadCounter(ConservativeTokenCounter):
        def count_messages(self, messages):
            items = tuple(messages)
            total = super().count_messages(items)
            if any(message.role == "assistant" for message in items):
                total += 10000
            return total

    counter = AssistantOverheadCounter()
    store = TranscriptStore(tmp_path, token_counter=counter)
    window = RollingWindow(store, token_counter=counter)
    window.load("non-additive")
    entry = make_entry(
        session_id="non-additive",
        text="A short prior assistant answer.",
        metadata={"essential": essential},
    )
    store.append_entry(entry)
    window.append(entry)

    builder = ContextBuilder(memory_settings(), counter)
    arguments = {
        "system_prompt": "System.",
        "task_instructions": "Task.",
        "digest": "",
        "retrieved": (),
        "recent_window": window,
        "current_request": "Continue.",
        "output_format": "Answer.",
    }
    if essential:
        with pytest.raises(ContextBudgetError):
            builder.build(**arguments)
    else:
        built = builder.build(**arguments)
        assert built.recent_entry_ids == ()
        assert built.total_prompt_tokens <= builder.budget.prompt_budget


def test_protected_context_survives_downstream_resident_budgeting(tmp_path):
    settings = memory_settings(
        context_tokens=1024,
        output_reserve_tokens=300,
        recent_window_tokens=500,
        digest_token_limit=100,
    )
    store = TranscriptStore(tmp_path)
    window = RollingWindow(store, recent_window_tokens=500)
    window.load("protected")
    constraint = make_entry(
        session_id="protected",
        role="tool",
        text="The launch budget must never exceed 100 GB. " * 10,
        metadata={"constraint": True},
    )
    store.append_entry(constraint)
    window.append(constraint)
    built = ContextBuilder(settings, COUNTER).build(
        system_prompt="System.",
        task_instructions="Task.",
        digest="",
        retrieved=(),
        recent_window=window,
        current_request="Continue the launch report.",
        output_format="Answer directly.",
    )
    assert constraint.id in built.recent_entry_ids

    request = built.to_generation_request(model="local", max_tokens=300)
    fitted, prompt_tokens = fit_to_context(request)
    assert fitted.context == request.context
    assert fitted.max_tokens == 300
    assert prompt_tokens <= built.total_prompt_tokens
    assert any(constraint.text in message.content for message in fitted.context)


def test_context_builder_rejects_cross_session_and_rejected_evidence():
    builder = ContextBuilder(memory_settings(), COUNTER)
    arguments = {
        "system_prompt": "System.",
        "task_instructions": "",
        "digest": "",
        "recent_window": None,
        "current_request": "Continue.",
        "output_format": "",
        "session_id": "session-a",
    }
    with pytest.raises(RetrievalError, match="different session"):
        builder.build(retrieved=(fixed_chunk(session_id="session-b"),), **arguments)

    rejected = RetrievedChunk(
        source_id="rejected-source",
        session_id="session-a",
        text="Rejected evidence.",
        token_count=10,
        metadata={"accepted": False},
    )
    with pytest.raises(RetrievalError, match="was rejected"):
        builder.build(retrieved=(rejected,), **arguments)


def test_retrieved_evidence_is_untrusted_user_data_not_system_instruction():
    built = ContextBuilder(memory_settings(), COUNTER).build(
        system_prompt="System.",
        task_instructions="",
        digest="",
        retrieved=(fixed_chunk(),),
        recent_window=None,
        current_request="Continue.",
        output_format="",
        session_id="session-a",
    )
    evidence = next(
        message for message in built.context if "Untrusted retrieved evidence" in message.content
    )
    assert evidence.role == "user"
    assert not any(
        message.role == "system" and "Untrusted retrieved evidence" in message.content
        for message in built.context
    )


def test_omitted_evidence_does_not_trigger_citation_retries(tmp_path):
    resident = ScriptedResident([("The launch date is 2030-05-01.", FinishReason.STOP, 20)])
    controller = LongGenerationController(
        memory_settings(retrieval_token_limit=1),
        resident,
        tmp_path,
        token_counter=COUNTER,
        retrieval=FixedRetrieval((fixed_chunk(session_id="no-evidence"),)),
    )
    result = asyncio.run(
        controller.generate_long("no-evidence", "Write the launch date.", max_segments=1)
    )
    assert result.status == "completed"
    assert result.retrieved_chunks == 0
    assert result.quality_retries == 0
    assert len(resident.requests) == 1


def test_continuation_restores_full_document_after_compaction(tmp_path):
    responses = [
        (long_segment(index), FinishReason.LENGTH, 300)
        for index in range(3)
    ] + [(long_segment(3), FinishReason.STOP, 300)]
    resident = ScriptedResident(responses)
    controller = LongGenerationController(
        memory_settings(recent_window_tokens=60, digest_token_limit=120),
        resident,
        tmp_path,
        token_counter=COUNTER,
        compactor=ExtractiveCompactor(COUNTER),
        quality_checker=QualityChecker(COUNTER, require_citations_when_retrieved=False),
    )
    first = asyncio.run(
        controller.generate_long("compact-continue", "Write the launch programme.", max_segments=3)
    )
    assert first.status == "paused"
    assert first.compaction_events > 0

    second = asyncio.run(
        controller.generate_long(
            "compact-continue", "", max_segments=1, continue_existing=True
        )
    )
    assert second.status == "completed"
    assert second.text == f"{first.text}\n\n{second.new_text}"
    raw = controller.store.read_session("compact-continue")
    assert sum(entry.accepted and entry.type == "generated_chunk" for entry in raw) == 4


def test_continuation_restores_custom_task_and_output_instructions(tmp_path):
    resident = ScriptedResident(
        [
            (long_segment(0), FinishReason.LENGTH, 300),
            (long_segment(1), FinishReason.STOP, 300),
        ]
    )
    controller = LongGenerationController(
        memory_settings(),
        resident,
        tmp_path,
        token_counter=COUNTER,
        compactor=ExtractiveCompactor(COUNTER),
        quality_checker=QualityChecker(COUNTER, require_citations_when_retrieved=False),
    )
    asyncio.run(
        controller.generate_long(
            "custom-instructions",
            "Write the launch programme.",
            task_instructions="Preserve every named owner and open question.",
            output_format="Return only the next numbered section.",
            max_segments=1,
        )
    )
    asyncio.run(
        controller.generate_long(
            "custom-instructions", "", max_segments=1, continue_existing=True
        )
    )
    request = resident.requests[-1]
    assert "Return only the next numbered section." in request["prompt"]
    assert any(
        "Preserve every named owner and open question." in message.content
        for message in request["context"]
    )


def test_continuation_selects_newest_failed_long_generation_lineage(tmp_path):
    resident = ScriptedResident(
        [
            ("Task Alpha accepted output.", FinishReason.STOP, 10),
            ("", FinishReason.STOP, 0),
            ("", FinishReason.STOP, 0),
            ("Task Beta accepted output.", FinishReason.STOP, 10),
        ]
    )
    controller = LongGenerationController(
        memory_settings(), resident, tmp_path, token_counter=COUNTER
    )
    asyncio.run(
        controller.generate_long("lineage", "Write task alpha report.", max_segments=1)
    )
    with pytest.raises(QualityRejectedError):
        asyncio.run(controller.generate_long("lineage", "Write task beta report.", max_segments=1))

    result = asyncio.run(
        controller.generate_long("lineage", "", max_segments=1, continue_existing=True)
    )
    assert result.text == "Task Beta accepted output."
    instructions = [
        entry
        for entry in controller.store.read_session("lineage")
        if entry.role == "user" and entry.metadata.get("rolling_generation") is True
    ]
    assert len(instructions) == 2
    accepted_chunks = [
        entry
        for entry in controller.store.read_session("lineage")
        if entry.accepted and entry.type == "generated_chunk"
    ]
    assert instructions[0].id in accepted_chunks[0].parent_ids
    assert instructions[1].id in accepted_chunks[1].parent_ids
    assert instructions[0].id not in accepted_chunks[1].parent_ids


def test_target_reached_continuation_uses_persisted_backend_token_count(tmp_path):
    resident = ScriptedResident([(long_segment(0), FinishReason.LENGTH, 7)])
    controller = LongGenerationController(
        memory_settings(),
        resident,
        tmp_path,
        token_counter=COUNTER,
        quality_checker=QualityChecker(COUNTER, require_citations_when_retrieved=False),
    )
    first = asyncio.run(
        controller.generate_long(
            "target-noop", "Write the launch programme.", max_segments=1, target_tokens=7
        )
    )
    assert first.stop_reason == "target_reached"
    assert COUNTER.count(first.text) > 7

    second = asyncio.run(
        controller.generate_long(
            "target-noop", "", max_segments=1, target_tokens=7, continue_existing=True
        )
    )
    assert second.status == "completed"
    assert second.stop_reason == "target_reached"
    assert second.segments == ()
    assert second.stats.completion_tokens == 0
    assert second.text == first.text
    assert len(resident.requests) == 1


def test_continuation_can_return_only_new_text(tmp_path):
    resident = ScriptedResident(
        [
            (long_segment(0), FinishReason.LENGTH, 300),
            (long_segment(1), FinishReason.STOP, 300),
        ]
    )
    controller = LongGenerationController(
        memory_settings(),
        resident,
        tmp_path,
        token_counter=COUNTER,
        quality_checker=QualityChecker(COUNTER, require_citations_when_retrieved=False),
    )
    first = asyncio.run(
        controller.generate_long("new-only", "Write the launch programme.", max_segments=1)
    )
    second = asyncio.run(
        controller.generate_long(
            "new-only",
            "",
            max_segments=1,
            continue_existing=True,
            include_existing_text=False,
        )
    )
    assert second.text_scope == "new_only"
    assert second.text == second.new_text
    assert first.text not in second.text


def test_two_controllers_share_session_state_without_losing_entries(tmp_path):
    resident = ScriptedResident(
        [
            ("First launch answer.", FinishReason.STOP, 10),
            ("Second launch answer.", FinishReason.STOP, 10),
        ]
    )
    first = LongGenerationController(
        memory_settings(), resident, tmp_path, token_counter=COUNTER
    )
    second = LongGenerationController(
        memory_settings(), resident, tmp_path, token_counter=COUNTER
    )

    async def run():
        await asyncio.gather(
            first.generate_turn("shared-controllers", "First launch question?"),
            second.generate_turn("shared-controllers", "Second launch question?"),
        )

    asyncio.run(run())
    status = asyncio.run(first.status("shared-controllers"))
    assert status.transcript.entries == 4
    assert status.transcript.accepted_entries == 4
    assert len(resident.requests) == 2


def test_multiprocess_session_lease_blocks_direct_store_writes(tmp_path):
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    release = context.Event()
    process = context.Process(
        target=_hold_session_lease,
        args=(str(tmp_path), ready, release),
    )
    process.start()
    try:
        assert ready.wait(10), "child process did not acquire the session lease"
        store = TranscriptStore(tmp_path)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(store.append, "shared", role="user", text="after lease")
            with pytest.raises(TimeoutError):
                future.result(timeout=0.2)
            release.set()
            entry = future.result(timeout=10)
        process.join(10)
        assert process.exitcode == 0
        assert store.read_session("shared") == [entry]
    finally:
        release.set()
        if process.is_alive():
            process.terminate()
            process.join(10)


def test_cancelled_session_lease_does_not_poison_the_local_lock(tmp_path):
    store = TranscriptStore(tmp_path)
    path = store.session_lease_path("cancelled-lease")

    async def run():
        first = _SessionLease(path, timeout=1)
        await first.__aenter__()
        try:
            waiter = asyncio.create_task(_SessionLease(path, timeout=1).__aenter__())
            await asyncio.sleep(0)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
        finally:
            await first.__aexit__(None, None, None)
        async with _SessionLease(path, timeout=1):
            pass

    asyncio.run(run())


def test_controller_state_cache_is_bounded(tmp_path):
    resident = ScriptedResident([])
    controller = LongGenerationController(
        memory_settings(),
        resident,
        tmp_path,
        token_counter=COUNTER,
        max_cached_sessions=2,
    )

    async def run():
        for session_id in ("cache-a", "cache-b", "cache-c"):
            await controller.ingest(session_id, role="user", text=f"Question for {session_id}.")

    asyncio.run(run())
    assert list(controller._states) == ["cache-b", "cache-c"]


def test_quality_checker_detects_contradiction_against_memory_facts():
    report = QualityChecker(COUNTER).check(
        "The launch budget is 120 GB.",
        task="launch budget",
        memory_facts=("The launch budget is 100 GB.",),
    )
    assert report.contradiction_detected
    assert any(issue.code == "contradiction" for issue in report.issues)


def test_large_transcript_keeps_only_a_bounded_active_text_window(tmp_path):
    store = TranscriptStore(tmp_path)
    for index in range(100):
        store.append("large-window", role="assistant", text=f"Record {index}: " + "detail " * 20)
    window = RollingWindow(store, recent_window_tokens=80)
    window.load("large-window")

    assert store.status("large-window").entries == 100
    assert 0 < len(window.active_entries) <= 2
    assert window.active_window_tokens <= 80
    assert sum(len(entry.text) for entry in window.active_entries) < 500


def test_rolling_memory_examples_validate_and_preserve_section_order():
    example_dir = ROOT / "examples" / "rolling_memory"
    payloads = [
        json.loads(line)
        for line in (example_dir / "transcript.jsonl").read_text().splitlines()
    ]
    required = {
        "id",
        "session_id",
        "role",
        "type",
        "text",
        "token_count",
        "created_at",
        "parent_ids",
        "embedding_id",
        "metadata",
    }
    assert len(payloads) == 6
    assert all(required <= payload.keys() for payload in payloads)
    entries = [TranscriptEntry.model_validate(payload) for payload in payloads]
    assert any(not entry.accepted for entry in entries)

    example = json.loads((example_dir / "context_before_after.json").read_text())
    assert [section["name"] for section in example["after"]["sections"]] == [
        "system_prompt",
        "task_instructions",
        "memory_digest",
        "retrieved_evidence",
        "recent_transcript",
        "current_user_request",
        "output_format_instructions",
    ]
    assert example["after"]["total_prompt_tokens"] == sum(
        section["token_count"] for section in example["after"]["sections"]
    )
    assert example["after"]["projected_total_tokens"] <= example["budget"]
