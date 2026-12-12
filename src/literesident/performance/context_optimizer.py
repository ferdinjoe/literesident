# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Bounded active-context construction for the performance path.

External memory (the JSONL transcript) is permanent storage.  The language model
never receives that transcript in full: every inference request is rebuilt from a
digest, a bounded number of compressed evidence chunks, and a bounded recent tail.
Long documents are split into separate bounded requests rather than appended into
one ever-growing prompt.
"""

import hashlib
import re
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict

from literesident.config import PerformanceContextSettings, RollingMemorySettings
from literesident.memory.rolling_memory import (
    BuiltContext,
    CompactionRequiredError,
    ContextBuilder,
    ExtractiveCompactor,
    LexicalRetrievalBridge,
    RetrievedChunk,
    RollingWindow,
    TranscriptStore,
)
from literesident.models.context import estimate_tokens

_FROZEN = ConfigDict(extra="forbid", frozen=True)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_SPLIT = re.compile(r"\s+")


class ContextPolicy(BaseModel):
    model_config = _FROZEN

    context_tokens: int
    output_reserve_tokens: int
    memory_digest_tokens: int
    retrieval_tokens: int
    recent_transcript_tokens: int
    document_segment_tokens: int
    max_retrieved_chunks: int

    @classmethod
    def from_settings(cls, settings: PerformanceContextSettings) -> "ContextPolicy":
        return cls(
            context_tokens=settings.context_tokens,
            output_reserve_tokens=settings.output_reserve_tokens,
            memory_digest_tokens=settings.memory_digest_tokens,
            retrieval_tokens=settings.retrieval_tokens,
            recent_transcript_tokens=settings.recent_transcript_tokens,
            document_segment_tokens=settings.document_segment_tokens,
            max_retrieved_chunks=settings.max_retrieved_chunks,
        )

    @property
    def prompt_budget_tokens(self) -> int:
        return self.context_tokens - self.output_reserve_tokens

    def as_rolling_settings(self) -> RollingMemorySettings:
        return RollingMemorySettings(
            context_tokens=self.context_tokens,
            output_reserve_tokens=self.output_reserve_tokens,
            recent_window_tokens=self.recent_transcript_tokens,
            digest_token_limit=self.memory_digest_tokens,
            retrieval_token_limit=self.retrieval_tokens,
            compaction_trigger_ratio=0.80,
            summarizer="extractive",
        )


class ContextOptimization(BaseModel):
    model_config = _FROZEN

    session_id: str | None = None
    prompt_tokens: int
    prompt_budget_tokens: int
    output_reserve_tokens: int
    section_tokens: dict[str, int]
    content_tokens: dict[str, int]
    recent_entry_ids: tuple[str, ...]
    retrieved_source_ids: tuple[str, ...]
    retrieved_original_tokens: int
    retrieved_compressed_tokens: int
    compactions: int
    built: BuiltContext

    def fits(self) -> bool:
        return self.prompt_tokens <= self.prompt_budget_tokens


class DocumentSegment(BaseModel):
    model_config = _FROZEN

    index: int
    text: str
    token_count: int
    sha256: str


class DocumentPlan(BaseModel):
    model_config = _FROZEN

    total_tokens: int
    segment_token_limit: int
    segments: tuple[DocumentSegment, ...]
    contexts: tuple[ContextOptimization, ...]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _terms(text: str) -> set[str]:
    return LexicalRetrievalBridge._terms(text)


def _clip_to_tokens(text: str, limit: int, token_counter: Any) -> str:
    if token_counter.count(text) <= limit:
        return text
    words = _WORD_SPLIT.split(text)
    low, high = 0, len(words)
    best = ""
    while low <= high:
        middle = (low + high) // 2
        candidate = " ".join(words[:middle]).strip()
        if candidate and token_counter.count(candidate) <= limit:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    return best


def compress_chunk(
    chunk: RetrievedChunk,
    *,
    query: str,
    token_limit: int,
    token_counter: Any,
) -> RetrievedChunk:
    """Keep query-relevant sentences in order; never invent replacement text."""
    if token_limit < 1:
        raise ValueError("token_limit must be positive")
    if chunk.token_count <= token_limit:
        return chunk
    query_terms = _terms(query)
    sentences = [
        sentence.strip()
        for sentence in _SENTENCE_SPLIT.split(chunk.text)
        if sentence.strip()
    ]
    scored: list[tuple[int, int, str]] = []
    for order, sentence in enumerate(sentences):
        overlap = len(query_terms & _terms(sentence))
        score = overlap * 10 + (3 if order == 0 else 0)
        scored.append((score, order, sentence))
    selected: set[int] = set()
    used = 0
    for _, order, sentence in sorted(scored, key=lambda item: (-item[0], item[1])):
        cost = token_counter.count(sentence) + (1 if selected else 0)
        if used + cost > token_limit:
            continue
        selected.add(order)
        used += cost
    text = " ".join(sentences[index] for index in sorted(selected))
    if not text:
        text = _clip_to_tokens(chunk.text, token_limit, token_counter)
    if not text:
        text = chunk.text
    token_count = token_counter.count(text)
    return chunk.model_copy(
        update={
            "text": text,
            "token_count": token_count,
            "metadata": {
                **dict(chunk.metadata),
                "compressed": True,
                "original_token_count": chunk.token_count,
            },
        }
    )


def compress_chunks(
    chunks: Sequence[RetrievedChunk],
    *,
    query: str,
    token_limit: int,
    max_chunks: int,
    token_counter: Any,
) -> tuple[tuple[RetrievedChunk, ...], int, int]:
    """Bound the evidence section before it reaches the model prompt."""
    selected = tuple(chunks[:max_chunks])
    original_tokens = sum(chunk.token_count for chunk in selected)
    if not selected:
        return (), 0, 0
    compressed: list[RetrievedChunk] = []
    used = 0
    remaining_chunks = len(selected)
    for chunk in selected:
        remaining_budget = token_limit - used
        if remaining_budget < 1:
            break
        share = max(
            64,
            min(
                chunk.token_count,
                remaining_budget // max(1, remaining_chunks),
            ),
        )
        item = compress_chunk(
            chunk,
            query=query,
            token_limit=min(share, remaining_budget),
            token_counter=token_counter,
        )
        compressed.append(item)
        used += item.token_count
        remaining_chunks -= 1
    while compressed and used > token_limit:
        dropped = compressed.pop()
        used -= dropped.token_count
    return tuple(compressed), original_tokens, used


class ContextOptimizer:
    """Rebuild a bounded active context for every inference request."""

    def __init__(
        self,
        store: TranscriptStore,
        policy: ContextPolicy | None = None,
        *,
        bridge: Any | None = None,
        compactor: Any | None = None,
        token_counter: Any | None = None,
    ) -> None:
        self.store = store
        self.policy = policy or ContextPolicy.from_settings(PerformanceContextSettings())
        self.token_counter = token_counter or store.token_counter
        self.window = RollingWindow(
            store,
            token_counter=self.token_counter,
            recent_window_tokens=self.policy.recent_transcript_tokens,
        )
        self.builder = ContextBuilder(self.policy.as_rolling_settings(), self.token_counter)
        self.bridge = bridge or LexicalRetrievalBridge(store, self.token_counter)
        self.compactor = compactor or ExtractiveCompactor(self.token_counter)
        self.compactions = 0

    async def prepare(
        self,
        session_id: str,
        current_request: str,
        *,
        system_prompt: str,
        task_instructions: str = "",
        output_format: str = "",
    ) -> ContextOptimization:
        if not current_request.strip():
            raise ValueError("current_request must not be empty")
        self.window.load(session_id)
        await self._compact_into_budget(session_id)
        query = current_request
        tail = next(
            (
                entry.text[-1200:]
                for entry in reversed(self.window.active_entries)
                if entry.role == "assistant"
            ),
            "",
        )
        if tail:
            query = f"{current_request}\n{tail}"
        retrieved = await self.bridge.retrieve(
            query,
            session_id=session_id,
            token_limit=self.policy.retrieval_tokens,
            exclude_ids=self.window.active_ids,
        )
        compressed, original_tokens, compressed_tokens = compress_chunks(
            retrieved,
            query=query,
            token_limit=self.policy.retrieval_tokens,
            max_chunks=self.policy.max_retrieved_chunks,
            token_counter=self.token_counter,
        )
        for _ in range(32):
            try:
                built = self.builder.build(
                    system_prompt=system_prompt,
                    task_instructions=task_instructions,
                    digest=self.window.digest,
                    retrieved=compressed,
                    recent_window=self.window,
                    current_request=current_request,
                    output_format=output_format,
                    session_id=session_id,
                )
                break
            except CompactionRequiredError:
                if not await self._compact_once(session_id):
                    raise
        else:
            raise CompactionRequiredError(
                "protected context still does not fit after 32 compactions"
            )
        if self.token_counter.count(self.window.digest) > self.policy.memory_digest_tokens:
            raise ValueError("memory digest exceeds performance.context.memory_digest_tokens")
        if built.total_prompt_tokens > self.policy.prompt_budget_tokens:
            raise ValueError(
                f"optimized prompt needs {built.total_prompt_tokens} tokens, exceeding the "
                f"{self.policy.prompt_budget_tokens}-token prompt budget"
            )
        section_tokens = {section.name: section.token_count for section in built.sections}
        content_tokens = {
            section.name: self.token_counter.count(section.text) if section.text else 0
            for section in built.sections
        }
        recent_section = next(
            (section for section in built.sections if section.name == "recent_transcript"),
            None,
        )
        if (
            recent_section is not None
            and recent_section.token_count > self.policy.recent_transcript_tokens
        ):
            raise ValueError("recent transcript exceeds its configured allowance")
        return ContextOptimization(
            session_id=session_id,
            prompt_tokens=built.total_prompt_tokens,
            prompt_budget_tokens=self.policy.prompt_budget_tokens,
            output_reserve_tokens=self.policy.output_reserve_tokens,
            section_tokens=section_tokens,
            content_tokens=content_tokens,
            recent_entry_ids=recent_section.source_ids if recent_section else (),
            retrieved_source_ids=built.retrieved_source_ids,
            retrieved_original_tokens=original_tokens,
            retrieved_compressed_tokens=compressed_tokens,
            compactions=self.compactions,
            built=built,
        )

    async def _compact_into_budget(self, session_id: str) -> None:
        # Entries older than the active window are summarized into the digest, never
        # appended to the prompt. Only the bounded recent tail remains verbatim.
        for _ in range(64):
            pending = self.window.pending_entries(limit=32)
            if not pending:
                break
            await self._compact_entries(session_id, pending)

    async def _compact_once(self, session_id: str) -> bool:
        candidates = self.window.compaction_candidates(limit=32)
        if not candidates:
            return False
        await self._compact_entries(session_id, candidates)
        return True

    async def _compact_entries(
        self,
        session_id: str,
        entries: Sequence[Any],
    ) -> None:
        result = await self.compactor.compact(
            self.window.digest,
            entries,
            self.policy.memory_digest_tokens,
        )
        if self.token_counter.count(result.digest) > self.policy.memory_digest_tokens:
            raise ValueError("compactor returned a digest above its configured limit")
        digest_entry = self.store.append(
            session_id,
            role="summary",
            type="summary",
            text=result.digest,
            parent_ids=(self.window.digest_entry_id,) if self.window.digest_entry_id else (),
            metadata={
                "kind": "digest",
                "accepted": True,
                "covered_entry_ids": [entry.id for entry in entries],
                "compactor": result.compactor,
                "performance_context": True,
            },
        )
        self.window.mark_compacted([entry.id for entry in entries], digest_entry)
        self.compactions += 1


def segment_document(
    text: str,
    token_limit: int,
    token_counter: Any,
) -> tuple[DocumentSegment, ...]:
    """Split a long document on paragraph, then word, boundaries."""
    if token_limit < 1:
        raise ValueError("token_limit must be positive")
    if token_counter.count(text) <= token_limit:
        return (
            DocumentSegment(
                index=0, text=text, token_count=token_counter.count(text), sha256=_sha256(text)
            ),
        ) if text.strip() else ()
    paragraphs = [item.strip() for item in re.split(r"\n\s*\n", text) if item.strip()]
    pieces: list[str] = []
    current = ""
    for paragraph in paragraphs:
        candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
        if token_counter.count(candidate) <= token_limit:
            current = candidate
            continue
        if current:
            pieces.append(current)
            current = ""
        if token_counter.count(paragraph) <= token_limit:
            current = paragraph
            continue
        words = _WORD_SPLIT.split(paragraph)
        chunk: list[str] = []
        for word in words:
            proposed = " ".join([*chunk, word])
            if chunk and token_counter.count(proposed) > token_limit:
                pieces.append(" ".join(chunk))
                chunk = [word]
            else:
                chunk.append(word)
        if chunk:
            current = " ".join(chunk)
    if current:
        pieces.append(current)
    return tuple(
        DocumentSegment(
            index=index,
            text=piece,
            token_count=token_counter.count(piece),
            sha256=_sha256(piece),
        )
        for index, piece in enumerate(pieces)
        if token_counter.count(piece) <= token_limit
    )


def plan_document(
    text: str,
    policy: ContextPolicy,
    *,
    session_id: str | None = None,
    system_prompt: str,
    task_instructions: str = "",
    output_format: str,
    digest: str = "",
    token_counter: Any,
) -> DocumentPlan:
    """Build one bounded inference request per document segment."""
    segments = segment_document(text, policy.document_segment_tokens, token_counter)
    builder = ContextBuilder(policy.as_rolling_settings(), token_counter)
    contexts: list[ContextOptimization] = []
    for segment in segments:
        built = builder.build(
            system_prompt=system_prompt,
            task_instructions=task_instructions,
            digest=digest,
            retrieved=(),
            recent_window=None,
            current_request=segment.text,
            output_format=output_format,
            session_id=session_id,
        )
        if built.total_prompt_tokens > policy.prompt_budget_tokens:
            raise ValueError(
                f"document segment {segment.index} needs {built.total_prompt_tokens} tokens, "
                f"exceeding the {policy.prompt_budget_tokens}-token prompt budget"
            )
        section_tokens = {section.name: section.token_count for section in built.sections}
        contexts.append(
            ContextOptimization(
                session_id=session_id,
                prompt_tokens=built.total_prompt_tokens,
                prompt_budget_tokens=policy.prompt_budget_tokens,
                output_reserve_tokens=policy.output_reserve_tokens,
                section_tokens=section_tokens,
                content_tokens={
                    section.name: token_counter.count(section.text) if section.text else 0
                    for section in built.sections
                },
                recent_entry_ids=(),
                retrieved_source_ids=(),
                retrieved_original_tokens=0,
                retrieved_compressed_tokens=0,
                compactions=0,
                built=built,
            )
        )
    return DocumentPlan(
        total_tokens=sum(segment.token_count for segment in segments),
        segment_token_limit=policy.document_segment_tokens,
        segments=segments,
        contexts=tuple(contexts),
    )


def estimate_prompt_tokens(text: str) -> int:
    """Expose the same conservative estimate used by context fitting."""
    return estimate_tokens(text)