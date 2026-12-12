# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Persistent local knowledge bases, attachments, and lexical retrieval."""

from __future__ import annotations

import math
import re
import sqlite3
import uuid
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from literesident.config import RetrievalSettings
from literesident.models.context import estimate_tokens
from literesident.retrieval.documents import (
    DocumentTooLargeError,
    chunk_text,
    extract_document,
    safe_filename,
    source_digest,
)


class KnowledgeError(Exception):
    """A knowledge-library operation failed."""

    status_code = 400
    code = "knowledge_error"


class KnowledgeBaseNotFoundError(KnowledgeError):
    status_code = 404
    code = "knowledge_base_not_found"


class KnowledgeBaseExistsError(KnowledgeError):
    status_code = 409
    code = "knowledge_base_exists"


class KnowledgeLimitError(KnowledgeError):
    status_code = 409
    code = "knowledge_limit_exceeded"


class SourceNotFoundError(KnowledgeError):
    status_code = 404
    code = "source_not_found"


@dataclass(frozen=True)
class RetrievedChunk:
    source_id: str
    source_name: str
    source_kind: str
    origin: str
    chunk_id: str
    ordinal: int
    text: str
    token_count: int
    score: float
    fallback: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "source_name": self.source_name,
            "source_kind": self.source_kind,
            "origin": self.origin,
            "chunk_id": self.chunk_id,
            "ordinal": self.ordinal,
            "text": self.text,
            "token_count": self.token_count,
            "score": round(self.score, 6),
            "fallback": self.fallback,
        }


_STOP_WORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how i "
    "if in into is it its may me might must my no not of on or our should so than that the "
    "their them then there these they this those to too us was we were what when where which "
    "who why will with would you your".split()
)
_TERM_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)


def _terms(text: str) -> list[str]:
    terms = [term for term in _TERM_PATTERN.findall(text.casefold()) if len(term) > 1]
    filtered = [term for term in terms if term not in _STOP_WORDS]
    return filtered or terms


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _timestamp(value: datetime) -> str:
    return value.isoformat()


def _truncate_text(text: str, token_budget: int) -> str:
    if token_budget <= 0:
        return ""
    if estimate_tokens(text) <= token_budget:
        return text
    low, high = 0, len(text)
    best = 0
    while low <= high:
        middle = (low + high) // 2
        if estimate_tokens(text[:middle]) <= token_budget:
            best = middle
            low = middle + 1
        else:
            high = middle - 1
    return text[:best].rstrip()


class KnowledgeStore:
    def __init__(self, root: Path, settings: RetrievalSettings) -> None:
        self.root = Path(root)
        self.settings = settings
        self.root.mkdir(parents=True, exist_ok=True)
        self.blobs_dir = self.root / "blobs"
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "knowledge.sqlite3"
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS knowledge_bases (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL COLLATE NOCASE UNIQUE,
                    description TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sources (
                    id TEXT PRIMARY KEY,
                    kb_id TEXT REFERENCES knowledge_bases(id) ON DELETE CASCADE,
                    scope TEXT NOT NULL CHECK (scope IN ('attachment', 'knowledge')),
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL CHECK (kind IN ('file', 'link')),
                    origin TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    format TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    text_characters INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    blob_path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
                    ordinal INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    UNIQUE (source_id, ordinal)
                );
                CREATE INDEX IF NOT EXISTS idx_sources_kb ON sources(kb_id);
                CREATE INDEX IF NOT EXISTS idx_sources_scope ON sources(scope, expires_at);
                CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_id, ordinal);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_sources_kb_digest
                    ON sources(kb_id, sha256) WHERE kb_id IS NOT NULL;
                """
            )

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=30000")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _kb_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "description": row["description"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "source_count": row["source_count"] or 0,
            "chunk_count": row["chunk_count"] or 0,
            "total_bytes": row["total_bytes"] or 0,
        }

    @staticmethod
    def _source_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "knowledge_base_id": row["kb_id"],
            "scope": row["scope"],
            "name": row["name"],
            "kind": row["kind"],
            "origin": row["origin"],
            "content_type": row["content_type"],
            "format": row["format"],
            "size_bytes": row["size_bytes"],
            "sha256": row["sha256"],
            "text_characters": row["text_characters"],
            "chunk_count": row["chunk_count"],
            "created_at": row["created_at"],
            "expires_at": row["expires_at"],
        }

    def create_knowledge_base(self, name: str, description: str = "") -> dict[str, Any]:
        name = name.strip()
        description = description.strip()
        if not name:
            raise KnowledgeError("knowledge-base name must not be empty")
        if len(name) > 120 or len(description) > 1000:
            raise KnowledgeError("knowledge-base name or description is too long")
        now = _timestamp(_utcnow())
        try:
            with self._connection() as connection:
                connection.execute(
                    "INSERT INTO knowledge_bases(id, name, description, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (uuid.uuid4().hex, name, description, now, now),
                )
        except sqlite3.IntegrityError as exc:
            raise KnowledgeBaseExistsError(f"knowledge base {name!r} already exists") from exc
        return self.get_knowledge_base_by_name(name)  # type: ignore[return-value]

    def get_knowledge_base_by_name(self, name: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT kb.*, COUNT(s.id) AS source_count,
                       COALESCE(SUM(s.chunk_count), 0) AS chunk_count,
                       COALESCE(SUM(s.size_bytes), 0) AS total_bytes
                FROM knowledge_bases AS kb
                LEFT JOIN sources AS s ON s.kb_id = kb.id
                WHERE kb.name = ? COLLATE NOCASE
                GROUP BY kb.id
                """,
                (name,),
            ).fetchone()
        return self._kb_dict(row) if row else None

    def list_knowledge_bases(self) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT kb.*, COUNT(s.id) AS source_count,
                       COALESCE(SUM(s.chunk_count), 0) AS chunk_count,
                       COALESCE(SUM(s.size_bytes), 0) AS total_bytes
                FROM knowledge_bases AS kb
                LEFT JOIN sources AS s ON s.kb_id = kb.id
                GROUP BY kb.id
                ORDER BY kb.updated_at DESC, kb.name COLLATE NOCASE
                """
            ).fetchall()
        return [self._kb_dict(row) for row in rows]

    def get_knowledge_base(self, knowledge_base_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT kb.*, COUNT(s.id) AS source_count,
                       COALESCE(SUM(s.chunk_count), 0) AS chunk_count,
                       COALESCE(SUM(s.size_bytes), 0) AS total_bytes
                FROM knowledge_bases AS kb
                LEFT JOIN sources AS s ON s.kb_id = kb.id
                WHERE kb.id = ?
                GROUP BY kb.id
                """,
                (knowledge_base_id,),
            ).fetchone()
        return self._kb_dict(row) if row else None

    def require_knowledge_base(self, knowledge_base_id: str) -> dict[str, Any]:
        knowledge_base = self.get_knowledge_base(knowledge_base_id)
        if knowledge_base is None:
            raise KnowledgeBaseNotFoundError(f"knowledge base {knowledge_base_id!r} was not found")
        return knowledge_base

    def delete_knowledge_base(self, knowledge_base_id: str) -> bool:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT blob_path FROM sources WHERE kb_id = ?", (knowledge_base_id,)
            ).fetchall()
            cursor = connection.execute(
                "DELETE FROM knowledge_bases WHERE id = ?", (knowledge_base_id,)
            )
        if cursor.rowcount:
            self._delete_unused_blobs([row["blob_path"] for row in rows])
        return bool(cursor.rowcount)

    def list_sources(self, knowledge_base_id: str) -> list[dict[str, Any]]:
        self.require_knowledge_base(knowledge_base_id)
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM sources WHERE kb_id = ? "
                "ORDER BY created_at DESC, name COLLATE NOCASE",
                (knowledge_base_id,),
            ).fetchall()
        return [self._source_dict(row) for row in rows]

    def get_source(self, source_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
        return self._source_dict(row) if row else None

    def require_sources(self, source_ids: Iterable[str]) -> list[dict[str, Any]]:
        unique_ids = list(dict.fromkeys(source_ids))
        if not unique_ids:
            return []
        sources: list[dict[str, Any]] = []
        with self._connection() as connection:
            for source_id in unique_ids:
                row = connection.execute(
                    "SELECT * FROM sources WHERE id = ?", (source_id,)
                ).fetchone()
                if row is None:
                    raise SourceNotFoundError(f"source {source_id!r} was not found")
                sources.append(self._source_dict(row))
        return sources

    def add_file(
        self,
        data: bytes,
        filename: str,
        *,
        knowledge_base_id: str | None = None,
        kind: str = "file",
        origin: str | None = None,
        content_type: str | None = None,
    ) -> dict[str, Any]:
        if len(data) > self.settings.max_file_bytes:
            raise DocumentTooLargeError(
                f"file is {len(data):,} bytes; the limit is {self.settings.max_file_bytes:,}"
            )
        name = safe_filename(filename)
        text, document_format = extract_document(
            data,
            name,
            content_type=content_type,
            settings=self.settings,
        )
        chunks = chunk_text(
            text,
            chunk_size_tokens=self.settings.chunk_size_tokens,
            overlap_tokens=self.settings.chunk_overlap_tokens,
        )
        digest = source_digest(data)
        blob_path = self._store_blob(data, digest)
        now = _utcnow()
        created_at = _timestamp(now)
        expires_at = (
            _timestamp(now + timedelta(hours=self.settings.attachment_retention_hours))
            if knowledge_base_id is None
            else None
        )
        scope = "knowledge" if knowledge_base_id is not None else "attachment"
        source_id = uuid.uuid4().hex
        try:
            with self._connection() as connection:
                if knowledge_base_id is not None:
                    knowledge_base = connection.execute(
                        "SELECT id FROM knowledge_bases WHERE id = ?", (knowledge_base_id,)
                    ).fetchone()
                    if knowledge_base is None:
                        raise KnowledgeBaseNotFoundError(
                            f"knowledge base {knowledge_base_id!r} was not found"
                        )
                    count = connection.execute(
                        "SELECT COUNT(*) AS count FROM sources WHERE kb_id = ?",
                        (knowledge_base_id,),
                    ).fetchone()["count"]
                    if count >= self.settings.max_sources_per_kb:
                        raise KnowledgeLimitError(
                            f"knowledge base already has the maximum of "
                            f"{self.settings.max_sources_per_kb} sources"
                        )
                    existing = connection.execute(
                        "SELECT * FROM sources WHERE kb_id = ? AND sha256 = ?",
                        (knowledge_base_id, digest),
                    ).fetchone()
                    if existing is not None:
                        return self._source_dict(existing)
                connection.execute(
                    """
                    INSERT INTO sources(
                        id, kb_id, scope, name, kind, origin, content_type, format,
                        size_bytes, sha256, text_characters, chunk_count, blob_path,
                        created_at, expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        source_id,
                        knowledge_base_id,
                        scope,
                        name,
                        kind,
                        origin or name,
                        content_type or "application/octet-stream",
                        document_format,
                        len(data),
                        digest,
                        len(text),
                        len(chunks),
                        blob_path,
                        created_at,
                        expires_at,
                    ),
                )
                connection.executemany(
                    "INSERT INTO chunks(id, source_id, ordinal, text, token_count) "
                    "VALUES (?, ?, ?, ?, ?)",
                    [
                        (uuid.uuid4().hex, source_id, ordinal, chunk, estimate_tokens(chunk))
                        for ordinal, chunk in enumerate(chunks)
                    ],
                )
                if knowledge_base_id is not None:
                    connection.execute(
                        "UPDATE knowledge_bases SET updated_at = ? WHERE id = ?",
                        (created_at, knowledge_base_id),
                    )
        except Exception:
            self._delete_unused_blobs([blob_path])
            raise
        return self.get_source(source_id)  # type: ignore[return-value]

    def delete_source(self, source_id: str) -> bool:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT blob_path, kb_id FROM sources WHERE id = ?", (source_id,)
            ).fetchone()
            if row is None:
                return False
            connection.execute("DELETE FROM sources WHERE id = ?", (source_id,))
            if row["kb_id"] is not None:
                connection.execute(
                    "UPDATE knowledge_bases SET updated_at = ? WHERE id = ?",
                    (_timestamp(_utcnow()), row["kb_id"]),
                )
        self._delete_unused_blobs([row["blob_path"]])
        return True

    def prune_attachments(self) -> int:
        now = _timestamp(_utcnow())
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT blob_path FROM sources WHERE scope = 'attachment' AND expires_at <= ?",
                (now,),
            ).fetchall()
            connection.execute(
                "DELETE FROM sources WHERE scope = 'attachment' AND expires_at <= ?", (now,)
            )
        self._delete_unused_blobs([row["blob_path"] for row in rows])
        return len(rows)

    def list_attachments(self, *, active_only: bool = True) -> list[dict[str, Any]]:
        self.prune_attachments()
        with self._connection() as connection:
            if active_only:
                rows = connection.execute(
                    "SELECT * FROM sources WHERE scope = 'attachment' AND expires_at > ? "
                    "ORDER BY created_at DESC",
                    (_timestamp(_utcnow()),),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM sources WHERE scope = 'attachment' ORDER BY created_at DESC"
                ).fetchall()
        return [self._source_dict(row) for row in rows]

    def source_blob_path(self, source_id: str) -> Path:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT blob_path FROM sources WHERE id = ?", (source_id,)
            ).fetchone()
        if row is None:
            raise SourceNotFoundError(f"source {source_id!r} was not found")
        path = (self.root / row["blob_path"]).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise KnowledgeError("stored source path is invalid")
        return path

    def retrieve(
        self,
        query: str,
        *,
        knowledge_base_id: str | None = None,
        attachment_ids: Sequence[str] = (),
        top_k: int | None = None,
        min_score: float | None = None,
        token_budget: int | None = None,
    ) -> list[RetrievedChunk]:
        self.prune_attachments()
        source_ids: list[str] = []
        with self._connection() as connection:
            if knowledge_base_id is not None:
                knowledge_base = connection.execute(
                    "SELECT id FROM knowledge_bases WHERE id = ?", (knowledge_base_id,)
                ).fetchone()
                if knowledge_base is None:
                    raise KnowledgeBaseNotFoundError(
                        f"knowledge base {knowledge_base_id!r} was not found"
                    )
                source_ids = [
                    row["id"]
                    for row in connection.execute(
                        "SELECT id FROM sources WHERE kb_id = ? ORDER BY created_at, name",
                        (knowledge_base_id,),
                    )
                ]
            if attachment_ids:
                placeholders = ",".join("?" for _ in attachment_ids)
                rows = connection.execute(
                    f"SELECT id FROM sources WHERE scope = 'attachment' AND id IN ({placeholders})",
                    tuple(attachment_ids),
                ).fetchall()
                source_ids.extend(row["id"] for row in rows)
            source_ids = list(dict.fromkeys(source_ids))
            if not source_ids:
                return []
            placeholders = ",".join("?" for _ in source_ids)
            rows = connection.execute(
                f"""
                SELECT c.id AS chunk_id, c.source_id, c.ordinal, c.text, c.token_count,
                       s.name AS source_name, s.kind AS source_kind, s.origin
                FROM chunks AS c
                JOIN sources AS s ON s.id = c.source_id
                WHERE c.source_id IN ({placeholders})
                ORDER BY s.name COLLATE NOCASE, c.ordinal
                """,
                source_ids,
            ).fetchall()
        if not rows:
            return []
        top_k = top_k or self.settings.top_k
        min_score = self.settings.min_score if min_score is None else min_score
        token_budget = self.settings.max_evidence_tokens if token_budget is None else token_budget
        ranked = self._rank(rows, query, min_score)
        selected: list[tuple[sqlite3.Row, float, bool]] = []
        used = 0
        for row, score, fallback in ranked[:top_k]:
            count = int(row["token_count"])
            if used + count <= token_budget:
                selected.append((row, score, fallback))
                used += count
                continue
            remaining = token_budget - used
            if remaining > 0:
                truncated = _truncate_text(row["text"], remaining)
                if truncated:
                    trimmed = dict(row)
                    trimmed["text"] = truncated
                    trimmed["token_count"] = estimate_tokens(truncated)
                    selected.append((trimmed, score, fallback))
            break
        return [
            RetrievedChunk(
                source_id=row["source_id"],
                source_name=row["source_name"],
                source_kind=row["source_kind"],
                origin=row["origin"],
                chunk_id=row["chunk_id"],
                ordinal=row["ordinal"],
                text=row["text"],
                token_count=row["token_count"],
                score=score,
                fallback=fallback,
            )
            for row, score, fallback in selected
        ]

    @staticmethod
    def _rank(
        rows: Sequence[sqlite3.Row], query: str, min_score: float
    ) -> list[tuple[sqlite3.Row, float, bool]]:
        query_terms = list(dict.fromkeys(_terms(query)))
        documents = [_terms(row["text"]) for row in rows]
        document_frequency: Counter[str] = Counter()
        for terms in documents:
            document_frequency.update(set(terms))
        lengths = [len(terms) for terms in documents]
        average_length = sum(lengths) / max(1, len(lengths))
        document_count = len(rows)
        normalised_query = " ".join(query.casefold().split())
        ranked: list[tuple[sqlite3.Row, float, bool]] = []
        for row, terms, length in zip(rows, documents, lengths, strict=True):
            frequencies = Counter(terms)
            score = 0.0
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                document_count_with_term = document_frequency[term]
                inverse_frequency = math.log(
                    1
                    + (document_count - document_count_with_term + 0.5)
                    / (document_count_with_term + 0.5)
                )
                denominator = frequency + 1.5 * (
                    1 - 0.75 + 0.75 * length / max(1, average_length)
                )
                score += 1.0 + inverse_frequency * (frequency * 2.5 / denominator)
                if term in row["source_name"].casefold() or term in row["origin"].casefold():
                    score += 0.5
            normalised_text = " ".join(row["text"].casefold().split())
            if len(normalised_query) >= 4 and normalised_query in normalised_text:
                score += 2.0
            ranked.append((row, score, False))
        positive = [item for item in ranked if item[1] > 0]
        qualifying = [item for item in positive if item[1] >= min_score]
        if qualifying:
            qualifying.sort(key=lambda item: (-item[1], item[0]["source_name"], item[0]["ordinal"]))
            return qualifying
        if positive:
            return []
        leading = sorted(ranked, key=lambda item: (item[0]["source_name"], item[0]["ordinal"]))
        first_per_source: list[tuple[sqlite3.Row, float, bool]] = []
        seen_sources: set[str] = set()
        for item in leading:
            if item[0]["source_id"] not in seen_sources:
                first_per_source.append((item[0], 0.0, True))
                seen_sources.add(item[0]["source_id"])
        selected_ids = {id(item[0]) for item in first_per_source}
        for item in leading:
            if id(item[0]) not in selected_ids:
                first_per_source.append((item[0], 0.0, True))
                selected_ids.add(id(item[0]))
        return first_per_source

    def _store_blob(self, data: bytes, digest: str) -> str:
        relative = Path("blobs") / digest
        destination = self.root / relative
        if destination.is_file() and destination.stat().st_size == len(data):
            return relative.as_posix()
        temporary = self.blobs_dir / f".{digest}.{uuid.uuid4().hex}.tmp"
        temporary.write_bytes(data)
        temporary.replace(destination)
        return relative.as_posix()

    def _delete_unused_blobs(self, relative_paths: Iterable[str]) -> None:
        for relative in set(relative_paths):
            with self._connection() as connection:
                row = connection.execute(
                    "SELECT COUNT(*) AS count FROM sources WHERE blob_path = ?", (relative,)
                ).fetchone()
            if row["count"] == 0:
                path = (self.root / relative).resolve()
                if path.is_relative_to(self.blobs_dir.resolve()):
                    path.unlink(missing_ok=True)
