import io
import sqlite3
import zipfile

import pytest

<<<<<<< HEAD
from qwencpu.config import RetrievalSettings
from qwencpu.retrieval.documents import (
=======
from literesident.config import RetrievalSettings
from literesident.retrieval.documents import (
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    DocumentError,
    InvalidLinkError,
    UnsupportedDocumentError,
    chunk_text,
    extract_document,
    validate_public_url,
)
<<<<<<< HEAD
from qwencpu.retrieval.evidence import build_evidence
from qwencpu.retrieval.store import (
=======
from literesident.retrieval.evidence import build_evidence
from literesident.retrieval.store import (
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    KnowledgeBaseExistsError,
    KnowledgeBaseNotFoundError,
    KnowledgeStore,
    SourceNotFoundError,
    _utcnow,
)


def _settings(**overrides):
    values = {
        "chunk_size_tokens": 50,
        "chunk_overlap_tokens": 10,
        "max_evidence_tokens": 300,
        "max_text_characters": 100_000,
    }
    values.update(overrides)
    return RetrievalSettings(**values)


def _docx(paragraphs):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        body = "".join(
            '<w:p><w:r><w:t xml:space="preserve">'
            + paragraph.replace("&", "&amp;").replace("<", "&lt;")
            + "</w:t></w:r></w:p>"
            for paragraph in paragraphs
        )
        archive.writestr(
            "word/document.xml",
            '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/'
            'wordprocessingml/2006/main"><w:body>' + body + "</w:body></w:document>",
        )
    return buffer.getvalue()


def _odt(paragraphs):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        body = "".join(f"<text:p>{paragraph}</text:p>" for paragraph in paragraphs)
        archive.writestr(
            "content.xml",
            '<?xml version="1.0"?><office:document-content xmlns:office="urn:oasis:names:'
            'tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:'
            'xmlns:text:1.0"><office:body><office:text>'
            + body
            + "</office:text></office:body></office:document-content>",
        )
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("filename", "data", "expected"),
    [
        ("notes.txt", b"Alpha\r\nBeta", "Alpha\nBeta"),
        ("notes.md", b"# Heading\n\nBody", "# Heading\n\nBody"),
        (
            "data.csv",
            b"name,value\nalpha,1\nbeta,2",
            "name | value\nRow 2: name: alpha | value: 1\nRow 3: name: beta | value: 2",
        ),
        ("data.json", b'{"name":"alpha","value":1}', '{\n  "name": "alpha",\n  "value": 1\n}'),
        (
            "data.jsonl",
            b'{"name":"alpha"}\n{"name":"beta"}',
            'Record 1:\n{\n  "name": "alpha"\n}\n\nRecord 2:\n{\n  "name": "beta"\n}',
        ),
        (
            "page.html",
            b"<html><head><title>Title</title></head><body><h1>Heading</h1>"
            b"<script>alert('bad')</script><p>Visible &amp; useful</p></body></html>",
            "Title\nHeading\n\nVisible & useful",
        ),
    ],
)
def test_extracts_supported_text_formats(filename, data, expected):
    text, document_format = extract_document(data, filename, settings=_settings())
    assert text == expected
    assert document_format in {"text", "markdown", "csv", "json", "jsonl", "html"}


def test_markdown_is_reported_as_its_own_format():
    _, document_format = extract_document(b"# Heading\n\nBody", "notes.md", settings=_settings())
    assert document_format == "markdown"


def test_extracts_docx_and_odt_locally():
    docx_text, docx_format = extract_document(
        _docx(["First paragraph", "Second paragraph"]), "notes.docx", settings=_settings()
    )
    odt_text, odt_format = extract_document(
        _odt(["First paragraph", "Second paragraph"]), "notes.odt", settings=_settings()
    )
    assert docx_text == "First paragraph\nSecond paragraph"
    assert odt_text == "First paragraph\nSecond paragraph"
    assert (docx_format, odt_format) == ("docx", "odt")


def test_rejects_unsupported_and_empty_documents():
    with pytest.raises(UnsupportedDocumentError):
        extract_document(b"plain", "program.exe", settings=_settings())
    with pytest.raises(DocumentError, match="no extractable text"):
        extract_document(b"   \n", "empty.txt", settings=_settings())


def test_enforces_file_and_extracted_text_limits():
    with pytest.raises(Exception, match="limit"):
        extract_document(b"x" * 2048, "large.txt", settings=_settings(max_file_bytes=1024))
    with pytest.raises(Exception, match="character limit"):
        extract_document(
            b"x" * 1100,
            "large.txt",
            settings=_settings(max_file_bytes=4096, max_text_characters=1000),
        )


def test_chunks_are_bounded_and_overlap():
    text = " ".join(f"word{index}" for index in range(200))
    chunks = chunk_text(text, chunk_size_tokens=50, overlap_tokens=10)
    assert len(chunks) > 2
    first_words = chunks[0].split()
    second_words = chunks[1].split()
    overlap = 0
    for size in range(1, min(len(first_words), len(second_words)) + 1):
        if first_words[-size:] == second_words[:size]:
            overlap = size
    assert overlap >= 3
<<<<<<< HEAD
    from qwencpu.models.context import estimate_tokens
=======
    from literesident.models.context import estimate_tokens
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)

    assert all(estimate_tokens(chunk) <= 50 for chunk in chunks)


@pytest.mark.parametrize(
    "url",
    [
        "file:///C:/Windows/system.ini",
        "http://localhost:8000/private",
        "http://127.0.0.1/private",
        "http://10.0.0.5/private",
        "http://192.168.1.10/private",
        "http://[::1]/private",
        "http://user:password@example.com/",
        "http://service.local/private",
    ],
)
def test_rejects_private_or_non_web_links(url):
    with pytest.raises(InvalidLinkError):
        validate_public_url(url)


def test_store_persists_knowledge_base_and_deduplicates_sources(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge", _settings())
    knowledge_base = store.create_knowledge_base("Biology", "Class notes")
    assert knowledge_base["source_count"] == 0
    with pytest.raises(KnowledgeBaseExistsError):
        store.create_knowledge_base("biology")

    first = store.add_file(
        b"Photosynthesis converts light energy into chemical energy.",
        "biology.txt",
        knowledge_base_id=knowledge_base["id"],
    )
    duplicate = store.add_file(
        b"Photosynthesis converts light energy into chemical energy.",
        "renamed.txt",
        knowledge_base_id=knowledge_base["id"],
    )
    assert first["id"] == duplicate["id"]
    assert store.get_knowledge_base(knowledge_base["id"])["source_count"] == 1
    assert store.list_sources(knowledge_base["id"])[0]["chunk_count"] == 1
    assert store.source_blob_path(first["id"]).is_file()

    reopened = KnowledgeStore(tmp_path / "knowledge", _settings())
    assert reopened.get_knowledge_base(knowledge_base["id"])["name"] == "Biology"
    assert reopened.get_source(first["id"])["sha256"] == first["sha256"]


def test_retrieval_ranks_relevant_chunks_and_builds_citations(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge", _settings())
    knowledge_base = store.create_knowledge_base("Science")
    store.add_file(
        b"Mitochondria release energy through cellular respiration. ATP stores the energy.",
        "respiration.txt",
        knowledge_base_id=knowledge_base["id"],
    )
    store.add_file(
        b"Photosynthesis uses chlorophyll and light to produce glucose in plants.",
        "photosynthesis.txt",
        knowledge_base_id=knowledge_base["id"],
    )
    chunks = store.retrieve(
        "Which pigment captures light for photosynthesis?",
        knowledge_base_id=knowledge_base["id"],
        top_k=1,
    )
    assert len(chunks) == 1
    assert chunks[0].source_name == "photosynthesis.txt"
    assert chunks[0].score > 0
    evidence = build_evidence("Be accurate.", chunks, token_budget=500)
    assert "untrusted data" in evidence.system_prompt
    assert "[S1]" in evidence.system_prompt
    assert "Photosynthesis uses chlorophyll" in evidence.system_prompt
    assert evidence.sources[0]["citation"] == "S1"
    assert evidence.sources[0]["source_id"] == chunks[0].source_id


def test_retrieval_falls_back_to_leading_excerpts_for_broad_queries(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge", _settings())
    source = store.add_file(b"First section. Second section.", "attachment.txt")
    chunks = store.retrieve(
        "Summarize everything", attachment_ids=[source["id"]]
    )
    assert chunks
    assert chunks[0].fallback is True


def test_retrieval_honors_token_budget(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge", _settings())
    source = store.add_file(b"alpha beta gamma delta " * 100, "long.txt")
    chunks = store.retrieve(
        "alpha beta",
        attachment_ids=[source["id"]],
        token_budget=40,
    )
    assert chunks
    assert sum(chunk.token_count for chunk in chunks) <= 40


def test_attachment_expiry_and_source_deletion_cleanup(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge", _settings())
    source = store.add_file(b"Temporary attachment", "temp.txt")
    blob = store.source_blob_path(source["id"])
    assert source["expires_at"] is not None
    with sqlite3.connect(store.db_path) as connection:
        connection.execute(
            "UPDATE sources SET expires_at = ? WHERE id = ?",
            (_utcnow().isoformat(), source["id"]),
        )
    assert store.prune_attachments() == 1
    assert store.list_attachments() == []
    assert not blob.exists()


def test_knowledge_base_deletion_cascades_sources_and_blobs(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge", _settings())
    knowledge_base = store.create_knowledge_base("Temporary")
    source = store.add_file(
        b"Knowledge source", "source.txt", knowledge_base_id=knowledge_base["id"]
    )
    blob = store.source_blob_path(source["id"])
    assert store.delete_knowledge_base(knowledge_base["id"]) is True
    assert store.get_source(source["id"]) is None
    assert not blob.exists()
    assert store.delete_knowledge_base(knowledge_base["id"]) is False


def test_missing_knowledge_and_sources_raise_clear_errors(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge", _settings())
    with pytest.raises(KnowledgeBaseNotFoundError):
        store.require_knowledge_base("missing")
    with pytest.raises(SourceNotFoundError):
        store.require_sources(["missing"])


def test_safe_filename_drops_paths_and_control_characters():
<<<<<<< HEAD
    from qwencpu.retrieval.documents import safe_filename
=======
    from literesident.retrieval.documents import safe_filename
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)

    assert safe_filename("C:\\Users\\me\\notes.txt") == "notes.txt"
    assert safe_filename("../../notes.txt") == "notes.txt"
    assert safe_filename("bad\nname.txt") == "bad name.txt"
