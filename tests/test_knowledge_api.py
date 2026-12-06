"""HTTP-level tests for chat attachments and knowledge bases."""

import json
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

<<<<<<< HEAD
from qwencpu.api import create_app
from qwencpu.retrieval import KnowledgeStore
from qwencpu.telemetry import TelemetryService, UsageLedger
=======
from literesident.api import create_app
from literesident.retrieval import KnowledgeStore
from literesident.telemetry import TelemetryService, UsageLedger
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
from tests.fakes import FakeResident


@pytest.fixture
def kb_client(settings, tmp_path):
    settings.paths.logs_dir = tmp_path / "logs"
    settings.paths.indexes_dir = tmp_path / "indexes"
    settings.paths.cache_dir = tmp_path / "cache"
    settings.paths.knowledge_dir = tmp_path / "knowledge"
    settings.telemetry.log_prompts = False
    resident = FakeResident()
    app = create_app(
        settings,
        resident=resident,
        telemetry=TelemetryService(settings),
        usage_ledger=UsageLedger(tmp_path / "logs" / "usage_ledger.jsonl"),
    )
    with TestClient(app) as test_client:
        yield test_client, resident


def upload(test_client, url, filename, content, content_type="text/plain"):
    return test_client.post(url, files={"file": (filename, content, content_type)})


def make_kb(test_client, name="Lecture Notes", description=""):
    response = test_client.post(
        "/v1/knowledge/bases", json={"name": name, "description": description}
    )
    assert response.status_code == 201
    return response.json()


def events_of(response_lines):
    events = []
    for line in response_lines:
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        events.append(json.loads(line[6:]))
    return events


def test_attachment_upload_lists_and_deletes(kb_client):
    test_client, _ = kb_client
    created = upload(test_client, "/v1/attachments", "notes.txt", b"quantum computing basics")
    assert created.status_code == 201
    entry = created.json()
    assert entry["scope"] == "attachment"
    assert entry["knowledge_base_id"] is None
    assert entry["format"] == "text"
    assert entry["chunk_count"] >= 1
    assert entry["expires_at"] is not None
    listed = test_client.get("/v1/attachments").json()["attachments"]
    assert [item["id"] for item in listed] == [entry["id"]]
    assert test_client.delete(f"/v1/attachments/{entry['id']}").status_code == 200
    assert test_client.get("/v1/attachments").json()["attachments"] == []
    assert test_client.delete(f"/v1/attachments/{entry['id']}").status_code == 404


def test_attachment_rejects_unsupported_format(kb_client):
    test_client, _ = kb_client
    response = test_client.post(
        "/v1/attachments",
        files={"file": ("payload.exe", b"MZ\x00\x00", "application/octet-stream")},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unsupported_document"


def test_attachment_rejects_empty_document(kb_client):
    test_client, _ = kb_client
    response = upload(test_client, "/v1/attachments", "empty.txt", b"")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_document"


def test_chat_grounds_answers_on_an_attachment(kb_client):
    test_client, resident = kb_client
    attachment = upload(test_client, "/v1/attachments", "gita.txt", b"Eternal dharma").json()
    response = test_client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "What is eternal dharma?"}],
            "attachment_ids": [attachment["id"]],
        },
    )
    assert response.status_code == 200
    system_prompt = resident.generate_options["system_prompt"]
    assert "LOCAL DOCUMENT EVIDENCE" in system_prompt
    assert "gita.txt" in system_prompt
    assert "[S1]" in system_prompt
<<<<<<< HEAD
    sources = response.json()["qwencpu"]["sources"]
=======
    sources = response.json()["literesident"]["sources"]
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    assert sources[0]["marker"] == "[S1]"
    assert sources[0]["source_id"] == attachment["id"]


def test_chat_keeps_the_caller_system_prompt_before_evidence(kb_client):
    test_client, resident = kb_client
    attachment = upload(test_client, "/v1/attachments", "a.txt", b"alpha beta gamma").json()
    response = test_client.post(
        "/v1/chat/completions",
        json={
            "messages": [
                {"role": "system", "content": "You are terse."},
                {"role": "user", "content": "Explain alpha"},
            ],
            "attachment_ids": [attachment["id"]],
        },
    )
    assert response.status_code == 200
    system_prompt = resident.generate_options["system_prompt"]
    assert system_prompt.startswith("You are terse.")
    assert "LOCAL DOCUMENT EVIDENCE" in system_prompt


def test_streamed_chat_carries_citation_metadata(kb_client):
    test_client, _ = kb_client
    attachment = upload(test_client, "/v1/attachments", "sutra.txt", b"the woven thread").json()
    with test_client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "What is the woven thread?"}],
            "attachment_ids": [attachment["id"]],
            "stream": True,
        },
    ) as response:
        assert response.status_code == 200
        payload = events_of(list(response.iter_lines()))
<<<<<<< HEAD
    final = [event for event in payload if event.get("qwencpu")][-1]["qwencpu"]
=======
    final = [event for event in payload if event.get("literesident")][-1]["literesident"]
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    assert final["sources"][0]["marker"] == "[S1]"
    assert final["sources"][0]["name"] == "sutra.txt"


def test_unknown_attachment_is_rejected(kb_client):
    test_client, resident = kb_client
    response = test_client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Hello"}],
            "attachment_ids": ["does-not-exist"],
        },
    )
    assert response.status_code == 404
    assert resident.generate_options == {}


def test_malformed_attachment_id_is_rejected(kb_client):
    test_client, _ = kb_client
    response = test_client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Hello"}],
            "attachment_ids": ["../etc/passwd"],
        },
    )
    assert response.status_code == 422


def test_knowledge_base_source_cannot_be_used_as_an_attachment(kb_client):
    test_client, _ = kb_client
    kb = make_kb(test_client, "Library")
    source = upload(
        test_client, f"/v1/knowledge/bases/{kb['id']}/files", "kb.txt", b"library holding"
    ).json()
    response = test_client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Hello"}],
            "attachment_ids": [source["id"]],
        },
    )
    assert response.status_code == 400
    assert "attachment" in response.json()["error"]["message"]


def test_knowledge_base_crud_and_sources(kb_client):
    test_client, _ = kb_client
    kb = make_kb(test_client, "Research", "papers and links")
    assert kb["source_count"] == 0
    listed = test_client.get("/v1/knowledge/bases").json()["knowledge_bases"]
    assert [item["name"] for item in listed] == ["Research"]
    created = upload(
        test_client,
        f"/v1/knowledge/bases/{kb['id']}/files",
        "paper.md",
        b"# Results\nsharding works",
    )
    assert created.status_code == 201
    assert created.json()["scope"] == "knowledge"
    assert created.json()["knowledge_base_id"] == kb["id"]
    detail = test_client.get(f"/v1/knowledge/bases/{kb['id']}").json()
    assert detail["source_count"] == 1
    assert detail["chunk_count"] >= 1
    assert [item["name"] for item in detail["sources"]] == ["paper.md"]
    deleted = test_client.delete(f"/v1/knowledge/bases/{kb['id']}/sources/{created.json()['id']}")
    assert deleted.status_code == 200
    assert test_client.get(f"/v1/knowledge/bases/{kb['id']}").json()["sources"] == []
    assert test_client.delete(f"/v1/knowledge/bases/{kb['id']}").status_code == 200
    assert test_client.get(f"/v1/knowledge/bases/{kb['id']}").status_code == 404


def test_duplicate_knowledge_base_name_conflicts(kb_client):
    test_client, _ = kb_client
    make_kb(test_client, "Same Name")
    response = test_client.post("/v1/knowledge/bases", json={"name": "Same Name"})
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "knowledge_base_exists"


def test_chat_grounds_answers_on_a_knowledge_base(kb_client):
    test_client, resident = kb_client
    kb = make_kb(test_client, "Lectures")
    files_url = f"/v1/knowledge/bases/{kb['id']}/files"
    upload(test_client, files_url, "week1.txt", b"Dow theory trends")
    upload(test_client, files_url, "week2.txt", b"candlestick patterns")
    response = test_client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "What are candlestick patterns?"}],
            "knowledge_base_id": kb["id"],
        },
    )
    assert response.status_code == 200
    assert "week2.txt" in resident.generate_options["system_prompt"]
    assert "candlestick" in resident.generate_options["system_prompt"]
<<<<<<< HEAD
    sources = response.json()["qwencpu"]["sources"]
=======
    sources = response.json()["literesident"]["sources"]
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    assert {item["name"] for item in sources} <= {"week1.txt", "week2.txt"}
    assert any(item["name"] == "week2.txt" for item in sources)


def test_chat_with_missing_knowledge_base_fails(kb_client):
    test_client, resident = kb_client
    response = test_client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}], "knowledge_base_id": "nope"},
    )
    assert response.status_code == 404
    assert resident.generate_options == {}


def test_chat_on_empty_knowledge_base_reports_no_evidence(kb_client):
    test_client, _ = kb_client
    kb = make_kb(test_client, "Empty")
    response = test_client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Anything here?"}],
            "knowledge_base_id": kb["id"],
        },
    )
    assert response.status_code == 400
    assert "no retrievable text" in response.json()["error"]["message"]


def test_chat_rejects_more_attachments_than_allowed(kb_client, settings):
    test_client, _ = kb_client
    settings.retrieval.max_attachments_per_request = 1
    ids = [
        upload(test_client, "/v1/attachments", f"a{i}.txt", f"topic {i} notes".encode()).json()[
            "id"
        ]
        for i in range(2)
    ]
    response = test_client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}], "attachment_ids": ids},
    )
    assert response.status_code == 400
    assert "at most 1" in response.json()["error"]["message"]


def test_chat_evidence_overflow_is_reported(kb_client, settings):
    test_client, resident = kb_client
    attachment = upload(test_client, "/v1/attachments", "long.txt", b"word " * 4000).json()
    response = test_client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Summarise this document in detail please"}],
            "attachment_ids": [attachment["id"]],
            "max_tokens": settings.resident_model.context_tokens - 500,
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "context_overflow"
    assert resident.generate_options == {}


def test_link_source_is_stored_as_a_document(kb_client, monkeypatch):
    test_client, _ = kb_client
    kb = make_kb(test_client, "Web Notes")
    captured = {}

    async def fake_fetch(url, retrieval_settings):
<<<<<<< HEAD
        from qwencpu.retrieval.documents import FetchedLink
=======
        from literesident.retrieval.documents import FetchedLink
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)

        captured["max_url_bytes"] = retrieval_settings.max_url_bytes
        return FetchedLink(
            data=b"<html><body><h1>Guide</h1><p>Local hosting guide</p></body></html>",
            url=url,
            content_type="text/html",
            filename="guide.html",
        )

<<<<<<< HEAD
    monkeypatch.setattr("qwencpu.api.app.fetch_link", fake_fetch)
=======
    monkeypatch.setattr("literesident.api.app.fetch_link", fake_fetch)
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    response = test_client.post(
        f"/v1/knowledge/bases/{kb['id']}/links", json={"url": "https://example.com/guide"}
    )
    assert response.status_code == 201
    entry = response.json()
    assert entry["kind"] == "link"
    assert entry["origin"] == "https://example.com/guide"
    assert entry["format"] == "html"
    assert captured["max_url_bytes"] > 0
    detail = test_client.get(f"/v1/knowledge/bases/{kb['id']}").json()
    assert [item["name"] for item in detail["sources"]] == ["guide.html"]
    chat = test_client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "What does the hosting guide say?"}],
            "knowledge_base_id": kb["id"],
        },
    )
    assert chat.status_code == 200
<<<<<<< HEAD
    assert chat.json()["qwencpu"]["sources"][0]["origin"] == "https://example.com/guide"
=======
    assert chat.json()["literesident"]["sources"][0]["origin"] == "https://example.com/guide"
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)


def test_private_link_source_is_refused(kb_client):
    test_client, _ = kb_client
    kb = make_kb(test_client, "Internal")
    response = test_client.post(
        f"/v1/knowledge/bases/{kb['id']}/links", json={"url": "http://127.0.0.1/secret"}
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_link"
    assert test_client.get(f"/v1/knowledge/bases/{kb['id']}").json()["sources"] == []


def test_continuation_retrieves_with_the_original_question(kb_client):
    test_client, resident = kb_client
    attachment = upload(
        test_client, "/v1/attachments", "circuit.txt", b"the circuit broke at dawn"
    ).json()
    response = test_client.post(
        "/v1/chat/completions",
        json={
            "messages": [
                {"role": "user", "content": "Describe the circuit failure"},
                {"role": "assistant", "content": "The circuit"},
                {
                    "role": "user",
                    "content": "Continue the previous assistant answer exactly where it stopped.",
                },
            ],
            "attachment_ids": [attachment["id"]],
        },
    )
    assert response.status_code == 200
    assert "circuit broke" in resident.generate_options["system_prompt"]
    assert resident.generate_options["prompt"] == (
        "Continue the previous assistant answer exactly where it stopped."
    )
    context = resident.generate_options["context"]
    assert [message.role for message in context] == ["user", "assistant"]


def test_chat_without_evidence_selection_is_unchanged(kb_client):
    test_client, resident = kb_client
    upload(test_client, "/v1/attachments", "unused.txt", b"never retrieved")
    response = test_client.post(
        "/v1/chat/completions",
        json={
            "messages": [
<<<<<<< HEAD
                {"role": "system", "content": "You are Qwen CPU."},
=======
                {"role": "system", "content": "You are LiteResident."},
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
                {"role": "user", "content": "Hello"},
            ]
        },
    )
    assert response.status_code == 200
<<<<<<< HEAD
    assert resident.generate_options["system_prompt"] == "You are Qwen CPU."
    assert response.json()["qwencpu"]["sources"] == []
=======
    assert resident.generate_options["system_prompt"] == "You are LiteResident."
    assert response.json()["literesident"]["sources"] == []
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)


def test_startup_prunes_expired_attachments(settings, tmp_path):
    settings.paths.logs_dir = tmp_path / "logs"
    settings.paths.indexes_dir = tmp_path / "indexes"
    settings.paths.cache_dir = tmp_path / "cache"
    settings.paths.knowledge_dir = tmp_path / "knowledge"
    store = KnowledgeStore(tmp_path / "knowledge", settings.retrieval)
    entry = store.add_file(b"temporary note", "temp.txt")
    expired = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    with store._connection() as connection:
        connection.execute("UPDATE sources SET expires_at = ? WHERE id = ?", (expired, entry["id"]))
    assert store.list_attachments() == []
    app = create_app(settings, resident=FakeResident(), knowledge_store=store)
    with TestClient(app):
        pass
    assert store.list_attachments(active_only=False) == []


def test_knowledge_list_publishes_ingestion_limits(kb_client, settings):
    test_client, _ = kb_client
    payload = test_client.get("/v1/knowledge/bases").json()
    limits = payload["limits"]
    assert limits["max_attachments_per_request"] == settings.retrieval.max_attachments_per_request
    assert limits["attachment_retention_hours"] == settings.retrieval.attachment_retention_hours
    assert set(limits["supported_formats"]) == {
        "text", "markdown", "csv", "tsv", "json", "jsonl", "html", "pdf", "docx", "odt"
    }
