import json

import pytest
from fastapi.testclient import TestClient

from literesident.api import create_app
from literesident.models import BackendUnavailableError, RamBudgetError
from literesident.models.base import LoadedModel, RemoteModel
from literesident.models.context import ContextOverflowError
from literesident.models.guard import RamDecision
from literesident.models.registry import EstimateSource
from literesident.telemetry import TelemetryService
from tests.fakes import FakeResident


@pytest.fixture
def client(settings, tmp_path):
    settings.paths.logs_dir = tmp_path / "logs"
    settings.paths.indexes_dir = tmp_path / "indexes"
    settings.paths.cache_dir = tmp_path / "cache"
    settings.telemetry.log_prompts = False
    resident = FakeResident()
    telemetry = TelemetryService(settings)
    app = create_app(settings, resident=resident, telemetry=telemetry)
    with TestClient(app) as test_client:
        yield test_client, resident, telemetry


def test_health_reports_backend_and_ram(client):
    test_client, _, _ = client
    response = test_client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["active_backend"] == "fake"
    assert body["ram"]["total_gb"] > 0
    assert body["backends"]["fake"]["reachable"] is True


def test_root_serves_local_chat_ui(client):
    test_client, _, _ = client
    response = test_client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "LiteResident" in response.text


def test_ui_bootstrap_reports_qwen38_install_state(client):
    test_client, _, _ = client
    response = test_client.get("/v1/ui/bootstrap")
    assert response.status_code == 200
    body = response.json()
    assert body["configured_model"] == "test-model"
    assert body["deep_model"]["model_name"] == "qwen38-27b-cpu"
    qwen38 = next(model for model in body["models"] if model["id"] == "qwen38-27b-cpu")
    assert qwen38["label"] == "Qwen3.8 27B CPU"
    assert qwen38["installed"] is False
    assert qwen38["loaded"] is False
    assert qwen38["estimated_ram_gb"] == 11.5


def test_ui_bootstrap_matches_implicit_latest_alias(client, monkeypatch):
    test_client, resident, _ = client

    async def installed_models():
        return [RemoteModel(name="qwen38-27b-cpu:latest", size_gb=9.75)]

    resident.loaded = [LoadedModel(name="qwen38-27b-cpu:latest")]
    monkeypatch.setattr(resident, "list_models", installed_models)
    response = test_client.get("/v1/ui/bootstrap")
    assert response.status_code == 200
    qwen38 = next(
        model
        for model in response.json()["models"]
        if model["id"] == "qwen38-27b-cpu"
    )
    assert qwen38["installed"] is True
    assert qwen38["available"] is True
    assert qwen38["loaded"] is True


def test_load_endpoint_uses_resident_cpu_profile(client):
    test_client, resident, _ = client
    response = test_client.post("/v1/models/load", json={"model": "qwen38-27b-cpu"})
    assert response.status_code == 200
    assert response.json() == {
        "model": "qwen38-27b-cpu",
        "backend": "fake",
        "loaded": True,
        "num_gpu": 0,
        "num_thread": 16,
        "context_tokens": 4096,
        "keep_alive": "30m",
    }
    assert resident.load_options == {"model": "qwen38-27b-cpu"}


def test_load_endpoint_rejects_unregistered_model(client):
    test_client, _, _ = client
    response = test_client.post("/v1/models/load", json={"model": "other"})
    assert response.status_code == 404


def test_models_endpoint_is_openai_shaped(client):
    test_client, _, _ = client
    response = test_client.get("/v1/models")
    assert response.status_code == 200
    assert response.json()["object"] == "list"
    assert response.json()["data"][0]["id"] == "test-model"


def test_non_streaming_chat_completion(client):
    test_client, resident, telemetry = client
    response = test_client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hello"},
            ],
            "max_tokens": 32,
            "frequency_penalty": 0.0,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"] == "Hello from fake"
    assert body["usage"]["total_tokens"] == 10
    assert body["literesident"]["cache_hit"] is False
    assert resident.generate_options["system_prompt"] == "Be concise."
    assert telemetry.last_record.prompt is None


def test_streaming_chat_completion_ends_with_done(client):
    test_client, _, telemetry = client
    response = test_client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
        },
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    lines = response.text.splitlines()
    assert "data: [DONE]" in lines
    payloads = [
        json.loads(line.removeprefix("data: ")) for line in lines if line.startswith("data: {")
    ]
    content = "".join(
        choice["delta"].get("content") or ""
        for payload in payloads
        for choice in payload["choices"]
    )
    assert content == "Hello world"
    assert payloads[-1]["choices"][0]["finish_reason"] == "stop"
    assert payloads[-1]["usage"]["completion_tokens"] == 2
    assert payloads[-1]["literesident"]["stats"]["backend"] == "fake"
    assert telemetry.last_record.stats is not None


def test_unconfigured_model_is_rejected(client):
    test_client, _, _ = client
    response = test_client.post(
        "/v1/chat/completions",
        json={"model": "other", "messages": [{"role": "user", "content": "Hello"}]},
    )
    assert response.status_code == 404


def test_registered_model_is_forwarded_to_resident(client):
    test_client, resident, _ = client
    response = test_client.post(
        "/v1/chat/completions",
        json={
            "model": "qwen38-27b-cpu",
            "messages": [{"role": "user", "content": "Hello"}],
            "thinking": True,
        },
    )
    assert response.status_code == 200
    assert resident.generate_options["model"] == "qwen38-27b-cpu"
    assert resident.generate_options["thinking"] is True


def test_unload_endpoint_uses_resident_model_manager(client):
    test_client, _, _ = client
    response = test_client.post("/v1/models/unload", json={"model": "test-model"})
    assert response.status_code == 200
    assert response.json() == {"unloaded": []}


def test_final_assistant_message_is_rejected(client):
    test_client, _, _ = client
    response = test_client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "assistant", "content": "Hello"}]},
    )
    assert response.status_code == 422


def test_backend_failure_returns_structured_503(client):
    test_client, resident, _ = client
    resident.error = BackendUnavailableError("backend offline")
    response = test_client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}]},
    )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "backend_unavailable"


def test_context_overflow_returns_400(client):
    test_client, resident, _ = client
    resident.error = ContextOverflowError("prompt too long")
    response = test_client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}]},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "context_overflow"


def test_ram_refusal_returns_decision_details(client):
    test_client, resident, _ = client
    resident.error = RamBudgetError(
        RamDecision(
            model="test-model",
            allowed=False,
            projected_ram_gb=21.0,
            estimate_source=EstimateSource.CONFIGURED,
            budget_gb=20.0,
            available_gb=10.0,
            minimum_free_after_load_gb=2.0,
            already_loaded=False,
            reason="too large",
        )
    )
    response = test_client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}]},
    )
    assert response.status_code == 503
    assert response.json()["error"]["details"]["decision"]["projected_ram_gb"] == 21.0


def test_status_includes_last_request(client):
    test_client, _, _ = client
    test_client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}]},
    )
    response = test_client.get("/v1/status")
    assert response.status_code == 200
    assert response.json()["last_request"]["event"] == "generation"
