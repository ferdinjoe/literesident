# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

import json

import pytest
from fastapi.testclient import TestClient

from literesident.api import create_app
from literesident.api.schemas import token_usage
from literesident.models import BackendUnavailableError, RamBudgetError
from literesident.models.base import GenerationStats, LoadedModel, RemoteModel
from literesident.models.context import ContextOverflowError
from literesident.models.guard import RamDecision
from literesident.models.registry import EstimateSource
from literesident.telemetry import TelemetryService, UsageLedger
from tests.fakes import FakeResident


@pytest.fixture
def client(settings, tmp_path):
    settings.paths.logs_dir = tmp_path / "logs"
    settings.paths.indexes_dir = tmp_path / "indexes"
    settings.paths.cache_dir = tmp_path / "cache"
    settings.paths.knowledge_dir = tmp_path / "knowledge"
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
    assert 'id="openUsage"' in response.text
    assert "Start Ollama" not in response.text
    # The script and stylesheet are separate files so the page can demand script-src 'self'.
    assert "<script>" not in response.text, "inline script would need CSP exceptions"
    assert 'src="/app.js"' in response.text
    assert 'href="/app.css"' in response.text


def test_ui_assets_are_served_locally_with_security_headers(client):
    test_client, _, _ = client
    script = test_client.get("/app.js")
    assert script.status_code == 200
    assert script.headers["content-type"].startswith("text/javascript")
    assert "Native layer shards" in script.text
    assert r"scripts\\generate_runtime_shards.py" in script.text
    assert "selected?.backend !== 'ollama'" not in script.text
    assert "/v1/usage" in script.text
    stylesheet = test_client.get("/app.css")
    assert stylesheet.status_code == 200
    assert stylesheet.headers["content-type"].startswith("text/css")
    for response in (test_client.get("/"), script, stylesheet):
        policy = response.headers["content-security-policy"]
        assert "script-src 'self'" in policy
        assert "unsafe-inline" not in policy
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["x-frame-options"] == "DENY"


def test_connect_guide_is_served_as_markdown(client):
    """The guide must be reachable as a plain document, under the same CSP as the UI."""
    test_client, _, _ = client
    response = test_client.get("/connect-a-model.md")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/markdown")
    policy = response.headers["content-security-policy"]
    assert "script-src 'self'" in policy and "unsafe-inline" not in policy
    body = response.text
    for marker in (
        "## 1. A GGUF file on this machine",
        "## 4. A cloud vendor whose wire format is OpenAI-compatible",
        "## 7. A protocol nobody has written yet",
        "build_backend(",
        "InferenceBackend",
        "LITERESIDENT__PROVIDERS__AZURE_OPENAI__BASE_URL",
    ):
        assert marker in body, marker
    assert "<script" not in body


def test_connect_guide_route_stays_out_of_the_openapi_schema(client):
    test_client, _, _ = client
    schema = test_client.get("/openapi.json").json()
    assert "/connect-a-model.md" not in schema["paths"]


def test_ui_bootstrap_reports_qwen38_install_state(client):
    test_client, _, _ = client
    response = test_client.get("/v1/ui/bootstrap")
    assert response.status_code == 200
    body = response.json()
    assert body["configured_model"] == "test-model"
    assert body["deep_model"]["model_name"] == "qwen38-27b-cpu"
    assert body["shards"] == {"runtime_attached": False, "active_model": None}
    qwen38 = next(model for model in body["models"] if model["id"] == "qwen38-27b-cpu")
    assert qwen38["label"] == "Qwen3.8 27B CPU"
    assert qwen38["installed"] is False
    assert qwen38["loaded"] is False
    assert qwen38["estimated_ram_gb"] == 11.5


def test_ui_bootstrap_marks_profiles_that_cannot_silence_thinking(client):
    test_client, _, _ = client
    response = test_client.get("/v1/ui/bootstrap")
    assert response.status_code == 200
    by_id = {model["id"]: model for model in response.json()["models"]}
    assert by_id["param2-17b-a2-4b-cpu"]["thinking_locked"] is True
    assert by_id["deepseek-r1:14b"]["thinking_locked"] is True
    assert by_id["qwen38-27b-cpu"]["thinking_locked"] is False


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


def test_ui_bootstrap_reports_observed_native_shard_status(client, monkeypatch):
    test_client, resident, _ = client
    status = {
        "runtime_attached": True,
        "capability": "windows-native-layer-stream-v1",
        "active_model": "test-model",
        "stream_shards": 2,
        "failures": 0,
    }

    async def shard_status():
        return status

    monkeypatch.setattr(resident, "shard_status", shard_status)
    response = test_client.get("/v1/ui/bootstrap")
    assert response.status_code == 200
    assert response.json()["shards"] == status


def test_ui_bootstrap_preserves_native_loading_state(client, monkeypatch):
    test_client, resident, _ = client
    status = {
        "runtime_attached": False,
        "loading": True,
        "active_model": "test-model",
    }

    async def shard_status():
        return status

    monkeypatch.setattr(resident, "shard_status", shard_status)
    response = test_client.get("/v1/ui/bootstrap")
    assert response.status_code == 200
    assert response.json()["shards"] == status


def test_ui_bootstrap_reports_additional_installed_coding_model(client, monkeypatch):
    test_client, resident, _ = client

    async def installed_models():
        return [
            RemoteModel(name="test-model", size_gb=1.0),
            RemoteModel(name="qwen2.5-coder:7b", size_gb=4.53),
        ]

    resident.loaded = [LoadedModel(name="qwen2.5-coder:7b")]
    monkeypatch.setattr(resident, "list_models", installed_models)
    response = test_client.get("/v1/ui/bootstrap")
    assert response.status_code == 200
    coder = next(
        model
        for model in response.json()["models"]
        if model["id"] == "qwen2.5-coder:7b"
    )
    assert coder["installed"] is True
    assert coder["available"] is True
    assert coder["loaded"] is True
    assert coder["context_tokens"] == 4096
    assert coder["estimated_ram_gb"] == 6.0
    assert coder["quantization"] == "Q4_K_M"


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


# --------------------------------------------------------------------------------------
# Cloud providers: selecting a model the vendor serves
# --------------------------------------------------------------------------------------


def give_openai_key(settings):
    """The seam load_settings uses when a key exists in .env or the process environment."""
    settings._provider_api_keys = {"openai": "sk-test-key-value"}


def test_a_cloud_reference_can_answer_a_chat_request(client, settings):
    test_client, resident, _ = client
    give_openai_key(settings)
    response = test_client.post(
        "/v1/chat/completions",
        json={
            "model": "@openai:gpt-4o-mini",
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )
    assert response.status_code == 200
    assert resident.generate_options["model"] == "@openai:gpt-4o-mini"


def test_load_endpoint_refuses_to_preload_a_cloud_reference(client, settings):
    test_client, resident, _ = client
    give_openai_key(settings)
    response = test_client.post("/v1/models/load", json={"model": "@openai:gpt-4o-mini"})
    assert response.status_code == 400
    assert "provider" in response.json()["error"]["message"]
    assert resident.load_options == {}


def test_provider_models_lists_references_then_serves_them_from_cache(client, settings):
    test_client, resident, _ = client
    give_openai_key(settings)
    resident.provider_catalogue = ["gpt-4o-mini", "gpt-4o"]
    body = test_client.get("/v1/providers/openai/models").json()
    assert body["cached"] is False
    assert [model["ref"] for model in body["models"]] == ["@openai:gpt-4o", "@openai:gpt-4o-mini"]
    assert [model["id"] for model in body["models"]] == ["gpt-4o", "gpt-4o-mini"]
    assert all(model["provider"] == "openai" for model in body["models"])
    assert resident.provider_requests == ["openai"]
    assert test_client.get("/v1/providers/openai/models").json()["cached"] is True
    assert resident.provider_requests == ["openai"]
    assert test_client.get(
        "/v1/providers/openai/models", params={"refresh": True}
    ).json()["cached"] is False
    assert resident.provider_requests == ["openai", "openai"]


def test_provider_models_needs_a_key_before_it_calls_the_vendor(client):
    test_client, resident, _ = client
    response = test_client.get("/v1/providers/openai/models")
    assert response.status_code == 400
    assert "OPENAI_API_KEY" in response.json()["error"]["message"]
    assert resident.provider_requests == []


def test_provider_models_rejects_a_name_that_is_not_a_provider(client):
    test_client, _, _ = client
    assert test_client.get("/v1/providers/nope/models").status_code == 404


def test_models_endpoint_is_openai_shaped(client):
    test_client, _, _ = client
    response = test_client.get("/v1/models")
    assert response.status_code == 200
    assert response.json()["object"] == "list"
    assert response.json()["data"][0]["id"] == "test-model"


def test_usage_endpoint_lists_models_and_zero_totals(client):
    test_client, _, _ = client
    response = test_client.get("/v1/usage")
    assert response.status_code == 200
    body = response.json()
    assert set(body["periods"]) == {"today", "7d", "30d", "all"}
    assert body["periods"]["today"]["usage"] == {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "requests": 0,
        "estimated_tokens": 0,
    }
    qwen38 = next(model for model in body["models"] if model["id"] == "qwen38-27b-cpu")
    assert qwen38["label"] == "Qwen3.8 27B CPU"
    assert qwen38["role"] == "resident"
    assert len(body["daily"]) == 30
    assert body["daily"][-1]["day"] == body["today"]
    assert body["ledger_path"].endswith("usage_ledger.jsonl")


def test_usage_endpoint_counts_streamed_and_buffered_generations(client):
    test_client, _, _ = client
    buffered = test_client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}]},
    )
    streamed = test_client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}], "stream": True},
    )
    assert buffered.status_code == 200
    assert streamed.status_code == 200

    today = test_client.get("/v1/usage").json()["periods"]["today"]

    assert today["usage"] == {
        "input_tokens": 14,
        "output_tokens": 5,
        "total_tokens": 19,
        "requests": 2,
        "estimated_tokens": 0,
    }
    assert [entry["model"] for entry in today["models"]] == ["test-model"]


def test_usage_endpoint_survives_unwritable_ledger(client, tmp_path):
    test_client, _, _ = client
    blocker = tmp_path / "blocked"
    blocker.write_text("occupied", encoding="utf-8")
    test_client.app.state.usage_ledger = UsageLedger(blocker / "usage_ledger.jsonl")

    response = test_client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}]},
    )

    assert response.status_code == 200
    usage = test_client.get("/v1/usage")
    assert usage.status_code == 200
    assert usage.json()["periods"]["all"]["usage"]["requests"] == 0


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
    assert body["literesident"]["tokens"] == {
        "input_tokens": 7,
        "output_tokens": 3,
        "total_tokens": 10,
        "input_source": "backend",
        "output_source": "backend",
    }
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
    assert payloads[-1]["literesident"]["tokens"] == {
        "input_tokens": 7,
        "output_tokens": 2,
        "total_tokens": 9,
        "input_source": "backend",
        "output_source": "backend",
    }
    assert payloads[-1]["literesident"]["stats"]["backend"] == "fake"
    assert telemetry.last_record.stats is not None


def test_streamed_reasoning_gets_its_own_delta_field(client):
    test_client, resident, _ = client
    resident.reasoning = "Thinking hard"
    response = test_client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}], "stream": True},
    )
    assert response.status_code == 200
    payloads = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]
    deltas = [choice["delta"] for payload in payloads for choice in payload["choices"]]
    assert "".join(delta.get("reasoning_content") or "" for delta in deltas) == "Thinking hard"
    # The thinking phase never lands in the answer: the two channels stay apart on the wire.
    assert "".join(delta.get("content") or "" for delta in deltas) == "Hello world"
    assert all("reasoning_content" not in delta or "content" not in delta for delta in deltas)


def test_buffered_response_reports_reasoning_separately(client):
    test_client, resident, _ = client
    resident.reasoning = "Thinking hard"
    response = test_client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}]},
    )
    assert response.status_code == 200
    message = response.json()["choices"][0]["message"]
    assert message["content"] == "Hello from fake"
    assert message["reasoning_content"] == "Thinking hard"


def test_buffered_response_omits_reasoning_for_a_model_that_does_not_think(client):
    test_client, _, _ = client
    response = test_client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}]},
    )
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"].get("reasoning_content") is None


def test_token_usage_marks_estimated_counts():
    flag = token_usage(
        GenerationStats(
            model="test-model",
            backend="fake",
            prompt_tokens_estimated=120,
            completion_tokens=8,
            token_counts="estimated",
            total_latency_s=1.0,
        )
    )
    assert flag.input_tokens == 120
    assert flag.output_tokens == 8
    assert flag.total_tokens == 128
    assert flag.input_source == "estimated"
    assert flag.output_source == "estimated"


def test_token_usage_marks_backend_counts():
    flag = token_usage(
        GenerationStats(
            model="test-model",
            backend="fake",
            prompt_tokens=1024,
            completion_tokens=256,
            token_counts="backend",
            total_latency_s=1.0,
        )
    )
    assert (flag.input_tokens, flag.output_tokens, flag.total_tokens) == (1024, 256, 1280)
    assert flag.input_source == "backend"
    assert flag.output_source == "backend"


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


def test_lifespan_restores_a_native_runtime_left_by_a_previous_process(settings, tmp_path):
    settings.paths.logs_dir = tmp_path / "logs"
    settings.paths.cache_dir = tmp_path / "cache"
    settings.paths.indexes_dir = tmp_path / "indexes"
    settings.paths.knowledge_dir = tmp_path / "knowledge"
    resident = FakeResident()
    calls = []

    async def restore_native_runtime():
        calls.append(True)
        return {"adopted": True, "model": "qwen38-27b-cpu", "reaped": 1, "error": None}

    resident.restore_native_runtime = restore_native_runtime
    app = create_app(settings, resident=resident)

    with TestClient(app):
        pass

    assert calls == [True]


def test_openai_content_parts_and_the_developer_role_reach_the_model(client):
    test_client, resident, _ = client
    response = test_client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [
                {"role": "developer", "content": "Answer briefly."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Name the capital of France."},
                        {"type": "image_url", "image_url": {"url": "https://example.invalid.png"}},
                    ],
                },
            ],
        },
    )
    assert response.status_code == 200
    assert resident.generate_options["prompt"] == "Name the capital of France."
    assert resident.generate_options["system_prompt"] == "Answer briefly."


def test_an_assistant_turn_without_content_is_history_not_a_rejection(client):
    test_client, resident, _ = client
    response = test_client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [
                {"role": "user", "content": "Read the file."},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1"}]},
                {"role": "user", "content": "Now summarise it."},
            ],
        },
    )
    assert response.status_code == 200
    assert resident.generate_options["prompt"] == "Now summarise it."
    assert [message.content for message in resident.generate_options["context"]] == [
        "Read the file.",
        "",
    ]


def test_a_rejected_body_is_recorded_so_the_reason_survives_the_client(client, settings):
    test_client, _, _ = client
    response = test_client.post(
        "/v1/chat/completions",
        json={"model": "test-model", "messages": [{"role": "user", "content": "x" * 100_001}]},
    )
    assert response.status_code == 422
    assert "over the 100,000 allowed in one turn" in response.json()["error"]["message"]

    rows = [
        json.loads(line)
        for line in (settings.paths.logs_dir / "requests.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    rejected = [row for row in rows if row["event"] == "rejected"]
    assert len(rejected) == 1
    assert rejected[0]["model"] == "test-model"
    assert "100,000" in rejected[0]["error"]
    assert all(row["event"] != "rejected" for row in rows if row["event"] == "generation")
