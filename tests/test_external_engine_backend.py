# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Offline tests for the opt-in external-engine path.

Nothing here installs, downloads or starts a real program: the engine's HTTP server is a mock
transport and its process is a recorded fake. What the suite has to prove is the policy - the
engine holds local RAM so the guard charges it, it is never chosen as the resident runtime, an
answer from it says so, and a request it cannot honour fails instead of being rerouted.
"""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from literesident.api import create_app
from literesident.config import (
    ExternalEngineLaunchSettings,
    ExternalEngineSettings,
    external_engine_key,
    is_external_backend,
    is_provider_backend,
    load_settings,
)
from literesident.models.base import BackendError, GenerationRequest
from literesident.models.external_engine import EXTERNAL_RUNTIME_NOTE, ExternalEngineBackend
from literesident.models.guard import RamBudgetError
from literesident.models.registry import ModelRegistry, ModelSpec, RegistryError
from literesident.models.resident import ResidentModel, build_backend
from tests.fakes import FakeBackend, FakeResident, completion_events


def collect(stream):
    async def run():
        return [event async for event in stream]

    return asyncio.run(run())


BYTES_PER_GB = 1024**3


@pytest.fixture(autouse=True)
def _free_ram_is_not_a_machine_variable(monkeypatch):
    """The 12.9 GiB engine profile must be judged against a pinned reading, not this laptop's.

    Without it the suite passes only while nothing is loaded: a resident model on the same machine
    drops free RAM below the projection and two policy tests fail on the developer's memory state.
    """
    monkeypatch.setattr(
        "literesident.models.guard.psutil.virtual_memory",
        lambda: SimpleNamespace(
            available=24 * BYTES_PER_GB,
            used=8 * BYTES_PER_GB,
            total=32 * BYTES_PER_GB,
            percent=25.0,
        ),
    )


def engine_config(**overrides):
    base = dict(
        base_url="http://coli.test/v1",
        enabled=True,
        display_name="Colibri",
        process_names=("coli",),
    )
    base.update(overrides)
    return ExternalEngineSettings(**base)


def enable_engine(settings, key="coli", **overrides):
    settings.backends.external[key] = engine_config(**overrides)
    return settings


def generation_request(**overrides):
    base = dict(model="coli-model", prompt="Hello", max_tokens=32, thinking=False)
    base.update(overrides)
    return GenerationRequest(**base)


def text_chunks(text=" streamed"):
    return [
        {"choices": [{"delta": {"content": text}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {"usage": {"prompt_tokens": 5, "completion_tokens": 2}},
    ]


def serving_transport(chunks, seen=None):
    """A transport that answers ``/models`` and streams an OpenAI-shaped completion."""
    body = "\n\n".join(f"data: {json.dumps(chunk)}" for chunk in chunks)
    body += "\n\ndata: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(str(request.url.path))
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "coli-model"}]})
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    return httpx.MockTransport(handler)


def refusing_transport(seen=None):
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(str(request.url.path))
        raise httpx.ConnectError("connection refused")

    return httpx.MockTransport(handler)


class FakeProcess:
    """Stands in for ``subprocess.Popen``: it records termination and answers ``poll``."""

    def __init__(self):
        self.pid = 4242
        self.returncode = None
        self.terminated = False
        self.killed = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 0

    def kill(self):
        self.killed = True
        self.returncode = -1

    def wait(self, timeout=None):
        return self.returncode


def external_backend(**overrides):
    transport = overrides.pop("transport", None) or serving_transport(text_chunks())
    return ExternalEngineBackend("coli", engine_config(**overrides), transport=transport)


# --------------------------------------------------------------------------------------
# Classification: local compute, not a provider, not a resident runtime
# --------------------------------------------------------------------------------------


def test_an_external_engine_is_local_compute_rather_than_a_provider():
    assert is_external_backend("external:coli") is True
    assert is_provider_backend("external:coli") is False
    assert external_engine_key("external:coli") == "coli"
    assert ModelSpec(name="coli-model", backend="external:coli").runs_remotely is False
    backend = external_backend()
    assert backend.runs_remotely is False
    # A whole-model fallback must never land here, so it does not advertise exclusive residency.
    assert backend.exclusive_model_residency is False
    assert backend.runtime_note == EXTERNAL_RUNTIME_NOTE


def test_a_malformed_engine_name_is_not_treated_as_an_engine():
    for name in ("external:", "external:Coli", "coli", "external:coli extra", "ollama"):
        assert external_engine_key(name) is None


def test_build_backend_refuses_an_engine_that_is_not_enabled():
    settings = load_settings(environ={})
    with pytest.raises(BackendError, match="not enabled"):
        build_backend("external:coli", settings)
    enable_engine(settings, enabled=False)
    with pytest.raises(BackendError, match="not enabled"):
        build_backend("external:coli", settings)


def test_build_backend_constructs_the_enabled_engine_and_keeps_its_id():
    settings = enable_engine(load_settings(environ={}))
    backend = build_backend("external:coli", settings)
    assert isinstance(backend, ExternalEngineBackend)
    assert backend.name == "external:coli"
    assert backend.supports_tools is False
    assert backend.owned_pid is None


# --------------------------------------------------------------------------------------
# Registry: an unenabled engine makes the profile unreachable, never rerouted
# --------------------------------------------------------------------------------------


def write_registry(tmp_path, body):
    path = tmp_path / "models.yaml"
    path.write_text(body, encoding="utf-8")
    return path


COLI_PROFILE = (
    "  coli-model:\n"
    "    backend: external:coli\n"
    "    role: general\n"
    "    estimated_ram_gb: 12.9\n"
    "    estimate_source: configured\n"
    "    context_tokens: 4096\n"
)


def test_the_registry_refuses_a_profile_whose_engine_is_disabled(tmp_path):
    path = write_registry(tmp_path, f"models:\n{COLI_PROFILE}")
    with pytest.raises(RegistryError, match="not enabled"):
        ModelRegistry.load(path)
    with pytest.raises(RegistryError, match="not enabled"):
        ModelRegistry.load(path, enabled_external_engines=())


def test_the_registry_accepts_the_profile_only_while_its_engine_is_enabled(tmp_path):
    registry = ModelRegistry.load(
        write_registry(tmp_path, f"models:\n{COLI_PROFILE}"),
        enabled_external_engines=("coli",),
    )
    spec = registry.get("coli-model")
    assert spec is not None
    assert spec.backend == "external:coli"
    assert spec.runs_remotely is False


def test_a_native_profile_loads_without_any_engine_configuration(tmp_path):
    registry = ModelRegistry.load(
        write_registry(tmp_path, "models:\n  coli-model:\n    backend: llama_cpp_sharded\n")
    )
    assert registry.get("coli-model").backend == "llama_cpp_sharded"


# --------------------------------------------------------------------------------------
# The backend itself
# --------------------------------------------------------------------------------------


def test_an_external_stream_reports_which_engine_answered():
    events = collect(external_backend().stream(generation_request()))
    assert "".join(event.text for event in events) == " streamed"
    assert events[-1].done
    assert events[-1].stats.backend == "external:coli"


def test_an_unreachable_engine_without_a_launch_command_fails_instead_of_moving():
    backend = ExternalEngineBackend(
        "coli", engine_config(), transport=refusing_transport()
    )
    with pytest.raises(BackendError, match="will not install it"):
        collect(backend.stream(generation_request()))
    assert backend.owned_pid is None


def test_an_engine_is_never_looked_up_on_the_path(tmp_path):
    started = []
    launch = ExternalEngineLaunchSettings(command="coli")
    backend = ExternalEngineBackend(
        "coli", engine_config(launch=launch), transport=refusing_transport(), popen=started.append
    )
    with pytest.raises(BackendError, match="absolute path"):
        backend._start(launch)
    assert started == []


def test_a_missing_executable_is_reported_rather_than_installed(tmp_path):
    launch = ExternalEngineLaunchSettings(command=str(tmp_path / "nope" / "coli.exe"))
    started = []
    backend = ExternalEngineBackend(
        "coli", engine_config(launch=launch), transport=refusing_transport(), popen=started.append
    )
    with pytest.raises(BackendError, match="will not download or install"):
        backend._start(launch)
    assert started == []


def test_an_engine_started_here_is_terminated_when_it_never_answers():
    process = FakeProcess()
    launch = ExternalEngineLaunchSettings(
        command=str(Path(__file__)), ready_timeout_seconds=0.2, poll_interval_seconds=0.01
    )
    backend = ExternalEngineBackend(
        "coli",
        engine_config(launch=launch),
        transport=refusing_transport(),
        popen=lambda argv, **kwargs: process,
    )
    with pytest.raises(BackendError, match="never answered"):
        collect(backend.stream(generation_request()))
    assert process.terminated is True
    assert backend.owned_pid is None


def test_a_process_started_for_this_engine_is_stopped_on_close():
    process = FakeProcess()
    backend = external_backend()
    backend._process = process
    assert backend.owned_pid == 4242
    asyncio.run(backend.close())
    assert process.terminated is True
    assert backend.owned_pid is None


def test_preloading_an_external_model_is_refused_plainly():
    with pytest.raises(BackendError, match="owns its own weights"):
        asyncio.run(external_backend().preload(generation_request()))


# --------------------------------------------------------------------------------------
# Resident integration: third cache, guard applies, no fallback
# --------------------------------------------------------------------------------------


def external_resident(monkeypatch, settings, engine, local):
    enable_engine(settings)
    settings.resident_model.model_name = "test-model"
    settings.resident_model.fallback_backend = None
    settings.hardware.min_free_after_load_gb = 0
    settings.telemetry.sample_interval_ms = 0

    def build(name, configured):
        return engine if is_external_backend(name) else local

    monkeypatch.setattr("literesident.models.resident.build_backend", build)
    registry = ModelRegistry(
        {
            "test-model": ModelSpec(name="test-model", estimated_ram_gb=0.5),
            "coli-model": ModelSpec(
                name="coli-model", backend="external:coli", estimated_ram_gb=12.9
            ),
        }
    )
    return ResidentModel(settings, registry)


def test_an_external_engine_never_joins_the_local_rotation(monkeypatch, settings):
    local = FakeBackend("llama_cpp_sharded", events=completion_events(model="test-model"))
    resident = external_resident(monkeypatch, settings, external_backend(), local)
    events = collect(resident.stream("Hello", model="coli-model"))
    assert "".join(event.text for event in events if not event.done) == " streamed"
    assert resident._backends == {"llama_cpp_sharded": local}
    assert list(resident._external_backends) == ["external:coli"]
    assert resident._provider_backends == {}
    assert asyncio.run(resident.select_backend()) == ("llama_cpp_sharded", "test-model")
    assert "external:coli" not in asyncio.run(resident.health()).backends
    assert local.requests == []


def test_an_unreachable_engine_is_not_answered_by_the_local_model(monkeypatch, settings):
    local = FakeBackend("llama_cpp_sharded", events=completion_events(model="test-model"))
    offline = ExternalEngineBackend("coli", engine_config(), transport=refusing_transport())
    resident = external_resident(monkeypatch, settings, offline, local)
    with pytest.raises(BackendError, match="will not install it"):
        collect(resident.stream("Hello", model="coli-model"))
    assert local.requests == []


def test_an_external_profile_pays_the_ram_guard(monkeypatch, settings):
    local = FakeBackend("llama_cpp_sharded")
    engine = external_backend()
    resident = external_resident(monkeypatch, settings, engine, local)
    decision = asyncio.run(resident._guard.check(engine, "coli-model", role="general"))
    # 12.9 GiB against a 20 GiB budget with the machine's own free RAM is the only thing that
    # decides here, so the figure - not the verdict - is the invariant this test owns.
    assert decision.projected_ram_gb == 12.9
    assert decision.budget_gb == settings.hardware.model_budget_gb


def test_a_profile_without_a_ram_figure_is_refused_rather_than_assumed_free(monkeypatch, settings):
    """The engine answers ``/models`` with no size, so nothing can be projected for it."""
    local = FakeBackend("llama_cpp_sharded", events=completion_events(model="test-model"))
    seen = []
    engine = ExternalEngineBackend(
        "coli",
        engine_config(),
        transport=serving_transport(text_chunks(), seen),
    )
    settings.resident_model.model_name = "test-model"
    settings.resident_model.fallback_backend = None
    settings.hardware.min_free_after_load_gb = 0

    def build(name, configured):
        return engine if is_external_backend(name) else local

    monkeypatch.setattr("literesident.models.resident.build_backend", build)
    registry = ModelRegistry(
        {
            "test-model": ModelSpec(name="test-model", estimated_ram_gb=0.5),
            "coli-model": ModelSpec(name="coli-model", backend="external:coli"),
        }
    )
    resident = ResidentModel(settings, registry)
    with pytest.raises(RamBudgetError, match="cannot be established"):
        collect(resident.stream("Hello", model="coli-model"))
    assert seen == ["/v1/models"]
    assert local.requests == []


def test_a_profile_that_would_break_the_budget_never_reaches_the_engine(monkeypatch, settings):
    settings.hardware.max_model_ram_gb = 4.0
    seen = []
    engine = ExternalEngineBackend(
        "coli", engine_config(), transport=serving_transport(text_chunks(), seen)
    )
    local = FakeBackend("llama_cpp_sharded", events=completion_events(model="test-model"))
    resident = external_resident(monkeypatch, settings, engine, local)
    with pytest.raises(RamBudgetError, match="RAM"):
        collect(resident.stream("Hello", model="coli-model"))
    assert seen == []
    assert local.requests == []


# --------------------------------------------------------------------------------------
# API surface: the label travels with the answer
# --------------------------------------------------------------------------------------


@pytest.fixture
def external_client(settings, tmp_path):
    enable_engine(settings)
    settings.paths.logs_dir = tmp_path / "logs"
    settings.paths.indexes_dir = tmp_path / "indexes"
    settings.paths.cache_dir = tmp_path / "cache"
    settings.paths.knowledge_dir = tmp_path / "knowledge"
    settings.telemetry.log_prompts = False
    registry_path = write_registry(
        tmp_path,
        "models:\n"
        f"{COLI_PROFILE}"
        "  test-model:\n"
        "    backend: llama_cpp_sharded\n"
        "    role: resident\n"
        "    estimated_ram_gb: 0.5\n",
    )
    resident = FakeResident()
    resident.configured_model = "coli-model"
    resident.active_backend = "external:coli"
    app = create_app(settings, resident=resident, registry_path=registry_path)
    with TestClient(app) as client:
        yield client, resident, settings


def payload(**overrides):
    base = {"model": "coli-model", "messages": [{"role": "user", "content": "Hello"}]}
    base.update(overrides)
    return base


def test_chat_metadata_names_the_external_runtime(external_client):
    client, _, _ = external_client
    body = client.post("/v1/chat/completions", json=payload()).json()
    assert body["literesident"]["backend"] == "external:coli"
    assert body["literesident"]["runtime_note"] == EXTERNAL_RUNTIME_NOTE


def test_streamed_metadata_names_the_external_runtime_too(external_client):
    client, _, _ = external_client
    lines = [
        json.loads(line[6:])
        for line in client.post("/v1/chat/completions", json=payload(stream=True)).text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    final = [item for item in lines if "literesident" in item][-1]
    assert final["literesident"]["runtime_note"] == EXTERNAL_RUNTIME_NOTE


def test_bootstrap_labels_the_external_model_row(external_client):
    client, _, _ = external_client
    models = client.get("/v1/ui/bootstrap").json()["models"]
    entry = [model for model in models if model["id"] == "coli-model"][0]
    assert entry["backend"] == "external:coli"
    assert entry["external_engine"] == "Colibri"
    assert entry["runtime_note"] == EXTERNAL_RUNTIME_NOTE
    assert entry["remote"] is False
    native = [model for model in models if model["id"] == "test-model"][0]
    assert native["external_engine"] is None and native["runtime_note"] is None


def test_a_tools_request_to_an_engine_without_tool_support_is_refused(external_client):
    client, _, _ = external_client
    tools = [{"type": "function", "function": {"name": "lookup"}}]
    response = client.post("/v1/chat/completions", json=payload(tools=tools))
    assert response.status_code == 400
    assert "supports_tools" in response.json()["error"]["message"]
    assert client.post("/v1/chat/completions", json=payload()).status_code == 200


def test_a_tools_request_reaches_an_engine_that_documents_tool_support(external_client):
    client, resident, settings = external_client
    settings.backends.external["coli"].supports_tools = True
    response = client.post(
        "/v1/chat/completions",
        json=payload(tools=[{"type": "function", "function": {"name": "lookup"}}]),
    )
    assert response.status_code == 200
    assert resident.generate_options["prompt"] == "Hello"
