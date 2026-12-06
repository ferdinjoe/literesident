import asyncio
import logging
from pathlib import Path

<<<<<<< HEAD
from literesident.models import GenerationStats
from literesident.telemetry import GenerationMonitor, TelemetryService, configure_logging
from literesident.telemetry.monitor import _backend_process_pids
=======
from qwencpu.models import GenerationStats
from qwencpu.telemetry import GenerationMonitor, TelemetryService, configure_logging
from qwencpu.telemetry.monitor import _backend_process_pids
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)


def test_backend_process_tree_includes_model_runner_but_not_unrelated_server():
    rows = [
        {"pid": 1, "ppid": None, "name": "ollama app.exe"},
        {"pid": 2, "ppid": 1, "name": "ollama.exe"},
        {"pid": 3, "ppid": 2, "name": "llama-server.exe"},
        {"pid": 4, "ppid": None, "name": "llama-server.exe"},
    ]
    selected = _backend_process_pids(rows, {"ollama", "ollama app"})
    assert selected == {1, 2, 3}


def test_generation_monitor_records_ram_and_cpu():
    stats = GenerationStats(model="test", backend="fake", completion_tokens=1)

    async def run():
        async with GenerationMonitor((), sample_interval_ms=0) as monitor:
            monitor.track_stats(stats)

    asyncio.run(run())
    assert stats.system_available_before_gb is not None
    assert stats.system_available_gb is not None
    assert stats.peak_cpu_percent is not None
    assert stats.peak_backend_rss_gb == 0.0


def test_telemetry_does_not_store_prompt_by_default(settings):
    settings.telemetry.log_prompts = False
    service = TelemetryService(settings)
    record = service.record_generation(
        request_id="request-1",
        model="test",
        backend="fake",
        prompt="private lesson content",
        stats=GenerationStats(model="test", backend="fake", completion_tokens=1),
    )
    assert record.prompt is None
    assert service.last_record.prompt is None


def test_rotating_logging_creates_expected_files(settings, tmp_path: Path):
    logs_dir = tmp_path / "logs"
    configure_logging(settings, logs_dir)
<<<<<<< HEAD
    logging.getLogger("literesident").info("test message")
    logging.getLogger("literesident.requests").info('{"event":"test"}')
    for handler in logging.getLogger("literesident").handlers:
        handler.flush()
    for handler in logging.getLogger("literesident.requests").handlers:
        handler.flush()
    assert (logs_dir / "literesident.log").is_file()
=======
    logging.getLogger("qwencpu").info("test message")
    logging.getLogger("qwencpu.requests").info('{"event":"test"}')
    for handler in logging.getLogger("qwencpu").handlers:
        handler.flush()
    for handler in logging.getLogger("qwencpu.requests").handlers:
        handler.flush()
    assert (logs_dir / "qwencpu.log").is_file()
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
    assert (logs_dir / "requests.jsonl").is_file()
