# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

import asyncio
import json
import logging
from pathlib import Path

from literesident.models import GenerationStats
from literesident.telemetry import GenerationMonitor, TelemetryService, configure_logging
from literesident.telemetry.monitor import _backend_process_pids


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
    logging.getLogger("literesident").info("test message")
    logging.getLogger("literesident.requests").info('{"event":"test"}')
    for handler in logging.getLogger("literesident").handlers:
        handler.flush()
    for handler in logging.getLogger("literesident.requests").handlers:
        handler.flush()
    assert (logs_dir / "literesident.log").is_file()
    assert (logs_dir / "requests.jsonl").is_file()


def test_rejections_are_recorded_as_their_own_event(settings, tmp_path: Path):
    logs_dir = tmp_path / "logs"
    configure_logging(settings, logs_dir)
    settings.telemetry.log_prompts = False
    service = TelemetryService(settings)
    service.record_rejection(
        request_id="reject-1",
        model="test-model",
        reason="message 1 is 100,001 characters, over the 100,000 allowed in one turn",
    )
    for handler in logging.getLogger("literesident.requests").handlers:
        handler.flush()

    rows = [
        json.loads(line)
        for line in (logs_dir / "requests.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 1
    assert rows[0]["event"] == "rejected"
    assert rows[0]["model"] == "test-model"
    assert "100,000" in rows[0]["error"]
    assert "prompt" not in rows[0]
    # A rejection is not the last generation the API reported.
    assert service.last_record is None
