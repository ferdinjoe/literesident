# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Rotating application logs and privacy-conscious JSONL telemetry."""

import json
import logging
import re
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from literesident.config import Settings
from literesident.models.base import GenerationStats

#: A failure worth keeping is a sentence long. Anything past it is an echoed request body.
_ERROR_LOG_LIMIT = 400

#: Vendors echo request fields back in their 4xx bodies, and a backend failure can quote the
#: prompt it choked on. ``log_prompts: false`` has to mean the ledger stays clean of both.
_ECHOED_BODY = re.compile(r"\{.*?\}|\[.*?\]|<[^<>\n]{1,400}>", re.DOTALL)


def redact_error(error: str | None, *, log_prompts: bool) -> str | None:
    """Strip echoed request material from a failure message before it is persisted."""
    if error is None or log_prompts:
        return error
    stripped = _ECHOED_BODY.sub("[omitted]", error)
    return re.sub(r"\s+", " ", stripped).strip()[:_ERROR_LOG_LIMIT]


class TelemetryRecord(BaseModel):
    request_id: str
    event: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    model: str | None = None
    backend: str | None = None
    prompt: str | None = None
    stats: GenerationStats | None = None
    error: str | None = None
    cache_hit: bool | None = None
    routing: dict[str, Any] | None = None


def _reset_handlers(logger: logging.Logger) -> None:
    for handler in logger.handlers:
        handler.close()
    logger.handlers.clear()


def configure_logging(settings: Settings, logs_dir: Path) -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    app_logger = logging.getLogger("literesident")
    _reset_handlers(app_logger)
    app_logger.setLevel(settings.telemetry.log_level)
    app_logger.propagate = False

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    app_logger.addHandler(console)

    file_handler = RotatingFileHandler(
        logs_dir / "literesident.log",
        maxBytes=settings.telemetry.log_max_bytes,
        backupCount=settings.telemetry.log_backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    app_logger.addHandler(file_handler)

    for name, filename in (
        ("literesident.requests", "requests.jsonl"),
        ("literesident.performance", "performance.jsonl"),
    ):
        telemetry_logger = logging.getLogger(name)
        _reset_handlers(telemetry_logger)
        telemetry_logger.setLevel(logging.INFO)
        telemetry_logger.propagate = False
        handler = RotatingFileHandler(
            logs_dir / filename,
            maxBytes=settings.telemetry.log_max_bytes,
            backupCount=settings.telemetry.log_backup_count,
            encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        telemetry_logger.addHandler(handler)


class TelemetryService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._last_record: TelemetryRecord | None = None
        self._logger = logging.getLogger("literesident.telemetry")

    def record_generation(
        self,
        *,
        request_id: str,
        model: str,
        backend: str,
        prompt: str,
        stats: GenerationStats | None = None,
        error: str | None = None,
        cache_hit: bool | None = None,
        routing: dict[str, Any] | None = None,
    ) -> TelemetryRecord:
        error = redact_error(error, log_prompts=self._settings.telemetry.log_prompts)
        record = TelemetryRecord(
            request_id=request_id,
            event="generation",
            model=model,
            backend=backend,
            prompt=prompt if self._settings.telemetry.log_prompts else None,
            stats=stats,
            error=error,
            cache_hit=cache_hit,
            routing=routing,
        )
        self._last_record = record
        payload = record.model_dump(mode="json", exclude_none=True)
        if self._settings.telemetry.log_requests:
            logging.getLogger("literesident.requests").info(json.dumps(payload, ensure_ascii=False))
        if self._settings.telemetry.log_performance and stats is not None:
            logging.getLogger("literesident.performance").info(
                json.dumps(payload, ensure_ascii=False)
            )
        self._logger.info(
            "request=%s model=%s backend=%s latency=%s error=%s",
            request_id,
            model,
            backend,
            f"{stats.total_latency_s:.3f}s" if stats else None,
            error,
        )
        return record

    def record_rejection(self, *, request_id: str, model: str | None, reason: str) -> None:
        """Persist a body the API refused before any model saw it.

        A 422 used to leave no trace: the response explained the bound, but once the client
        dropped the body — or the page reloaded — nothing in ``requests.jsonl`` said a request
        was rejected or why. This is that record.
        """
        record = TelemetryRecord(
            request_id=request_id,
            event="rejected",
            model=model,
            error=redact_error(reason, log_prompts=self._settings.telemetry.log_prompts),
        )
        if self._settings.telemetry.log_requests:
            logging.getLogger("literesident.requests").info(
                json.dumps(record.model_dump(mode="json", exclude_none=True), ensure_ascii=False)
            )
        self._logger.info("request=%s rejected body: %s", request_id, record.error)

    @property
    def last_record(self) -> TelemetryRecord | None:
        return self._last_record.model_copy(deep=True) if self._last_record else None
