# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Append-only token-usage ledger with rolling period summaries.

Every completed generation appends one JSON line with the prompt and output token
counts. The ledger is ordinary text on disk, so totals survive restarts and can be
inspected without the app. Summaries are derived on read for the current local day,
the last 7 and 30 days, and all time.
"""

import json
import logging
import threading
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

PERIODS: tuple[str, ...] = ("today", "7d", "30d", "all")
PERIOD_DAYS: dict[str, int | None] = {"today": 1, "7d": 7, "30d": 30, "all": None}
PERIOD_LABELS: dict[str, str] = {
    "today": "Today",
    "7d": "Last 7 days",
    "30d": "Last 30 days",
    "all": "All time",
}

TokenSource = Literal["backend", "estimated"]


class UsageRecord(BaseModel):
    timestamp: datetime
    day: date
    model: str
    backend: str | None = None
    input_tokens: int
    output_tokens: int
    input_source: TokenSource = "backend"
    output_source: TokenSource = "backend"


class PeriodUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    requests: int = 0
    estimated_tokens: int = 0


class ModelUsage(PeriodUsage):
    model: str


class PeriodBreakdown(BaseModel):
    usage: PeriodUsage
    models: list[ModelUsage]


class DailyUsage(BaseModel):
    day: date
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    requests: int = 0


class UsageSummary(BaseModel):
    generated_at: datetime
    today: date
    ledger_path: str
    periods: dict[str, PeriodBreakdown]
    daily: list[DailyUsage]


def _as_count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _as_source(value: Any) -> TokenSource:
    return value if value == "backend" else "estimated"


UsageEntry = tuple[date, str, str | None, int, int, TokenSource, TokenSource]


def _parse_record(raw: Any) -> UsageEntry | None:
    if not isinstance(raw, dict):
        return None
    try:
        day = date.fromisoformat(str(raw.get("day")))
    except ValueError:
        return None
    model = raw.get("model")
    if not isinstance(model, str) or not model:
        model = "unknown"
    backend = raw.get("backend")
    if not isinstance(backend, str) or not backend:
        backend = None
    input_tokens = _as_count(raw.get("input_tokens"))
    output_tokens = _as_count(raw.get("output_tokens"))
    if input_tokens is None or output_tokens is None:
        return None
    return (
        day,
        model,
        backend,
        input_tokens,
        output_tokens,
        _as_source(raw.get("input_source")),
        _as_source(raw.get("output_source")),
    )


class UsageLedger:
    """Persist token counts as JSON lines and aggregate them over time."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._lock = threading.Lock()
        self._logger = logging.getLogger("literesident.usage")

    @property
    def path(self) -> Path:
        return self._path

    def record(
        self,
        *,
        model: str,
        backend: str | None,
        input_tokens: int,
        output_tokens: int,
        input_source: TokenSource = "backend",
        output_source: TokenSource = "backend",
        now: datetime | None = None,
    ) -> UsageRecord:
        moment = now or datetime.now(UTC)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        moment = moment.astimezone(UTC)
        entry = UsageRecord(
            timestamp=moment,
            day=moment.astimezone().date(),
            model=model or "unknown",
            backend=backend,
            input_tokens=max(0, input_tokens),
            output_tokens=max(0, output_tokens),
            input_source=input_source,
            output_source=output_source,
        )
        line = json.dumps(entry.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":"))
        try:
            with self._lock:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
                    handle.flush()
        except OSError as exc:
            # Accounting must never fail a completed generation.
            self._logger.warning("could not append usage ledger %s: %s", self._path, exc)
        return entry

    def _entries(self) -> list[UsageEntry]:
        try:
            text = self._path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        except OSError as exc:
            self._logger.warning("could not read usage ledger %s: %s", self._path, exc)
            return []
        entries = []
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                continue
            parsed = _parse_record(raw)
            if parsed is not None:
                entries.append(parsed)
        return entries

    def summary(self, *, now: datetime | None = None, daily_days: int = 30) -> UsageSummary:
        moment = now or datetime.now(UTC)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        moment = moment.astimezone(UTC)
        today = moment.astimezone().date()
        starts = {
            period: None if days is None else today - timedelta(days=days - 1)
            for period, days in PERIOD_DAYS.items()
        }
        usage: dict[str, PeriodUsage] = {period: PeriodUsage() for period in PERIODS}
        models: dict[str, dict[str, ModelUsage]] = {period: {} for period in PERIODS}
        daily_start = today - timedelta(days=max(1, daily_days) - 1)
        daily: dict[date, DailyUsage] = {}
        for offset in range(max(1, daily_days)):
            day = daily_start + timedelta(days=offset)
            daily[day] = DailyUsage(day=day)

        for day, name, _backend, input_tokens, output_tokens, input_source, output_source in (
            self._entries()
        ):
            estimated = (input_tokens if input_source == "estimated" else 0) + (
                output_tokens if output_source == "estimated" else 0
            )
            for period, start in starts.items():
                if start is not None and day < start:
                    continue
                totals = usage[period]
                totals.input_tokens += input_tokens
                totals.output_tokens += output_tokens
                totals.total_tokens += input_tokens + output_tokens
                totals.requests += 1
                totals.estimated_tokens += estimated
                per_model = models[period].setdefault(name, ModelUsage(model=name))
                per_model.input_tokens += input_tokens
                per_model.output_tokens += output_tokens
                per_model.total_tokens += input_tokens + output_tokens
                per_model.requests += 1
                per_model.estimated_tokens += estimated
            bucket = daily.get(day)
            if bucket is not None:
                bucket.input_tokens += input_tokens
                bucket.output_tokens += output_tokens
                bucket.total_tokens += input_tokens + output_tokens
                bucket.requests += 1

        periods = {
            period: PeriodBreakdown(
                usage=usage[period],
                models=sorted(
                    models[period].values(),
                    key=lambda entry: (-entry.total_tokens, -entry.requests, entry.model),
                ),
            )
            for period in PERIODS
        }
        return UsageSummary(
            generated_at=moment,
            today=today,
            ledger_path=str(self._path),
            periods=periods,
            daily=[daily[day] for day in sorted(daily)],
        )