# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

import json
from datetime import UTC, datetime, timedelta

from literesident.telemetry import UsageLedger

NOW = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


def record(ledger: UsageLedger, days_ago: int, **kwargs) -> None:
    defaults = {"model": "test-model", "backend": "fake", "input_tokens": 0, "output_tokens": 0}
    defaults.update(kwargs)
    ledger.record(now=NOW - timedelta(days=days_ago), **defaults)


def test_summary_windows_and_per_model_breakdown(tmp_path):
    ledger = UsageLedger(tmp_path / "usage_ledger.jsonl")
    record(ledger, 0, model="alpha", input_tokens=100, output_tokens=50)
    record(ledger, 6, model="beta", input_tokens=10, output_tokens=5)
    record(
        ledger,
        10,
        model="alpha",
        input_tokens=20,
        output_tokens=10,
        input_source="estimated",
    )
    record(ledger, 40, model="gamma", input_tokens=1, output_tokens=1)

    summary = ledger.summary(now=NOW)

    today = summary.periods["today"].usage
    assert (today.input_tokens, today.output_tokens, today.total_tokens) == (100, 50, 150)
    assert today.requests == 1

    week = summary.periods["7d"].usage
    assert (week.input_tokens, week.output_tokens, week.requests) == (110, 55, 2)

    month = summary.periods["30d"]
    assert month.usage.total_tokens == 195
    assert month.usage.requests == 3
    assert month.usage.estimated_tokens == 20
    assert [entry.model for entry in month.models] == ["alpha", "beta"]
    alpha = month.models[0]
    assert (alpha.input_tokens, alpha.output_tokens, alpha.requests) == (120, 60, 2)

    everything = summary.periods["all"].usage
    assert (everything.total_tokens, everything.requests) == (197, 4)
    assert summary.today == NOW.date()


def test_summary_excludes_records_older_than_the_window(tmp_path):
    ledger = UsageLedger(tmp_path / "usage_ledger.jsonl")
    record(ledger, 7, input_tokens=9, output_tokens=9)
    summary = ledger.summary(now=NOW)
    assert summary.periods["7d"].usage.total_tokens == 0
    assert summary.periods["all"].usage.total_tokens == 18


def test_daily_series_covers_last_thirty_days_with_zero_fill(tmp_path):
    ledger = UsageLedger(tmp_path / "usage_ledger.jsonl")
    record(ledger, 0, input_tokens=5, output_tokens=6)
    record(ledger, 29, input_tokens=1, output_tokens=1)

    daily = ledger.summary(now=NOW).daily

    assert len(daily) == 30
    assert daily[0].day == NOW.date() - timedelta(days=29)
    assert daily[-1].day == NOW.date()
    assert daily[0].total_tokens == 2
    assert daily[-1].total_tokens == 11
    assert daily[15].total_tokens == 0
    assert sum(entry.total_tokens for entry in daily) == 13


def test_summary_skips_malformed_lines_and_survives_missing_file(tmp_path):
    path = tmp_path / "usage_ledger.jsonl"
    path.write_text(
        "not json\n"
        + json.dumps({"day": "nope", "input_tokens": 1, "output_tokens": 1})
        + "\n"
        + json.dumps(
            {"day": "2026-11-29", "model": "ok", "input_tokens": 3, "output_tokens": 0}
        )
        + "\n",
        encoding="utf-8",
    )

    summary = UsageLedger(path).summary(now=NOW)

    assert summary.periods["today"].usage.total_tokens == 3
    missing = UsageLedger(tmp_path / "absent.jsonl").summary(now=NOW)
    assert missing.periods["all"].usage.requests == 0
    assert len(missing.daily) == 30


def test_ledger_persists_across_instances(tmp_path):
    path = tmp_path / "usage_ledger.jsonl"
    record(UsageLedger(path), 0, input_tokens=4, output_tokens=2)

    summary = UsageLedger(path).summary(now=NOW)

    assert summary.periods["today"].usage.total_tokens == 6
    assert summary.ledger_path == str(path)


def test_write_failure_is_logged_not_raised(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("occupied", encoding="utf-8")
    ledger = UsageLedger(blocker / "usage_ledger.jsonl")

    ledger.record(model="m", backend="fake", input_tokens=1, output_tokens=1, now=NOW)

    assert ledger.summary(now=NOW).periods["all"].usage.requests == 0