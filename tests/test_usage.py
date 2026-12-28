"""Tests for the local accounting independent of any cloud SDK."""

import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import UTC, datetime

import pytest

from md_to_audiobook.usage import (
    UsageError,
    UsageLedger,
    billing_period,
    voice_quota,
)

SKU, DEFAULT_LIMIT = voice_quota("de-DE-Chirp3-HD-Orus", None)
NOW = datetime(2026, 12, 31, 23, 59, tzinfo=UTC)


@pytest.fixture
def ledger(usage_path):
    result = UsageLedger(usage_path, clock=lambda: NOW)
    result.initialize()
    return result


def test_usage_bounds_persistence_and_initialization_is_idempotent(ledger):
    ledger.reserve(SKU, 10, 4)
    other = UsageLedger(ledger.path, clock=ledger.clock)
    other.initialize()
    assert other.check(SKU, 10, 6).remaining == 6
    other.reserve(SKU, 10, 6)
    assert ledger.check(SKU, 10, 0).used == 10
    with pytest.raises(UsageError, match="Monatslimit überschritten") as exc:
        ledger.reserve(SKU, 10, 1)
    assert "Limit: 10" in str(exc.value)
    assert "erfasster Verbrauch: 10" in str(exc.value)
    assert "Restkontingent: 0" in str(exc.value)
    assert "2027-01-01" in str(exc.value)
    assert other.check(SKU, 10, 0).used == 10


def test_independent_sku_and_shared_voice_family(ledger):
    same, _ = voice_quota("en-US-Chirp3-HD-Kore", None)
    other, other_limit = voice_quota("de-DE-Wavenet-H", None)
    assert same == SKU
    assert other != SKU and other_limit == 3_800_000
    ledger.reserve(SKU, DEFAULT_LIMIT, 15)
    assert ledger.check(same, DEFAULT_LIMIT, 0).used == 15
    assert ledger.check(other, other_limit, 0).used == 0


def test_inconsistent_limits_and_explicit_change(ledger):
    ledger.reserve(SKU, 10, 5)
    with pytest.raises(UsageError, match="Abweichendes Monatslimit"):
        ledger.reserve(SKU, 100, 1)
    with pytest.raises(UsageError, match="Abweichendes Monatslimit"):
        ledger.reserve(SKU, 0, 1)
    status = ledger.set_limit(SKU, 4)
    assert status.used == 5 and status.remaining == 0
    with pytest.raises(UsageError, match="Monatslimit überschritten"):
        ledger.reserve(SKU, 4, 1)
    ledger.set_limit(SKU, 0)
    ledger.reserve(SKU, 0, 20)
    assert ledger.check(SKU, 0, 0).used == 25
    assert ledger.check(SKU, 0, 1).remaining is None
    ledger.set_limit(SKU, 30)
    assert ledger.check(SKU, 30, 5).used == 25


@pytest.mark.parametrize(
    ("instant", "period", "next_offset"),
    [
        (datetime(2027, 1, 1, 7, 59, tzinfo=UTC), "2026-12", -8),
        (datetime(2027, 1, 1, 8, 0, tzinfo=UTC), "2027-01", -8),
        (datetime(2027, 7, 1, 6, 59, tzinfo=UTC), "2027-06", -7),
        (datetime(2027, 7, 1, 7, 0, tzinfo=UTC), "2027-07", -7),
    ],
)
def test_billing_period_pacific_time(instant, period, next_offset):
    actual, following = billing_period(instant)
    assert actual == period
    assert following.day == 1 and following.hour == 0
    assert following.utcoffset().total_seconds() == next_offset * 3600


def test_month_rollover_keeps_history(ledger):
    ledger.reserve(SKU, 10, 10)
    ledger.clock = lambda: datetime(2027, 1, 1, 8, tzinfo=UTC)
    ledger.reserve(SKU, 20, 1)
    assert ledger.check(SKU, 20, 0).used == 1
    with sqlite3.connect(ledger.path) as connection:
        assert connection.execute(
            "SELECT period, used_characters FROM monthly_usage ORDER BY period"
        ).fetchall() == [("2026-12", 10), ("2027-01", 1)]


def test_dry_run_and_missing_database_never_create_files(usage_path):
    ledger = UsageLedger(usage_path)
    for dry_run in (True, False):
        with pytest.raises(UsageError, match="erfasster Verbrauch: unbekannt"):
            ledger.check(SKU, 10, 1, dry_run=dry_run)
        assert not usage_path.parent.exists()
    with pytest.raises(UsageError, match="fehlt"):
        ledger.reserve(SKU, 0, 1)
    assert not usage_path.parent.exists()


def test_read_only_snapshot_no_reservation_or_file_changes(ledger):
    ledger.reserve(SKU, 10, 4)
    before = ledger.path.read_bytes(), ledger.path.stat().st_mtime_ns
    status = ledger.check(SKU, 10, 7, dry_run=True)
    assert not status.fits(7)
    assert status.fits(6)
    assert before == (ledger.path.read_bytes(), ledger.path.stat().st_mtime_ns)
    assert list(ledger.path.parent.iterdir()) == [ledger.path]


def test_corrupt_database_fails_closed_even_when_limit_disabled(ledger):
    ledger.path.write_bytes(b"corrupt")
    for action in (
        lambda: ledger.check(SKU, 0, 1, dry_run=True),
        lambda: ledger.reserve(SKU, 0, 1),
    ):
        with pytest.raises(UsageError, match="Restkontingent: unbekannt"):
            action()
    with pytest.raises(UsageError):
        ledger.initialize()
    assert ledger.path.read_bytes() == b"corrupt"


def test_locked_database_fails_closed(ledger, monkeypatch):
    real_connect = sqlite3.connect
    blocker = real_connect(ledger.path, isolation_level=None)
    blocker.execute("BEGIN EXCLUSIVE")

    def connect(*args, **kwargs):
        kwargs["timeout"] = 0.05
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect)
    try:
        with pytest.raises(UsageError, match="Keine Synthesefreigabe"):
            ledger.reserve(SKU, 10, 1)
    finally:
        blocker.close()
    assert ledger.check(SKU, 10, 0).used == 0


def test_deleted_database_not_recreated(ledger):
    ledger.reserve(SKU, 10, 1)
    ledger.path.unlink()
    with pytest.raises(UsageError, match="fehlt"):
        ledger.reserve(SKU, 10, 1)
    assert not ledger.path.exists()


def test_parallel_reservations_in_independent_processes(ledger):
    code = """
import sys
from datetime import datetime
from pathlib import Path
from md_to_audiobook.usage import UsageLedger, UsageError
ledger = UsageLedger(Path(sys.argv[1]), clock=lambda: datetime.fromisoformat(sys.argv[2]))
try:
    ledger.reserve(sys.argv[3], 25, 10)
except UsageError as exc:
    if 'Monatslimit überschritten' not in str(exc):
        raise
    print('rejected')
else:
    print('reserved')
"""
    commands = [
        subprocess.Popen(
            [sys.executable, "-c", code, str(ledger.path), NOW.isoformat(), SKU],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        for _ in range(8)
    ]
    outputs = []
    try:
        for process in commands:
            stdout, stderr = process.communicate(timeout=20)
            assert process.returncode == 0, stderr
            outputs.append(stdout.strip())
    finally:
        for process in commands:
            if process.poll() is None:
                process.kill()
                process.communicate()
    assert outputs.count("reserved") == 2
    assert outputs.count("rejected") == 6
    assert ledger.check(SKU, 25, 0).used == 20


@pytest.mark.parametrize("value", [-1, True, 1.5, "12", 2**63])
def test_invalid_limit(value):
    with pytest.raises(ValueError, match="Ganzzahl"):
        voice_quota("de-DE-Chirp3-HD-Orus", value)


def test_wrong_schema_fails_closed(ledger):
    with sqlite3.connect(ledger.path) as connection:
        connection.execute("DROP TABLE monthly_usage")
    with pytest.raises(UsageError, match="Keine Synthesefreigabe"):
        ledger.reserve(SKU, 10, 1)


def test_index_corruption_fails_closed(ledger):
    ledger.reserve(SKU, 10, 10)
    with closing(sqlite3.connect(ledger.path)) as connection:
        page_size = connection.execute("PRAGMA page_size").fetchone()[0]
        index_page = connection.execute(
            "SELECT rootpage FROM sqlite_master "
            "WHERE type = 'index' AND tbl_name = 'monthly_usage'"
        ).fetchone()[0]
    data = bytearray(ledger.path.read_bytes())
    start = (index_page - 1) * page_size
    end = index_page * page_size
    page = data[start:end]
    assert page.count(b"2026-12") == 1
    # Change only the primary-key index, not the table row.
    data[start:end] = page.replace(b"2026-12", b"2026-11")
    ledger.path.write_bytes(data)
    with closing(sqlite3.connect(ledger.path)) as connection:
        assert connection.execute("PRAGMA quick_check").fetchall() == [("ok",)]
        assert connection.execute("PRAGMA integrity_check").fetchall() != [("ok",)]

    for action in (
        lambda: ledger.check(SKU, 10, 1, dry_run=True),
        lambda: ledger.check(SKU, 10, 1),
        lambda: ledger.reserve(SKU, 10, 1),
    ):
        with pytest.raises(UsageError, match="Keine Synthesefreigabe"):
            action()
    assert ledger.path.read_bytes() == data


def test_failed_initialization_can_be_retried(usage_path, monkeypatch):
    ledger = UsageLedger(usage_path, clock=lambda: NOW)
    real_connect = sqlite3.connect

    class CannotCommit(sqlite3.Connection):
        def commit(self):
            raise sqlite3.OperationalError("disk write failure")

    def connect(*args, **kwargs):
        return real_connect(*args, factory=CannotCommit, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", connect)
        with pytest.raises(UsageError, match="initialisiert"):
            ledger.initialize()
    assert not usage_path.exists()
    assert list(usage_path.parent.iterdir()) == []

    ledger.initialize()
    ledger.reserve(SKU, 10, 1)
    assert ledger.check(SKU, 10, 0).used == 1


def test_parallel_initialization_does_not_replace_winning_database(
    usage_path, monkeypatch
):
    ledger = UsageLedger(usage_path, clock=lambda: NOW)
    operation = "rename" if os.name == "nt" else "link"
    publish = getattr(os, operation)

    def concurrent_publish(source, destination):
        # Simulate another initializer publishing and reserving before we publish.
        with monkeypatch.context() as patch:
            patch.setattr(os, operation, publish)
            UsageLedger(usage_path, clock=lambda: NOW).initialize()
            ledger.reserve(SKU, 10, 3)
        publish(source, destination)  # Raises FileExistsError.

    monkeypatch.setattr(os, operation, concurrent_publish)
    ledger.initialize()
    assert ledger.check(SKU, 10, 0).used == 3
    assert list(usage_path.parent.iterdir()) == [usage_path]
