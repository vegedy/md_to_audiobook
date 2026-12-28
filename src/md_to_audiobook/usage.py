"""Local, conservative accounting of Google TTS requests by billing month and SKU."""

import os
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

# Google uses shared SKUs for several voice families. A local bucket deliberately
# spans all projects, endpoints and billing accounts of this OS user.
VOICE_QUOTAS = {
    "Chirp3-HD": ("F977-2280-6F1B", 950_000),
    "Wavenet": ("9D01-5995-B545", 3_800_000),  # also Standard
    "Neural2": ("FEBD-04B6-769B", 950_000),  # also Polyglot
}
MAX_INTEGER = 2**63 - 1
SCHEMA_VERSION = 1


class UsageError(RuntimeError):
    """The local monthly quota cannot safely authorize synthesis."""


def default_usage_path() -> Path:
    if os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        root = Path(
            os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state"
        )
        # XDG_STATE_HOME must be absolute according to the XDG specification.
        if not root.is_absolute():
            root = Path.home() / ".local" / "state"
    if not root.is_absolute():
        raise UsageError("Der lokale Verbrauchspfad muss absolut sein.")
    return root / "md-to-audiobook" / "usage.sqlite3"


def validate_limit(value: int) -> int:
    if type(value) is not int or not 0 <= value <= MAX_INTEGER:
        raise ValueError(
            "monthly_character_limit muss eine nichtnegative Ganzzahl sein."
        )
    return value


def voice_quota(voice: str, limit: int | None) -> tuple[str, int]:
    for family, (sku, default_limit) in VOICE_QUOTAS.items():
        if f"-{family}-" in voice:
            return sku, default_limit if limit is None else validate_limit(limit)
    # Do not silently create an independent quota for an unrecognized SKU.
    raise ValueError("Kein bekanntes Google-Freikontingent für diese Stimmenfamilie.")


def _now() -> datetime:
    return datetime.now(UTC)


def billing_period(now: datetime) -> tuple[str, datetime]:
    if now.tzinfo is None:
        raise ValueError("Der Abrechnungszeitpunkt muss eine Zeitzone haben.")
    local = now.astimezone(ZoneInfo("America/Los_Angeles"))
    if local.month == 12:
        following = datetime(local.year + 1, 1, 1, tzinfo=local.tzinfo)
    else:
        following = datetime(local.year, local.month + 1, 1, tzinfo=local.tzinfo)
    return local.strftime("%Y-%m"), following


@dataclass(frozen=True)
class UsageStatus:
    period: str
    next_period: datetime
    sku: str
    limit: int
    used: int

    @property
    def remaining(self) -> int | None:
        return max(0, self.limit - self.used) if self.limit else None

    def fits(self, characters: int) -> bool:
        return characters <= MAX_INTEGER - self.used and (
            self.remaining is None or characters <= self.remaining
        )

    def describe(self) -> str:
        limit = self.limit if self.limit else "deaktiviert"
        remaining = self.remaining if self.remaining is not None else "unbegrenzt"
        return (
            f"Google TTS (lokal, SKU {self.sku}, {self.period}): "
            f"Limit: {limit}; erfasster Verbrauch: {self.used}; "
            f"Restkontingent: {remaining}; nächster Abrechnungszeitraum: "
            f"{self.next_period.isoformat()} (Pacific Time)."
        )


class UsageLedger:
    """One local SQLite database. Missing files must be initialized explicitly."""

    def __init__(
        self, path: Path | None = None, *, clock: Callable[[], datetime] = _now
    ) -> None:
        self.path = path if path is not None else default_usage_path()
        self.clock = clock

    def initialize(self) -> None:
        """Create a new database only on explicit request; never reset an existing one."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if not self.path.exists() and not self.path.is_symlink():
                # Publish only a fully committed database, without replacing an
                # existing file. Both operations stay on the same filesystem.
                with TemporaryDirectory(
                    prefix=".usage-", dir=self.path.parent
                ) as directory:
                    temporary = Path(directory) / self.path.name
                    self._initialize_schema(temporary)
                    try:
                        if os.name == "nt":
                            # Windows rename fails if the destination exists.
                            os.rename(temporary, self.path)
                        else:
                            # POSIX rename would replace an existing database.
                            os.link(temporary, self.path)
                    except FileExistsError:
                        pass  # Another initializer won; verify its database below.
                    else:
                        return
            with self._connection(read_only=True) as connection:
                connection.execute(
                    "SELECT period, sku, character_limit, used_characters "
                    "FROM monthly_usage LIMIT 0"
                )
        except (OSError, sqlite3.Error) as exc:
            raise UsageError(
                "Google-TTS-Verbrauchsdatenbank konnte nicht initialisiert werden."
            ) from exc

    def _initialize_schema(self, path: Path) -> None:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        with self._connection(read_only=False, validate=False, path=path) as connection:
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            connection.execute(
                """
                CREATE TABLE monthly_usage (
                    period TEXT NOT NULL,
                    sku TEXT NOT NULL,
                    character_limit INTEGER NOT NULL
                        CHECK (typeof(character_limit) = 'integer'
                               AND character_limit >= 0),
                    used_characters INTEGER NOT NULL
                        CHECK (typeof(used_characters) = 'integer'
                               AND used_characters >= 0),
                    PRIMARY KEY (period, sku)
                )
                """
            )
            connection.commit()

    @contextmanager
    def _connection(
        self, *, read_only: bool, validate: bool = True, path: Path | None = None
    ) -> Iterator[sqlite3.Connection]:
        path = self.path if path is None else path
        if not path.is_file() or path.is_symlink():
            raise UsageError(
                "Google-TTS-Verbrauchsdatenbank fehlt oder ist ungültig. "
                "Sicherung wiederherstellen oder bewusst mit --configure-usage initialisieren."
            )
        # We use SQLite's default rollback journal, not WAL: a read-only
        # connection must not create WAL/SHM sidecars even on a dry-run.
        if validate:
            with path.open("rb") as file:
                file.seek(18)
                if file.read(2) != b"\x01\x01":
                    raise UsageError(
                        "Ungültiges SQLite-Journalformat der Verbrauchsdatenbank."
                    )
        mode = "ro" if read_only else "rw"
        connection = sqlite3.connect(
            f"{path.resolve().as_uri()}?mode={mode}",
            uri=True,
            timeout=5,
            isolation_level=None,
        )
        try:
            if read_only:
                connection.execute("BEGIN")
            else:
                connection.execute("PRAGMA synchronous = FULL")
                connection.execute("BEGIN IMMEDIATE")
            if validate and (
                connection.execute("PRAGMA user_version").fetchone()[0]
                != SCHEMA_VERSION
                or connection.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
            ):
                raise UsageError("Ungültige Google-TTS-Verbrauchsdatenbank.")
            yield connection
        finally:
            connection.close()  # Rolls back an uncommitted transaction on any failure.

    def _status(
        self, connection: sqlite3.Connection, sku: str, limit: int
    ) -> UsageStatus:
        period, next_period = billing_period(self.clock())
        row = connection.execute(
            "SELECT character_limit, used_characters FROM monthly_usage "
            "WHERE period = ? AND sku = ?",
            (period, sku),
        ).fetchone()
        if row is None:
            return UsageStatus(period, next_period, sku, limit, 0)
        stored_limit, used = row
        if any(type(value) is not int or value < 0 for value in row):
            raise UsageError("Ungültiger Verbrauchseintrag in der Datenbank.")
        return UsageStatus(period, next_period, sku, stored_limit, used)

    def _unavailable(self, sku: str, limit: int, reason: str) -> UsageError:
        try:
            period, following = billing_period(self.clock())
            next_period = f"{following.isoformat()} (Pacific Time)"
        except (ValueError, KeyError, OSError):
            period, next_period = "unbekannt", "unbekannt"
        return UsageError(
            f"{reason} Google TTS (lokal, SKU {sku}, {period}): "
            f"Konfiguriertes Limit: {limit if limit else 'deaktiviert'}; "
            "erfasster Verbrauch: unbekannt; Restkontingent: unbekannt; "
            f"nächster Abrechnungszeitraum: {next_period}. Keine Synthesefreigabe."
        )

    @contextmanager
    def _access(
        self, sku: str, limit: int, *, read_only: bool
    ) -> Iterator[sqlite3.Connection]:
        try:
            with self._connection(read_only=read_only) as connection:
                yield connection
        except (OSError, sqlite3.Error, ValueError, KeyError) as exc:
            raise self._unavailable(
                sku,
                limit,
                "Google-TTS-Verbrauchsdatenbank oder Abrechnungszeit nicht verfügbar.",
            ) from exc
        except UsageError as exc:
            # Only database-level errors come through here; quota decisions
            # are made outside this context or via _QuotaDecision.
            if isinstance(exc, _QuotaDecision):
                raise
            raise self._unavailable(sku, limit, str(exc)) from exc

    @staticmethod
    def _require_limit(status: UsageStatus, limit: int) -> None:
        if status.limit != limit:
            raise _QuotaDecision(
                f"{status.describe()} Konfiguriertes Limit: {limit}. "
                "Abweichendes Monatslimit; bewusst mit --configure-usage "
                "--monthly-character-limit ändern."
            )

    def check(
        self, sku: str, limit: int, characters: int, *, dry_run: bool = False
    ) -> UsageStatus:
        """Check the entire plan, without reserving it or changing the database."""
        validate_limit(limit)
        validate_limit(characters)
        with self._access(sku, limit, read_only=dry_run) as connection:
            status = self._status(connection, sku, limit)
            self._require_limit(status, limit)
            if not dry_run:
                self._require_fit(status, characters)
            return status

    @staticmethod
    def _require_fit(status: UsageStatus, characters: int) -> None:
        if not status.fits(characters):
            raise _QuotaDecision(
                f"{status.describe()} Monatslimit überschritten: "
                f"{characters} weitere Zeichen benötigt."
            )

    def reserve(self, sku: str, limit: int, characters: int) -> UsageStatus:
        """Durably reserve before a single API attempt; never reimburse failures."""
        validate_limit(limit)
        validate_limit(characters)
        with self._access(sku, limit, read_only=False) as connection:
            status = self._status(connection, sku, limit)
            self._require_limit(status, limit)
            self._require_fit(status, characters)
            connection.execute(
                "INSERT INTO monthly_usage VALUES (?, ?, ?, ?) "
                "ON CONFLICT(period, sku) DO UPDATE SET "
                "used_characters = excluded.used_characters",
                (status.period, sku, limit, status.used + characters),
            )
            connection.commit()
            return status

    def set_limit(self, sku: str, limit: int) -> UsageStatus:
        """Explicitly change this month's shared limit, preserving used characters."""
        validate_limit(limit)
        with self._access(sku, limit, read_only=False) as connection:
            status = self._status(connection, sku, limit)
            connection.execute(
                "INSERT INTO monthly_usage VALUES (?, ?, ?, ?) "
                "ON CONFLICT(period, sku) DO UPDATE SET "
                "character_limit = excluded.character_limit",
                (status.period, sku, limit, status.used),
            )
            connection.commit()
            return UsageStatus(
                status.period, status.next_period, sku, limit, status.used
            )


class _QuotaDecision(UsageError):
    """A known quota conflict, with a trustworthy snapshot."""
