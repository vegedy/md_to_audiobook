"""Verified, persistent cache of generated music, independent of speech/resume."""

import secrets
import tempfile
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock

from md_to_audiobook.audio_io import normalize_generated_wav
from md_to_audiobook.music import (
    MUSIC_HELP,
    SEED_KEY_BYTES,
    MusicAsset,
    MusicBackend,
    MusicRequest,
    wav_music_asset,
)

MUSIC_CACHE_NAME = ".md2audio-music-cache"
SEED_KEY_NAME = "seed.key"
LOCK_NAME = "generation.lock"


def _validate_file(path: Path) -> None:
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"Ungültiger Musik-Cache-Eintrag: {path}")


class MusicCache:
    def __init__(self, directory: Path, inputs: list[Path]) -> None:
        self.directory = directory / MUSIC_CACHE_NAME
        self.seed_path = self.directory / SEED_KEY_NAME
        self.lock_path = self.directory / LOCK_NAME
        self._lock = FileLock(self.lock_path, mode=0o600)
        self._validate_directory()
        root = self.directory.resolve()
        if any(
            path.resolve().is_relative_to(root)
            or (path.parent.resolve() / path.name).is_relative_to(root)
            for path in inputs
        ):
            raise ValueError("Eingabedatei liegt im reservierten Musik-Cache.")

    def _validate_directory(self) -> None:
        if self.directory.is_symlink() or (
            self.directory.exists() and not self.directory.is_dir()
        ):
            raise ValueError("Ungültiges Musik-Cache-Verzeichnis.")
        _validate_file(self.seed_path)
        _validate_file(self.lock_path)

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Serialize real auto-music runs for one output directory on Linux/Windows."""
        self._validate_directory()
        self.directory.mkdir(parents=True, exist_ok=True)
        with self._lock:
            yield

    def read_seed_key(self) -> bytes | None:
        """Read the private HMAC key without creating or repairing anything."""
        _validate_file(self.seed_path)
        try:
            with self.seed_path.open("rb") as file:
                key = file.read(SEED_KEY_BYTES + 1)
        except FileNotFoundError:
            return None
        return key if len(key) == SEED_KEY_BYTES else None

    def ensure_seed_key(self) -> bytes:
        """Create/repair the private key atomically under the same process lock."""
        with self.locked():
            key = self.read_seed_key()
            if key is not None:
                return key
            key = secrets.token_bytes(SEED_KEY_BYTES)
            # NamedTemporaryFile creates a private file; replace only after
            # closing it (also required on Windows). No partial key is visible.
            with tempfile.TemporaryDirectory(dir=self.directory) as directory:
                with tempfile.NamedTemporaryFile(dir=directory, delete=False) as file:
                    file.write(key)
                Path(file.name).replace(self.seed_path)
            return key

    def _paths(self, request: MusicRequest) -> tuple[Path, Path]:
        key = request.key
        return (
            self.directory / f"{key}.wav",
            self.directory / f"{key}.sha256",
        )

    def validate_request(self, request: MusicRequest) -> None:
        for path in self._paths(request):
            _validate_file(path)

    def read(self, request: MusicRequest) -> MusicAsset | None:
        wav, checksum = self._paths(request)
        if (
            wav.is_symlink()
            or checksum.is_symlink()
            or not wav.is_file()
            or not checksum.is_file()
        ):
            return None
        try:
            return wav_music_asset(
                wav.read_bytes(),
                minimum_ms=request.minimum_duration_ms,
                expected_digest=checksum.read_text(encoding="ascii").strip(),
            )
        except (OSError, UnicodeError, EOFError, ValueError, wave.Error):
            return None

    def generate(self, request: MusicRequest, backend: MusicBackend) -> MusicAsset:
        """Recheck under the process lock before performing any billable work."""
        with self.locked():
            self.validate_request(request)
            cached = self.read(request)
            if cached is not None:
                return cached
            wav, checksum = self._paths(request)
            with tempfile.TemporaryDirectory(
                prefix=".md-to-audiobook-", dir=self.directory
            ) as directory:
                tmp_wav = Path(directory) / wav.name
                tmp_checksum = Path(directory) / checksum.name
                data = backend.generate(request)
                try:
                    data = normalize_generated_wav(data)
                    asset = wav_music_asset(
                        data, minimum_ms=request.minimum_duration_ms
                    )
                except (TypeError, ValueError, EOFError, wave.Error):
                    raise RuntimeError(
                        "Musikbackend lieferte ungültiges, zu kurzes oder stummes PCM-WAV. "
                        + MUSIC_HELP
                    ) from None
                tmp_wav.write_bytes(data)
                tmp_checksum.write_text(asset.digest + "\n", encoding="ascii")
                tmp_wav.replace(wav)
                # A crash between replacements is detected on the next read;
                # concurrent writers cannot interleave the two replacements.
                tmp_checksum.replace(checksum)
                return asset
