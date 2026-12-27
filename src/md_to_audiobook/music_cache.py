"""Verified, persistent cache of generated music, independent of speech/resume."""

import tempfile
import wave
from pathlib import Path

from md_to_audiobook.audio_io import normalize_generated_wav
from md_to_audiobook.music import (
    MUSIC_HELP,
    MusicAsset,
    MusicBackend,
    MusicRequest,
    wav_music_asset,
)

MUSIC_CACHE_NAME = ".md2audio-music-cache"


class MusicCache:
    def __init__(self, directory: Path, inputs: list[Path]) -> None:
        self.directory = directory / MUSIC_CACHE_NAME
        if self.directory.is_symlink() or (
            self.directory.exists() and not self.directory.is_dir()
        ):
            raise ValueError("Ungültiges Musik-Cache-Verzeichnis.")
        root = self.directory.resolve()
        if any(
            path.resolve().is_relative_to(root)
            or (path.parent.resolve() / path.name).is_relative_to(root)
            for path in inputs
        ):
            raise ValueError("Eingabedatei liegt im reservierten Musik-Cache.")

    def _paths(self, request: MusicRequest) -> tuple[Path, Path]:
        return (
            self.directory / f"{request.key}.wav",
            self.directory / f"{request.key}.sha256",
        )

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
            asset = wav_music_asset(wav.read_bytes())
            return (
                asset
                if asset.digest == checksum.read_text(encoding="ascii").strip()
                else None
            )
        except (OSError, UnicodeError, EOFError, ValueError, wave.Error):
            return None

    def generate(self, request: MusicRequest, backend: MusicBackend) -> MusicAsset:
        wav, checksum = self._paths(request)
        self.directory.mkdir(parents=True, exist_ok=True)
        if wav.is_dir() or checksum.is_dir():
            raise ValueError("Ungültiger Musik-Cache-Eintrag.")
        with tempfile.TemporaryDirectory(
            prefix=".md-to-audiobook-", dir=self.directory
        ) as directory:
            tmp_wav = Path(directory) / wav.name
            tmp_checksum = Path(directory) / checksum.name
            data = backend.generate(request)
            try:
                data = normalize_generated_wav(data)
                asset = wav_music_asset(data)
            except (TypeError, ValueError, EOFError, wave.Error):
                raise RuntimeError(
                    "Musikbackend lieferte ungültiges oder stummes PCM-WAV. "
                    + MUSIC_HELP
                ) from None
            tmp_wav.write_bytes(data)
            tmp_checksum.write_text(asset.digest + "\n", encoding="ascii")
            tmp_wav.replace(wav)
            # Interrupted writes are detected by the checksum next time.
            tmp_checksum.replace(checksum)
            return asset
