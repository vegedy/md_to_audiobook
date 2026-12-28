"""Verified, content-addressed WAV cache for individual TTS requests."""

import hashlib
import tempfile
import wave
from collections.abc import Iterable
from pathlib import Path

from pydub import AudioSegment

from md_to_audiobook.audio_io import read_pcm_wav
from md_to_audiobook.manifest import fingerprint
from md_to_audiobook.synthesis import (
    SILENCE_BETWEEN_CHUNKS,
    SynthesisBackend,
    combine_chunks,
)

SPEECH_CACHE_NAME = ".md2audio-speech-cache"
SPEECH_CACHE_VERSION = 2


class SpeechCache:
    """Reuse only verified audio, independent of direction and export settings."""

    def __init__(
        self,
        directory: Path,
        synthesizer: SynthesisBackend,
        synthesis_settings: dict,
        *,
        resume: bool,
    ) -> None:
        self.directory = directory / SPEECH_CACHE_NAME
        self.synthesizer = synthesizer
        self.settings = synthesis_settings
        self.resume = resume
        self.planned: set[str] = set()
        self.generated: set[str] = set()

    def chunks(self, text: str) -> list[str]:
        return self.synthesizer.chunks(text)

    def _key(self, chunk: str) -> str:
        return fingerprint(
            {"version": SPEECH_CACHE_VERSION, "settings": self.settings, "chunk": chunk}
        )

    def _legacy_key(self, chunks: list[str]) -> str:
        # Version 1 cached a complete assembled speech element, including pauses.
        return fingerprint(
            {
                "version": 1,
                "settings": self.settings,
                "chunks": chunks,
                "chunk_pause_ms": SILENCE_BETWEEN_CHUNKS,
            }
        )

    def _paths(self, key: str) -> tuple[Path, Path]:
        return self.directory / f"{key}.wav", self.directory / f"{key}.sha256"

    def validate_targets(self, chunks: Iterable[str], *, dry_run: bool) -> None:
        """Reject non-file destinations for planned speech chunks before music billing."""
        keys = {self._key(chunk) for chunk in chunks}
        for key in keys:
            for path in self._paths(key):
                if path.is_symlink() or (path.exists() and not path.is_file()):
                    raise ValueError(f"Ungültiger Sprach-Cache-Eintrag: {path}")
        if keys and not dry_run:
            self.directory.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(
                prefix=".md-to-audiobook-", dir=self.directory
            ):
                pass

    def _read(self, key: str) -> AudioSegment | None:
        wav, checksum = self._paths(key)
        if any(path.is_symlink() or not path.is_file() for path in (wav, checksum)):
            return None
        try:
            expected = checksum.read_text(encoding="ascii").strip()
            data = wav.read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                return None
            audio = read_pcm_wav(data)
            return audio if len(audio) else None
        except (OSError, UnicodeError, EOFError, ValueError, wave.Error):
            return None

    def _cached_chunk(self, key: str, chunk: str) -> AudioSegment | None:
        if self.resume or key in self.generated:
            cached = self._read(key)
            if cached is not None:
                return cached
        # A legacy singleton has no inter-chunk pause and is safe to reuse.
        return self._read(self._legacy_key([chunk])) if self.resume else None

    def _legacy_element(self, chunks: list[str]) -> AudioSegment | None:
        # A multi-chunk legacy element has no recorded chunk boundaries.
        # Reuse it as a whole; never try to split it at apparent silence.
        if self.resume and len(chunks) > 1:
            return self._read(self._legacy_key(chunks))
        return None

    def pending_chunks(self, text: str) -> list[str]:
        """Simulate per-request cache reuse without writing or synthesizing."""
        chunks = self.chunks(text)
        if self._legacy_element(chunks) is not None:
            return []
        pending = []
        for chunk in chunks:
            key = self._key(chunk)
            if key in self.planned:
                continue
            self.planned.add(key)
            if self._cached_chunk(key, chunk) is None:
                pending.append(chunk)
        return pending

    def synthesize(self, text: str) -> AudioSegment:
        chunks = self.chunks(text)
        legacy = self._legacy_element(chunks)
        if legacy is not None:
            # A fresh run may have superseded the old assembled element. Prefer
            # the complete verified set of current chunks, but fall back to the
            # intact legacy recording if even one current chunk is unavailable.
            current = []
            for chunk in chunks:
                audio = self._read(self._key(chunk))
                if audio is None:
                    return legacy
                current.append(audio)
            return combine_chunks(current)
        return combine_chunks(self.synthesize_chunk(chunk) for chunk in chunks)

    def synthesize_chunk(self, chunk: str) -> AudioSegment:
        key = self._key(chunk)
        cached = self._cached_chunk(key, chunk)
        if cached is not None:
            return cached
        audio = self.synthesizer.synthesize_chunk(chunk)
        if not len(audio):
            raise ValueError("Sprachsynthese lieferte eine leere Audiodatei.")
        self._write(key, audio)
        self.generated.add(key)
        return audio

    def _write(self, key: str, audio: AudioSegment) -> None:
        self.directory.mkdir(exist_ok=True)
        wav, checksum = self._paths(key)
        with tempfile.TemporaryDirectory(
            prefix=".md-to-audiobook-", dir=self.directory
        ) as directory:
            temporary_wav = Path(directory) / wav.name
            temporary_checksum = Path(directory) / checksum.name
            with temporary_wav.open("wb") as file:
                audio.export(file, format="wav")
            temporary_checksum.write_text(
                hashlib.sha256(temporary_wav.read_bytes()).hexdigest() + "\n",
                encoding="ascii",
            )
            # A crash between replacements is detected as a checksum mismatch.
            temporary_wav.replace(wav)
            temporary_checksum.replace(checksum)
