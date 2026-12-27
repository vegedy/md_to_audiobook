"""Verified, content-addressed WAV cache for studio speech elements."""

import hashlib
import tempfile
import wave
from pathlib import Path

from pydub import AudioSegment

from md_to_audiobook.audio_io import read_pcm_wav
from md_to_audiobook.manifest import fingerprint
from md_to_audiobook.synthesis import SILENCE_BETWEEN_CHUNKS, SynthesisBackend

SPEECH_CACHE_NAME = ".md2audio-speech-cache"
SPEECH_CACHE_VERSION = 1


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

    def _key(self, chunks: list[str]) -> str:
        return fingerprint(
            {
                "version": SPEECH_CACHE_VERSION,
                "settings": self.settings,
                "chunks": chunks,
                "chunk_pause_ms": SILENCE_BETWEEN_CHUNKS,
            }
        )

    def _paths(self, key: str) -> tuple[Path, Path]:
        return self.directory / f"{key}.wav", self.directory / f"{key}.sha256"

    def _read(self, key: str) -> AudioSegment | None:
        wav, checksum = self._paths(key)
        try:
            expected = checksum.read_text(encoding="ascii").strip()
            data = wav.read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                return None
            audio = read_pcm_wav(data)
            return audio if len(audio) else None
        except (OSError, UnicodeError, EOFError, ValueError, wave.Error):
            return None

    def pending_chunks(self, text: str) -> list[str]:
        """Simulate cache reuse within a run without writing anything."""
        chunks = self.chunks(text)
        if not chunks:
            return chunks
        key = self._key(chunks)
        if key in self.planned:
            return []
        self.planned.add(key)
        return [] if self.resume and self._read(key) is not None else chunks

    def synthesize(self, text: str) -> AudioSegment:
        chunks = self.chunks(text)
        if not chunks:
            return AudioSegment.silent(duration=0)
        key = self._key(chunks)
        if self.resume or key in self.generated:
            cached = self._read(key)
            if cached is not None:
                return cached
        audio = self.synthesizer.synthesize(text)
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
