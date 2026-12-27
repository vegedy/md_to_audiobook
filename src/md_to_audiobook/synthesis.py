"""Lazy XTTS loading and shared synthesis of spoken text."""

import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, Protocol

from pydub import AudioSegment

from md_to_audiobook.text import MAX_CHARS, text_to_chunks

Device = Literal["auto", "cpu", "cuda"]
MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
SILENCE_BETWEEN_CHUNKS = 200
LANGUAGES = (
    "ar",
    "cs",
    "de",
    "en",
    "es",
    "fr",
    "hi",
    "hu",
    "it",
    "ja",
    "ko",
    "nl",
    "pl",
    "pt",
    "ru",
    "tr",
    "zh-cn",
)


class SynthesisBackend(Protocol):
    def chunks(self, text: str) -> list[str]: ...

    def synthesize(self, text: str) -> AudioSegment: ...

    def synthesize_chunk(self, chunk: str) -> AudioSegment: ...


def combine_chunks(chunks: Iterable[AudioSegment]) -> AudioSegment:
    """Join synthesized requests with exactly one technical pause between them."""
    combined = AudioSegment.silent(duration=0)
    for index, audio in enumerate(chunks):
        if index:
            combined += AudioSegment.silent(duration=SILENCE_BETWEEN_CHUNKS)
        combined += audio
    return combined


class SpeechModel(Protocol):
    def tts_to_file(
        self, *, text: str, file_path: str, speaker_wav: str | None, language: str
    ) -> object: ...


def load_xtts(device: Device) -> SpeechModel:
    """Load XTTS using Coqui's own checkpoint handling."""
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA wurde angefordert, ist aber nicht verfügbar.")
    elif device not in ("cpu", "cuda"):
        raise ValueError(f"Unbekanntes Gerät: {device}")

    from TTS.api import TTS

    model = TTS(MODEL_NAME)
    model.to(device)
    return model


class Synthesizer:
    """Own one lazily initialized speech model for an audiobook run."""

    def __init__(
        self,
        *,
        speaker_wav: Path | None = None,
        device: Device = "auto",
        language: str = "de",
        max_chars: int = MAX_CHARS,
    ) -> None:
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError(f"Unbekanntes Gerät: {device}")
        if max_chars < 1:
            raise ValueError("max_chars must be positive")
        if language not in LANGUAGES:
            raise ValueError(f"Unbekannte Sprache: {language}")
        self.language = language
        self.speaker_wav = speaker_wav
        self.device = device
        self.max_chars = max_chars
        self._model: SpeechModel | None = None

    def chunks(self, text: str) -> list[str]:
        return text_to_chunks(text, self.max_chars, language=self.language)

    def synthesize(self, text: str) -> AudioSegment:
        """Normalize and speak text with a pause between bounded chunks."""
        return combine_chunks(
            self.synthesize_chunk(chunk) for chunk in self.chunks(text)
        )

    def synthesize_chunk(self, chunk: str) -> AudioSegment:
        """Synthesize one already normalized request, without adding a pause."""
        if self._model is None:
            self._model = load_xtts(self.device)

        with tempfile.TemporaryDirectory(prefix="md-to-audiobook-") as directory:
            chunk_path = Path(directory) / "chunk.wav"
            self._model.tts_to_file(
                text=chunk,
                file_path=str(chunk_path),
                speaker_wav=str(self.speaker_wav) if self.speaker_wav else None,
                language=self.language,
            )
            with chunk_path.open("rb") as wav:
                return AudioSegment.from_wav(wav)
