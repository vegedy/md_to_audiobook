"""Optional local instrumental audio for the studio mode (no generation)."""

import hashlib
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydub import AudioSegment

from md_to_audiobook.audio_io import read_pcm_wav

MusicMode = Literal["off", "file"]
MUSIC_RENDER_VERSION = 2


@dataclass(frozen=True)
class StudioMusic:
    mode: MusicMode = "off"
    file: Path | None = None
    fade_out_ms: int = 3000

    def __post_init__(self) -> None:
        if self.mode not in ("off", "file"):
            raise ValueError("studio.music muss off oder file sein (auto folgt).")
        if self.file is not None and not isinstance(self.file, Path):
            raise TypeError("studio.music_file muss ein Path sein.")
        if self.mode == "file" and self.file is None:
            raise ValueError("music = file erfordert eine Musikdatei.")
        if type(self.fade_out_ms) is not int or self.fade_out_ms <= 0:
            raise ValueError("fade_out_ms muss eine positive Ganzzahl sein.")


DEFAULT_STUDIO_MUSIC = StudioMusic()


@dataclass(frozen=True)
class MusicAsset:
    audio: AudioSegment
    digest: str


def load_music(path: Path) -> MusicAsset:
    """Decode and hash the same bytes before any TTS; no filesystem writes."""
    if not path.is_file():
        raise ValueError(f"Musikdatei: vorhandene Datei erforderlich ({path})")
    suffix = path.suffix.lower()
    if suffix not in (".wav", ".mp3"):
        raise ValueError("Musikdatei muss eine PCM-WAV- oder MP3-Datei sein.")
    if suffix == ".mp3" and shutil.which("ffmpeg") is None:
        raise ValueError("FFmpeg wird für MP3-Musik benötigt (im PATH).")
    try:
        data = path.read_bytes()
        if suffix == ".wav":
            audio = read_pcm_wav(data)
        else:
            result = subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-xerror",
                    "-f",
                    "mp3",
                    "-i",
                    "pipe:0",
                    "-ac",
                    "2",
                    "-ar",
                    "44100",
                    "-f",
                    "s16le",
                    "pipe:1",
                ],
                input=data,
                capture_output=True,
                check=True,
            )
            audio = AudioSegment(
                data=result.stdout, sample_width=2, frame_rate=44100, channels=2
            )
        if len(audio) < 20 or not audio.max:
            raise ValueError("leere, zu kurze oder vollständig stumme Audiodatei")
    except (
        OSError,
        EOFError,
        ValueError,
        wave.Error,
        subprocess.SubprocessError,
    ) as exc:
        raise ValueError(f"Ungültige Musikdatei: {path}") from exc
    return MusicAsset(audio, hashlib.sha256(data).hexdigest())
