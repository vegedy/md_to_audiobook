"""Instrumental assets, music settings and deterministic generation requests."""

import hashlib
import hmac
import os
import re
import shutil
import subprocess
import unicodedata
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Protocol

from pydub import AudioSegment

from md_to_audiobook.audio_io import read_pcm_wav
from md_to_audiobook.manifest import fingerprint
from md_to_audiobook.markdown import StructuredBook

MusicMode = Literal["off", "file", "auto"]
MusicBackendName = Literal["local", "google"]
MusicDevice = Literal["auto", "cpu", "cuda"]
MUSIC_RENDER_VERSION = 3
MUSIC_GENERATION_VERSION = 2
# Old Google entries may contain silently repaired fragments or wrong candidates.
GOOGLE_MUSIC_GENERATION_VERSION = 4
MUSIC_DURATION_SECONDS = 30
SEED_KEY_BYTES = 32
GOOGLE_MUSIC_PRICE_USD = 0.06
NEGATIVE_PROMPT = "vocals, singing, speech, lyrics, jarring sound effects"
MUSIC_HELP = "Alternativ --music off oder --music file --music-file DATEI verwenden."


@dataclass(frozen=True)
class StudioMusic:
    mode: MusicMode = "off"
    file: Path | None = None
    fade_out_ms: int = 3000
    backend: MusicBackendName = "local"
    device: MusicDevice = "auto"
    style: str | None = None
    google_project: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("off", "file", "auto"):
            raise ValueError("studio.music muss off, file oder auto sein.")
        if self.file is not None and not isinstance(self.file, Path):
            raise TypeError("studio.music_file muss ein Path sein.")
        if self.mode == "file" and self.file is None:
            raise ValueError("music = file erfordert eine Musikdatei.")
        if type(self.fade_out_ms) is not int or self.fade_out_ms <= 0:
            raise ValueError("fade_out_ms muss eine positive Ganzzahl sein.")
        if self.backend not in ("local", "google"):
            raise ValueError("studio.music_backend muss local oder google sein.")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("studio.music_device muss auto, cpu oder cuda sein.")
        if self.style is not None and (
            not isinstance(self.style, str) or not self.style.strip()
        ):
            raise ValueError(
                "studio.music_style muss eine nichtleere Zeichenkette sein."
            )
        if self.google_project is not None:
            validate_google_project(self.google_project)


def validate_google_project(project: str) -> str:
    if not isinstance(project, str) or not re.fullmatch(
        r"(?:[a-z][a-z0-9-]{4,28}[a-z0-9]|[0-9]{1,20})", project
    ):
        raise ValueError(
            "studio.google.project muss eine gültige Google-Projekt-ID sein."
        )
    return project


DEFAULT_STUDIO_MUSIC = StudioMusic()


def google_music_project(settings: StudioMusic) -> str:
    project = settings.google_project or os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not project:
        raise ValueError(
            "Google-Musik benötigt studio.google.project, --music-google-project "
            "oder GOOGLE_CLOUD_PROJECT. " + MUSIC_HELP
        )
    return validate_google_project(project)


@dataclass(frozen=True)
class MusicAsset:
    audio: AudioSegment
    digest: str


@dataclass(frozen=True)
class LocalMusicParameters:
    device: Literal["cpu", "cuda"]
    model: str = "small-music"
    duration_seconds: int = MUSIC_DURATION_SECONDS
    steps: int = 8
    cfg_scale: float = 1.0
    chunked_decode: bool = True


@dataclass(frozen=True)
class GoogleMusicParameters:
    project: str
    model: str = "lyria-002"
    location: Literal["global"] = "global"
    negative_prompt: str = NEGATIVE_PROMPT
    # Lyria has a fixed clip length, not a configurable request duration.
    duration_seconds: int = MUSIC_DURATION_SECONDS


@dataclass(frozen=True)
class MusicRequest:
    prompt: str
    seed: int
    book_id: str
    parameters: LocalMusicParameters | GoogleMusicParameters

    @property
    def backend(self) -> MusicBackendName:
        return (
            "local" if isinstance(self.parameters, LocalMusicParameters) else "google"
        )

    @property
    def model(self) -> str:
        return self.parameters.model

    @property
    def minimum_duration_ms(self) -> int:
        # Allow small variations in the actual clip length, but reject fragments.
        return self.parameters.duration_seconds * 900

    @property
    def key(self) -> str:
        # Serialize the same parameters that the adapters actually use.
        return fingerprint(
            {
                "version": (
                    GOOGLE_MUSIC_GENERATION_VERSION
                    if self.backend == "google"
                    else MUSIC_GENERATION_VERSION
                ),
                "backend": self.backend,
                "request": asdict(self),
            }
        )


class MusicBackend(Protocol):
    def generate(self, request: MusicRequest) -> bytes:
        """Return one complete instrumental WAV motif."""


# Common German/English topics, deliberately limited to general musical styles.
_STYLES = (
    (
        "minimal electronic ambient, warm synthesizer pads",
        (
            "informatik",
            "computer",
            "technik",
            "technology",
            "learning",
            "machine",
            "maschinelles lernen",
            "maschinenlernen",
            "ki",
            "ai",
            "software",
            "algorithm",
            "daten",
            "data",
            "neural",
            "künstliche intelligenz",
            "artificial intelligence",
            "mathematik",
            "mathematics",
        ),
    ),
    (
        "atmospheric instrumental, soft strings and subtle piano",
        (
            "naturwissenschaft",
            "science",
            "wissenschaft",
            "physik",
            "physics",
            "chemie",
            "chemistry",
            "biologie",
            "biology",
            "medizin",
            "medicine",
            "astronomie",
            "astronomy",
            "ökologie",
            "ecology",
        ),
    ),
    (
        "minimalist piano, reflective and calm",
        ("philosoph", "ethik", "ethics", "psycholog", "bewusstsein", "consciousness"),
    ),
    (
        "cinematic chamber orchestra, gentle and contemplative",
        (
            "geschichte",
            "history",
            "historisch",
            "historical",
            "antik",
            "ancient",
            "mittelalter",
            "medieval",
            "archäolog",
            "archaeolog",
        ),
    ),
)
_DEFAULT_STYLE = "neutral ambient, soft piano and warm pads"


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def music_style(title: str, headings: tuple[str, ...]) -> str:
    """Pick a style using local metadata only; title matches outweigh headings."""
    title = _normalized(title)
    headings_text = _normalized(" ".join(headings))

    def matches(text: str, keywords: tuple[str, ...]) -> int:
        return sum(
            bool(
                re.search(
                    r"\b"
                    + re.escape(keyword)
                    + (r"\b" if keyword in {"ki", "ai"} else ""),
                    text,
                )
            )
            for keyword in keywords
        )

    scores = [
        4 * matches(title, keywords) + matches(headings_text, keywords)
        for _, keywords in _STYLES
    ]
    return _STYLES[scores.index(max(scores))][0] if max(scores) else _DEFAULT_STYLE


def music_request(
    book: StructuredBook, title: str, settings: StudioMusic, *, seed_key: bytes
) -> MusicRequest:
    if len(seed_key) != SEED_KEY_BYTES:
        raise ValueError("Musik-Seed-Schlüssel muss 32 Byte lang sein.")
    headings = tuple(chapter.heading for chapter in book.chapters if chapter.heading)
    # The full readable document identity stays local. Two different texts with
    # identical headings/style must not be assigned the same book fingerprint.
    book_id = fingerprint(
        {
            "title": title,
            "chapters": [
                {
                    "heading": chapter.heading,
                    "text": chapter.text,
                }
                for chapter in book.chapters
            ],
        }
    )
    style = (
        " ".join(settings.style.split())
        if settings.style
        else music_style(title, headings)
    )
    prompt = (
        "Original instrumental audiobook opening and closing motif, "
        f"{style}. Gentle, memorable, unobtrusive arrangement, steady dynamics, "
        "no vocals, no singing, no speech, no lyrics."
    )
    # HMAC prevents an external provider from testing guesses about document
    # metadata against the seed without the locally stored random key.
    seed = (
        int.from_bytes(
            hmac.digest(seed_key, bytes.fromhex(book_id), "sha256")[:4], "big"
        )
        & 0x7FFFFFFF
    )
    parameters: LocalMusicParameters | GoogleMusicParameters
    if settings.backend == "local":
        parameters = LocalMusicParameters(
            "cuda" if settings.device == "cuda" else "cpu"
        )
    else:
        parameters = GoogleMusicParameters(google_music_project(settings))
    return MusicRequest(prompt, seed, book_id, parameters)


def music_license(backend: MusicBackendName) -> str:
    if backend == "local":
        return (
            "Stability AI Community License inkl. Gemma Terms of Use; "
            "kommerzielle Nutzung nur gemäß Lizenzbedingungen "
            "(u. a. Registrierung und Umsatzgrenze von 1 Mio. USD/Jahr). "
            "https://stability.ai/license"
        )
    return (
        "Google Cloud-Nutzungsbedingungen und Bedingungen für generative KI beachten; "
        "keine Garantie der Rechtefreiheit. https://cloud.google.com/terms"
    )


def _asset(audio: AudioSegment, digest: str, minimum_ms: int = 20) -> MusicAsset:
    if len(audio) < minimum_ms or not audio.max:
        raise ValueError("leere, zu kurze oder vollständig stumme Audiodatei")
    return MusicAsset(audio, digest)


def wav_music_asset(
    data: bytes, *, minimum_ms: int = 20, expected_digest: str | None = None
) -> MusicAsset:
    """Verify the optional checksum before decoding and validate audio duration."""
    digest = hashlib.sha256(data).hexdigest()
    if expected_digest is not None and digest != expected_digest:
        raise ValueError("Ungültige Musik-Prüfsumme.")
    return _asset(read_pcm_wav(data), digest, minimum_ms)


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
            return wav_music_asset(data)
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
        return _asset(audio, hashlib.sha256(data).hexdigest())
    except (
        OSError,
        EOFError,
        ValueError,
        wave.Error,
        subprocess.SubprocessError,
    ) as exc:
        raise ValueError(f"Ungültige Musikdatei: {path}") from exc
