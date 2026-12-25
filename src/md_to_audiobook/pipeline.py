"""Generate and export the chapters of one Markdown document in order."""

import re
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

from mutagen.easyid3 import EasyID3
from pydub import AudioSegment, effects

from md_to_audiobook.manifest import MANIFEST_NAME, Manifest, file_digest, fingerprint
from md_to_audiobook.markdown import parse_markdown
from md_to_audiobook.synthesis import (
    MODEL_NAME,
    SILENCE_BETWEEN_CHUNKS,
    Device,
    Synthesizer,
)
from md_to_audiobook.text import MAX_CHARS

AudioFormat = Literal["wav", "mp3"]
DEFAULT_AUTHOR = "Perplexity AI"
INTRO_OUTRO_PAUSE = 2000 + SILENCE_BETWEEN_CHUNKS


def slugify(title: str) -> str:
    return re.sub(r"[^a-z0-9äöüß]+", "_", title.lower()).strip("_") or "kapitel"


def _export_chapter(
    audio: AudioSegment,
    path: Path,
    *,
    output_format: AudioFormat,
    title: str,
    album: str,
    author: str,
    track: int,
) -> None:
    """Publish a complete file only after export and tagging succeed."""
    with tempfile.TemporaryDirectory(
        prefix=".md-to-audiobook-", dir=path.parent
    ) as tmp:
        temporary_path = Path(tmp) / path.name
        wav_path = temporary_path.with_suffix(".wav")
        with wav_path.open("wb") as wav:
            audio.export(wav, format="wav")
        if output_format == "mp3":
            # Keep even FFmpeg's input in our managed temporary directory.
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(wav_path),
                    "-codec:a",
                    "libmp3lame",
                    str(temporary_path),
                ],
                check=True,
            )
            tags = EasyID3()
            tags["title"] = [title]
            tags["album"] = [album]
            tags["artist"] = [author]
            tags["tracknumber"] = [str(track)]
            tags.save(temporary_path)
        temporary_path.replace(path)


def generate_audiobook(
    md_path: Path,
    out_dir: Path,
    *,
    output_format: AudioFormat = "wav",
    author: str = DEFAULT_AUTHOR,
    speaker_wav: Path | None = None,
    device: Device = "auto",
    language: str = "de",
    resume: bool | None = None,
    max_chars: int = MAX_CHARS,
) -> list[Path]:
    """Return exported paths in order.

    resume=None preserves the stateless Python API; False records a fresh
    manifest, and True reuses verified chapters from an existing manifest.
    """
    if output_format not in ("wav", "mp3"):
        raise ValueError(f"Unbekanntes Ausgabeformat: {output_format}")
    synthesizer = Synthesizer(
        speaker_wav=speaker_wav, device=device, language=language, max_chars=max_chars
    )
    book = parse_markdown(md_path.read_text(encoding="utf-8"))
    if not book.chapters:
        return []

    inputs = {md_path.resolve()}
    if speaker_wav:
        inputs.add(speaker_wav.resolve())
    if resume is not None and (out_dir / MANIFEST_NAME).resolve() in inputs:
        raise ValueError("Manifest würde eine Eingabedatei überschreiben.")
    for track, chapter in enumerate(book.chapters, start=1):
        destination = out_dir / f"{track:02d}_{slugify(chapter.title)}.{output_format}"
        if destination.resolve() in inputs:
            raise ValueError(
                f"Ausgabedatei würde eine Eingabe überschreiben: {destination}"
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    album = book.title or md_path.stem
    pause = AudioSegment.silent(duration=INTRO_OUTRO_PAUSE)
    paths = []
    manifest = Manifest(out_dir, resume=resume) if resume is not None else None
    speaker_hash = file_digest(speaker_wav) if manifest and speaker_wav else None
    for track, chapter in enumerate(book.chapters, start=1):
        intro = book.title if track == 1 else None
        outro = None
        if track == len(book.chapters) and book.title:
            if language == "de":
                outro = f"Sie hörten: {book.title}, geschrieben von {author}"
            elif language == "en":
                outro = f"You listened to: {book.title}, written by {author}"
            else:
                outro = f"{book.title}. {author}."

        path = out_dir / f"{track:02d}_{slugify(chapter.title)}.{output_format}"
        key = fingerprint(
            {
                "source": str(md_path.resolve()),
                "intro": intro,
                "text": chapter.text,
                "outro": outro,
                "title": chapter.title,
                "album": album,
                "author": author,
                "track": track,
                "format": output_format,
                "speaker": speaker_hash,
                "language": language,
                "device": device,
                "model": MODEL_NAME,
                "max_chars": max_chars,
            }
        )
        if manifest and resume and manifest.matches(path, key):
            paths.append(path)
            continue

        audio = AudioSegment.silent(duration=0)
        if intro:
            audio += synthesizer.synthesize(intro) + pause
        audio += synthesizer.synthesize(chapter.text)
        if outro:
            audio += pause + synthesizer.synthesize(outro)

        audio = effects.normalize(audio, headroom=3.0)
        _export_chapter(
            audio,
            path,
            output_format=output_format,
            title=chapter.title,
            album=album,
            author=author,
            track=track,
        )
        if manifest:
            manifest.record(path, key)
        paths.append(path)

    return paths
