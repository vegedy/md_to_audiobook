"""Generate and export the chapters of one Markdown document in order."""

import re
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

from mutagen.easyid3 import EasyID3
from pydub import AudioSegment, effects

from md_to_audiobook.markdown import parse_markdown
from md_to_audiobook.synthesis import SILENCE_BETWEEN_CHUNKS, Device, Synthesizer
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
    max_chars: int = MAX_CHARS,
) -> list[Path]:
    """Synthesize only this book, returning its exported paths in chapter order."""
    if output_format not in ("wav", "mp3"):
        raise ValueError(f"Unbekanntes Ausgabeformat: {output_format}")
    synthesizer = Synthesizer(
        speaker_wav=speaker_wav, device=device, max_chars=max_chars
    )
    book = parse_markdown(md_path.read_text(encoding="utf-8"))
    if not book.chapters:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    album = book.title or md_path.stem
    pause = AudioSegment.silent(duration=INTRO_OUTRO_PAUSE)
    paths = []

    for track, chapter in enumerate(book.chapters, start=1):
        audio = AudioSegment.silent(duration=0)
        if track == 1 and book.title:
            audio += synthesizer.synthesize(book.title) + pause

        audio += synthesizer.synthesize(chapter.text)

        if track == len(book.chapters) and book.title:
            outro = f"Sie hörten: {book.title}, geschrieben von {author}"
            audio += pause + synthesizer.synthesize(outro)

        audio = effects.normalize(audio, headroom=3.0)
        path = out_dir / f"{track:02d}_{slugify(chapter.title)}.{output_format}"
        _export_chapter(
            audio,
            path,
            output_format=output_format,
            title=chapter.title,
            album=album,
            author=author,
            track=track,
        )
        paths.append(path)

    return paths
