"""Generate and export the chapters of one Markdown document in order."""

import re
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from mutagen.easyid3 import EasyID3
from pydub import AudioSegment, effects

from md_to_audiobook.direction import (
    DEFAULT_STUDIO_PAUSES,
    INTRO_OUTRO_PAUSE,
    PLAN_VERSION,
    Mode,
    StudioPauses,
    build_studio_plans,
    outro_text,
)
from md_to_audiobook.google import GoogleSynthesizer
from md_to_audiobook.manifest import MANIFEST_NAME, Manifest, file_digest, fingerprint
from md_to_audiobook.markdown import parse_structured_markdown
from md_to_audiobook.music import (
    DEFAULT_STUDIO_MUSIC,
    GOOGLE_MUSIC_PRICE_USD,
    MUSIC_RENDER_VERSION,
    MusicBackend,
    StudioMusic,
    load_music,
    music_license,
    music_request,
)
from md_to_audiobook.music_cache import MusicCache
from md_to_audiobook.music_google import LyriaBackend
from md_to_audiobook.music_local import StableAudioBackend
from md_to_audiobook.rendering import render_track
from md_to_audiobook.speech_cache import SPEECH_CACHE_NAME, SpeechCache
from md_to_audiobook.synthesis import (
    MODEL_NAME,
    Device,
    SynthesisBackend,
    Synthesizer,
)
from md_to_audiobook.text import MAX_CHARS

AudioFormat = Literal["wav", "mp3"]
DEFAULT_AUTHOR = "Perplexity AI"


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
    backend: Literal["xtts", "google"] = "xtts",
    voice: str | None = None,
    endpoint: str | None = None,
    dry_run: bool = False,
    mode: Mode = "plain",
    studio_pauses: StudioPauses = DEFAULT_STUDIO_PAUSES,
    studio_music: StudioMusic = DEFAULT_STUDIO_MUSIC,
) -> list[Path]:
    """Return exported paths in order.

    resume=None disables speech caching and the manifest; False records a fresh
    manifest, and True reuses verified chapters from an existing manifest.
    Auto music is cached independently of resume.
    dry_run reports pending synthesis and music, returning planned paths without writing files.
    """
    if mode not in ("plain", "studio"):
        raise ValueError(f"Unbekannter Modus: {mode}")
    if not isinstance(studio_pauses, StudioPauses):
        raise TypeError("studio_pauses muss eine StudioPauses-Instanz sein")
    if not isinstance(studio_music, StudioMusic):
        raise TypeError("studio_music muss eine StudioMusic-Instanz sein")
    if output_format not in ("wav", "mp3"):
        raise ValueError(f"Unbekanntes Ausgabeformat: {output_format}")
    synthesizer: SynthesisBackend
    price_per_million = 0
    if backend == "xtts":
        if voice is not None or endpoint is not None:
            raise ValueError("voice und endpoint sind nur für Google TTS verfügbar.")
        synthesizer = Synthesizer(
            speaker_wav=speaker_wav,
            device=device,
            language=language,
            max_chars=max_chars,
        )
        # Preserve fingerprints of existing local runs (implicit XTTS backend).
        synthesis_settings = {
            "language": language,
            "device": device,
            "model": MODEL_NAME,
            "max_chars": max_chars,
        }
    elif backend == "google":
        if speaker_wav is not None or device != "auto" or max_chars != MAX_CHARS:
            raise ValueError("speaker_wav, device und max_chars sind XTTS-Optionen.")
        google = GoogleSynthesizer(language=language, voice=voice, endpoint=endpoint)
        synthesizer = google
        language = google.language
        price_per_million = google.price_per_million
        synthesis_settings = {
            "backend": "google",
            "language": language,
            "voice": google.voice,
            "endpoint": google.endpoint,
            "chunking_version": 1,
        }
    else:
        raise ValueError("Unbekanntes Backend (xtts oder google).")
    music_path = (
        studio_music.file if mode == "studio" and studio_music.mode == "file" else None
    )
    music = load_music(music_path) if music_path is not None else None
    book = parse_structured_markdown(md_path.read_text(encoding="utf-8"))
    if not book.chapters:
        if dry_run:
            _report_dry_run(0, 0, backend, price_per_million)
        return []

    input_paths = [
        path for path in (md_path, speaker_wav, music_path) if path is not None
    ]
    inputs = {path.resolve() for path in input_paths}
    if mode == "studio" and resume is not None:
        cache_dir = out_dir / SPEECH_CACHE_NAME
        if cache_dir.is_symlink() or (cache_dir.exists() and not cache_dir.is_dir()):
            raise ValueError("Ungültiges Sprach-Cache-Verzeichnis.")
        cache_root = cache_dir.resolve()
        if any(
            path.resolve().is_relative_to(cache_root)
            or (path.parent.resolve() / path.name).is_relative_to(cache_root)
            for path in input_paths
        ):
            raise ValueError("Eingabedatei liegt im reservierten Sprach-Cache.")
    if resume is not None and (out_dir / MANIFEST_NAME).resolve() in inputs:
        raise ValueError("Manifest würde eine Eingabedatei überschreiben.")
    for track, chapter in enumerate(book.chapters, start=1):
        destination = out_dir / f"{track:02d}_{slugify(chapter.title)}.{output_format}"
        if destination.resolve() in inputs:
            raise ValueError(
                f"Ausgabedatei würde eine Eingabe überschreiben: {destination}"
            )

    album = book.title or md_path.stem
    studio_plans = (
        build_studio_plans(
            book,
            fallback_title=album,
            author=author,
            language=language,
            pauses=studio_pauses,
        )
        if mode == "studio"
        else ()
    )
    use_manifest = resume is not None and (not dry_run or resume)
    speaker_hash = file_digest(speaker_wav) if use_manifest and speaker_wav else None
    auto_music = mode == "studio" and studio_music.mode == "auto"
    if auto_music:
        # Validate input/output collisions before any potentially billable call.
        if out_dir.exists() and not out_dir.is_dir():
            raise ValueError(f"Ausgabeziel ist kein Verzeichnis: {out_dir}")
        music_cache = MusicCache(out_dir, input_paths)
        request = music_request(book, album, studio_music)
        music = music_cache.read(request)
        print(f"Musikbackend: {request.model}")
        print(f"Musikcache: {'Hit' if music is not None else 'Miss'}")
        print(f"Musikgenerierungen: {int(music is None)}")
        price = (
            GOOGLE_MUSIC_PRICE_USD
            if request.backend == "google" and music is None
            else 0
        )
        print(f"Geschätzte Musikkosten: {price:.2f} USD (ohne Steuern)")
        if not dry_run and music is None:
            music_backend: MusicBackend = (
                LyriaBackend() if request.backend == "google" else StableAudioBackend()
            )
            music = music_cache.generate(request, music_backend)
        if music is not None and not dry_run:
            print(f"Lizenzhinweis: {music_license(request.backend)}")
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
    pause = AudioSegment.silent(duration=INTRO_OUTRO_PAUSE)
    paths = []
    manifest = Manifest(out_dir, resume=resume) if use_manifest else None
    characters = requests = 0
    cache = (
        SpeechCache(
            out_dir,
            synthesizer,
            {**synthesis_settings, "speaker": speaker_hash},
            resume=resume,
        )
        if mode == "studio" and resume is not None
        else None
    )
    for track, chapter in enumerate(book.chapters, start=1):
        intro = book.title if track == 1 else None
        outro = None
        if track == len(book.chapters) and book.title:
            outro = outro_text(book.title, author, language)

        plan = studio_plans[track - 1] if studio_plans else None

        path = out_dir / f"{track:02d}_{slugify(chapter.title)}.{output_format}"
        # Do not add a mode or plan field for plain: preserve legacy fingerprints.
        key_data = {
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
            **synthesis_settings,
        }
        if plan is not None:
            key_data.update(mode="studio", plan_version=PLAN_VERSION, plan=asdict(plan))
        music_intro = music is not None and track == 1
        music_outro = music is not None and track == len(book.chapters)
        if music is not None and (music_intro or music_outro):
            key_data["music"] = {
                "version": MUSIC_RENDER_VERSION,
                "sha256": music.digest,
                "fade_out_ms": studio_music.fade_out_ms,
                "intro": music_intro,
                "outro": music_outro,
            }
        key = fingerprint(key_data)
        # A dry-run cache miss has no known music digest. Do not mistake a
        # previous music-free boundary track for the requested auto rendering.
        unknown_music = (
            auto_music and music is None and track in (1, len(book.chapters))
        )
        if manifest and resume and not unknown_music and manifest.matches(path, key):
            paths.append(path)
            continue

        if dry_run:
            speech_texts = (
                plan.speech_texts if plan is not None else (intro, chapter.text, outro)
            )
            for text in speech_texts:
                if text:
                    chunks = (
                        cache.pending_chunks(text)
                        if cache
                        else synthesizer.chunks(text)
                    )
                    characters += sum(map(len, chunks))
                    requests += len(chunks)
            paths.append(path)
            continue

        if plan is not None:
            audio = render_track(
                plan,
                cache if cache is not None else synthesizer,
                music=music.audio if music is not None else None,
                intro=music_intro,
                outro=music_outro,
                fade_out_ms=studio_music.fade_out_ms,
            )
        else:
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

    if dry_run:
        _report_dry_run(characters, requests, backend, price_per_million)
    return paths


def _report_dry_run(characters: int, requests: int, backend: str, price: int) -> None:
    print(
        f"Dry-run ({backend}): {characters} Zeichen in {requests} Chunks zur Synthese."
    )
    if backend == "google":
        print(
            f"Geschätzte Synthesekosten: {characters * price / 1_000_000:.6f} USD "
            f"(Tarif: {price} USD pro 1 Mio. Zeichen; ohne Freikontingente)."
        )
        print(
            "Freikontingente, Steuern, Wiederholungen und tatsächlicher Verbrauch können die Abrechnung beeinflussen."
        )
    else:
        print("Lokale Synthese: keine API-Synthesekosten.")
