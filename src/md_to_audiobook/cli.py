"""Command line interface with optional TOML configuration."""

import argparse
import shutil
import sys
import tomllib
from dataclasses import fields
from pathlib import Path

from md_to_audiobook.direction import DEFAULT_STUDIO_PAUSES, StudioPauses
from md_to_audiobook.google import google_settings
from md_to_audiobook.music import (
    DEFAULT_STUDIO_MUSIC,
    StudioMusic,
    validate_google_project,
)
from md_to_audiobook.pipeline import DEFAULT_AUTHOR, generate_audiobook
from md_to_audiobook.synthesis import LANGUAGES, validate_speaker
from md_to_audiobook.usage import UsageLedger, validate_limit, voice_quota

DEFAULTS = {
    "output": Path("audio_kapitel"),
    "format": "wav",
    "language": "de",
    "device": "auto",
    "author": DEFAULT_AUTHOR,
    "resume": False,
    "backend": "xtts",
    "dry_run": False,
    "mode": "plain",
    "studio": DEFAULT_STUDIO_PAUSES,
    "studio_music": DEFAULT_STUDIO_MUSIC,
}
PATH_KEYS = {"input", "output", "speaker"}
MUSIC_KEYS = {
    "music",
    "music_file",
    "fade_out_ms",
    "music_backend",
    "music_device",
    "music_style",
    "google",
}
CHOICES = {
    "format": ("wav", "mp3"),
    "mode": ("plain", "studio"),
    "backend": ("xtts", "google"),
    "device": ("auto", "cpu", "cuda"),
}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="md2audio",
        description="Markdown-Dokument als Hörbuch erzeugen (CLI > TOML > Standard).",
        argument_default=argparse.SUPPRESS,
    )
    p.add_argument(
        "input", nargs="?", type=Path, default=None, help="Markdown-Eingabedatei"
    )
    p.add_argument(
        "--speaker", type=Path, help="WAV-Sprecherreferenz (nur XTTS, erforderlich)"
    )
    p.add_argument("-o", "--output", type=Path, help="Ausgabeordner (audio_kapitel)")
    p.add_argument("--format", choices=CHOICES["format"], help="Audioformat (wav)")
    p.add_argument("--mode", choices=CHOICES["mode"], help="Vertonungsmodus (plain)")
    p.add_argument(
        "--music", choices=("off", "file", "auto"), help="Studio-Musik (off)"
    )
    p.add_argument(
        "--music-backend", choices=("local", "google"), help="Musikgenerierung (local)"
    )
    p.add_argument(
        "--music-device",
        choices=("auto", "cpu", "cuda"),
        help="Lokales Musik-Rechengerät (auto: CPU)",
    )
    p.add_argument("--music-style", help="Manueller Musikstil (englisch empfohlen)")
    p.add_argument("--music-google-project", help="Google-Cloud-Projekt für Lyria")
    p.add_argument("--music-file", type=Path, help="Lokale WAV-/MP3-Musikdatei")
    p.add_argument("--fade-out-ms", type=int, help="Studio-Musik-Ausblenddauer (3000)")
    p.add_argument(
        "--language",
        help=f"XTTS: {', '.join(LANGUAGES)} (Standard: de); Google: Sprachcode (de-DE)",
    )
    p.add_argument(
        "--backend", choices=CHOICES["backend"], help="Synthese-Backend (xtts)"
    )
    p.add_argument("--voice", help="Google-Stimme (z. B. de-DE-Chirp3-HD-Orus)")
    p.add_argument(
        "--endpoint", help="Google API-Hostname (z. B. eu-texttospeech.googleapis.com)"
    )
    p.add_argument(
        "--monthly-character-limit",
        type=int,
        help="Google TTS: monatliche Zeichenobergrenze (0 = deaktiviert)",
    )
    p.add_argument(
        "--configure-usage",
        action="store_true",
        help="Lokale Verbrauchsdatenbank initialisieren; optional aktuelles SKU-Limit ändern",
    )
    p.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        help="Zeichen und Kosten ohne Synthese anzeigen",
    )
    p.add_argument(
        "--device", choices=CHOICES["device"], help="XTTS-Rechengerät (auto)"
    )
    p.add_argument("--author", help=f"Autor ({DEFAULT_AUTHOR})")
    p.add_argument("--config", type=Path, help="TOML-Konfigurationsdatei")
    p.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        help="Geprüfte Kapitel aus dem Manifest wiederverwenden (Standard: aus)",
    )
    return p


def _read_studio(value: object, directory: Path) -> dict:
    if not isinstance(value, dict):
        raise TypeError("studio muss eine TOML-Tabelle sein")
    unknown = value.keys() - ({"pauses"} | MUSIC_KEYS)
    if unknown:
        raise ValueError(f"Unbekannte studio-Schlüssel: {', '.join(sorted(unknown))}")
    pauses = value.get("pauses", {})
    if not isinstance(pauses, dict):
        raise TypeError("studio.pauses muss eine TOML-Tabelle sein")
    unknown = pauses.keys() - {field.name for field in fields(StudioPauses)}
    if unknown:
        raise ValueError(
            f"Unbekannte studio.pauses-Schlüssel: {', '.join(sorted(unknown))}"
        )
    result = {"studio": StudioPauses(**pauses)}
    if "music" in value:
        if value["music"] not in ("off", "file", "auto"):
            raise ValueError("studio.music muss off, file oder auto sein.")
        result["music"] = value["music"]
    if "music_file" in value:
        path = value["music_file"]
        if not isinstance(path, str) or not path.strip():
            raise ValueError("studio.music_file muss eine nichtleere Zeichenkette sein")
        result["music_file"] = directory / path
    if "fade_out_ms" in value:
        duration = value["fade_out_ms"]
        if type(duration) is not int or duration <= 0:
            raise ValueError("fade_out_ms muss eine positive Ganzzahl sein.")
        result["fade_out_ms"] = duration
    for key, choices in (
        ("music_backend", ("local", "google")),
        ("music_device", ("auto", "cpu", "cuda")),
    ):
        if key in value:
            if value[key] not in choices:
                raise ValueError(f"Ungültiger Wert für studio.{key}: {value[key]}")
            result[key] = value[key]
    if "music_style" in value:
        style = value["music_style"]
        if not isinstance(style, str) or not style.strip():
            raise ValueError(
                "studio.music_style muss eine nichtleere Zeichenkette sein."
            )
        result["music_style"] = style
    if "google" in value:
        google = value["google"]
        if not isinstance(google, dict):
            raise TypeError("studio.google muss eine TOML-Tabelle sein.")
        unknown = google.keys() - {"project"}
        if unknown:
            raise ValueError(
                f"Unbekannte studio.google-Schlüssel: {', '.join(sorted(unknown))}"
            )
        if "project" in google:
            result["music_google_project"] = validate_google_project(google["project"])
    return result


def read_config(path: Path) -> dict:
    with path.open("rb") as file:
        config = tomllib.load(file)
    allowed = (
        (DEFAULTS.keys() - {"studio_music"})
        | PATH_KEYS
        | {"voice", "endpoint", "monthly_character_limit"}
    )
    unknown = config.keys() - allowed
    if unknown:
        raise ValueError(f"Unbekannte TOML-Schlüssel: {', '.join(sorted(unknown))}")
    # Validate file syntax/types even when a CLI argument overrides a value.
    studio = (
        _read_studio(config.pop("studio"), path.parent) if "studio" in config else {}
    )
    for key, value in config.items():
        if key in {"resume", "dry_run"}:
            if not isinstance(value, bool):
                raise ValueError(f"{key} muss true oder false sein")
        elif key == "monthly_character_limit":
            validate_limit(value)
        elif not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} muss eine nichtleere Zeichenkette sein")
        if key in PATH_KEYS:
            config[key] = path.parent / value
    return config | studio


def resolve_settings(args: list[str] | None = None) -> dict:
    options = vars(parser().parse_args(args))
    # argparse on Python 3.11 may convert a suppressed positional default to Path.
    if options["input"] is None:
        del options["input"]
    if options.pop("configure_usage", False):
        allowed = {"voice", "language", "monthly_character_limit"}
        if options.keys() - allowed:
            raise ValueError("--configure-usage ist ein separater Verwaltungsaufruf.")
        if "monthly_character_limit" in options:
            _, voice, _ = google_settings(
                options.get("language", "de"), options.get("voice"), None
            )
            sku, limit = voice_quota(voice, options["monthly_character_limit"])
            return {"configure_usage": True, "sku": sku, "limit": limit}
        if options:
            raise ValueError("Stimmenwahl benötigt --monthly-character-limit.")
        return {"configure_usage": True}
    config_path = options.pop("config", None)
    provided = (read_config(config_path) if config_path else {}) | options
    studio_music = StudioMusic(
        mode=provided.pop("music", DEFAULT_STUDIO_MUSIC.mode),
        file=provided.pop("music_file", DEFAULT_STUDIO_MUSIC.file),
        fade_out_ms=provided.pop("fade_out_ms", DEFAULT_STUDIO_MUSIC.fade_out_ms),
        backend=provided.pop("music_backend", DEFAULT_STUDIO_MUSIC.backend),
        device=provided.pop("music_device", DEFAULT_STUDIO_MUSIC.device),
        style=provided.pop("music_style", DEFAULT_STUDIO_MUSIC.style),
        google_project=provided.pop(
            "music_google_project", DEFAULT_STUDIO_MUSIC.google_project
        ),
    )
    settings = DEFAULTS | provided | {"studio_music": studio_music}
    for key, choices in CHOICES.items():
        if settings[key] not in choices:
            raise ValueError(f"Ungültiger Wert für {key}: {settings[key]}")
    if not settings["author"].strip():
        raise ValueError("author darf nicht leer sein")
    if settings["backend"] == "google":
        if {"speaker", "device"} & provided.keys():
            raise ValueError("speaker und device sind nur für XTTS verfügbar.")
        settings["language"], settings["voice"], settings["endpoint"] = google_settings(
            settings["language"], settings.get("voice"), settings.get("endpoint")
        )
        _, settings["monthly_character_limit"] = voice_quota(
            settings["voice"], settings.get("monthly_character_limit")
        )
    else:
        if {"voice", "endpoint", "monthly_character_limit"} & provided.keys():
            raise ValueError(
                "voice, endpoint und monthly_character_limit sind nur für Google TTS verfügbar."
            )
        if settings["language"] not in LANGUAGES:
            raise ValueError(f"Unbekannte XTTS-Sprache: {settings['language']}")
    required = ("input", "speaker") if settings["backend"] == "xtts" else ("input",)
    for key in required:
        path = settings.get(key)
        if path is None or not path.is_file():
            raise ValueError(f"{key}: vorhandene Datei erforderlich ({path})")
    # Validate content before initializing the model.
    settings["input"].read_text(encoding="utf-8")
    if settings["backend"] == "xtts":
        validate_speaker(settings["speaker"])
    if (
        not settings["dry_run"]
        and settings["format"] == "mp3"
        and shutil.which("ffmpeg") is None
    ):
        raise ValueError("FFmpeg wird für MP3 benötigt (im PATH).")
    output = settings["output"]
    if output.exists() and not output.is_dir():
        raise ValueError(f"Ausgabeziel ist kein Verzeichnis: {output}")
    return settings


def main(args: list[str] | None = None) -> int:
    try:
        settings = resolve_settings(args)
        if settings.get("configure_usage"):
            ledger = UsageLedger()
            if "limit" in settings:
                print(ledger.set_limit(settings["sku"], settings["limit"]).describe())
            else:
                ledger.initialize()
                print(f"Google-TTS-Verbrauchsdatenbank initialisiert: {ledger.path}")
            return 0
        paths = generate_audiobook(
            settings["input"],
            settings["output"],
            speaker_wav=settings.get("speaker"),
            output_format=settings["format"],
            language=settings["language"],
            author=settings["author"],
            device=settings["device"],
            resume=settings["resume"],
            backend=settings["backend"],
            voice=settings.get("voice"),
            endpoint=settings.get("endpoint"),
            monthly_character_limit=settings.get("monthly_character_limit"),
            dry_run=settings["dry_run"],
            mode=settings["mode"],
            studio_pauses=settings["studio"],
            studio_music=settings["studio_music"],
        )
    except KeyboardInterrupt:
        print("Abgebrochen. Mit --resume fortsetzen.", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"Fehler: {exc}", file=sys.stderr)
        return 1
    if not settings["dry_run"]:
        print(f"Fertig: {len(paths)} Kapitel in {settings['output']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
