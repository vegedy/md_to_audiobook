"""Command line interface with optional TOML configuration."""

import argparse
import shutil
import sys
import tomllib
from dataclasses import fields
from pathlib import Path

from pydub import AudioSegment

from md_to_audiobook.direction import DEFAULT_STUDIO_PAUSES, StudioPauses
from md_to_audiobook.google import google_settings
from md_to_audiobook.pipeline import DEFAULT_AUTHOR, generate_audiobook
from md_to_audiobook.synthesis import LANGUAGES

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
}
PATH_KEYS = {"input", "output", "speaker"}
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


def _read_studio(value: object) -> StudioPauses:
    if not isinstance(value, dict):
        raise TypeError("studio muss eine TOML-Tabelle sein")
    unknown = value.keys() - {"pauses"}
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
    return StudioPauses(**pauses)


def read_config(path: Path) -> dict:
    with path.open("rb") as file:
        config = tomllib.load(file)
    unknown = config.keys() - (DEFAULTS.keys() | PATH_KEYS | {"voice", "endpoint"})
    if unknown:
        raise ValueError(f"Unbekannte TOML-Schlüssel: {', '.join(sorted(unknown))}")
    # Validate file syntax/types even when a CLI argument overrides a value.
    for key, value in config.items():
        if key == "studio":
            config[key] = _read_studio(value)
            continue
        if key in {"resume", "dry_run"}:
            if not isinstance(value, bool):
                raise ValueError(f"{key} muss true oder false sein")
        elif not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} muss eine nichtleere Zeichenkette sein")
        if key in PATH_KEYS:
            config[key] = path.parent / value
    return config


def resolve_settings(args: list[str] | None = None) -> dict:
    options = vars(parser().parse_args(args))
    # argparse on Python 3.11 may convert a suppressed positional default to Path.
    if options["input"] is None:
        del options["input"]
    config_path = options.pop("config", None)
    provided = (read_config(config_path) if config_path else {}) | options
    settings = DEFAULTS | provided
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
    else:
        if {"voice", "endpoint"} & provided.keys():
            raise ValueError("voice und endpoint sind nur für Google TTS verfügbar.")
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
        try:
            with settings["speaker"].open("rb") as wav:
                if len(AudioSegment.from_wav(wav)) == 0:
                    raise ValueError("leere Audiodatei")
        except Exception as exc:
            raise ValueError(f"Ungültige WAV-Sprecherreferenz: {exc}") from exc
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
            dry_run=settings["dry_run"],
            mode=settings["mode"],
            studio_pauses=settings["studio"],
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
