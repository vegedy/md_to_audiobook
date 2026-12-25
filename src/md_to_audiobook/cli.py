"""Command line interface with optional TOML configuration."""

import argparse
import shutil
import sys
import tomllib
from pathlib import Path

from pydub import AudioSegment

from md_to_audiobook.pipeline import DEFAULT_AUTHOR, generate_audiobook
from md_to_audiobook.synthesis import LANGUAGES

DEFAULTS = {
    "output": Path("audio_kapitel"),
    "format": "wav",
    "language": "de",
    "device": "auto",
    "author": DEFAULT_AUTHOR,
    "resume": False,
}
PATH_KEYS = {"input", "output", "speaker"}
CHOICES = {
    "format": ("wav", "mp3"),
    "language": LANGUAGES,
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
    p.add_argument("--speaker", type=Path, help="WAV-Sprecherreferenz (erforderlich)")
    p.add_argument("-o", "--output", type=Path, help="Ausgabeordner (audio_kapitel)")
    p.add_argument("--format", choices=CHOICES["format"], help="Audioformat (wav)")
    p.add_argument("--language", choices=LANGUAGES, help="XTTS-Sprache (de)")
    p.add_argument("--device", choices=CHOICES["device"], help="Rechengerät (auto)")
    p.add_argument("--author", help=f"Autor ({DEFAULT_AUTHOR})")
    p.add_argument("--config", type=Path, help="TOML-Konfigurationsdatei")
    p.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        help="Geprüfte Kapitel aus dem Manifest wiederverwenden (Standard: aus)",
    )
    return p


def read_config(path: Path) -> dict:
    with path.open("rb") as file:
        config = tomllib.load(file)
    unknown = config.keys() - (DEFAULTS.keys() | PATH_KEYS)
    if unknown:
        raise ValueError(f"Unbekannte TOML-Schlüssel: {', '.join(sorted(unknown))}")
    # Validate file syntax/types even when a CLI argument overrides a value.
    for key, value in config.items():
        if key == "resume":
            if not isinstance(value, bool):
                raise ValueError("resume muss true oder false sein")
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
    settings = DEFAULTS | (read_config(config_path) if config_path else {}) | options
    for key, choices in CHOICES.items():
        if settings[key] not in choices:
            raise ValueError(f"Ungültiger Wert für {key}: {settings[key]}")
    if not settings["author"].strip():
        raise ValueError("author darf nicht leer sein")
    for key in ("input", "speaker"):
        path = settings.get(key)
        if path is None or not path.is_file():
            raise ValueError(f"{key}: vorhandene Datei erforderlich ({path})")
    # Validate content before initializing the model.
    settings["input"].read_text(encoding="utf-8")
    try:
        with settings["speaker"].open("rb") as wav:
            if len(AudioSegment.from_wav(wav)) == 0:
                raise ValueError("leere Audiodatei")
    except Exception as exc:
        raise ValueError(f"Ungültige WAV-Sprecherreferenz: {exc}") from exc
    if settings["format"] == "mp3" and shutil.which("ffmpeg") is None:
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
            speaker_wav=settings["speaker"],
            output_format=settings["format"],
            language=settings["language"],
            author=settings["author"],
            device=settings["device"],
            resume=settings["resume"],
        )
    except KeyboardInterrupt:
        print("Abgebrochen. Mit --resume fortsetzen.", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"Fehler: {exc}", file=sys.stderr)
        return 1
    print(f"Fertig: {len(paths)} Kapitel in {settings['output']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
