# Automatische Generierung eines Hörbuchs auf Basis einer Markdown-Datei

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Kleines Projekt, das ich nutze, um Forschungsberichte aus Perplexity in
Hörbücher zu konvertieren.

## Features

- Markdown strukturiert lesen: H1 ist der Buchtitel, H2 sind Kapitel.
  Einleitung und Fließtext ohne H2 bleiben erhalten; leere Kapitel entfallen.
- Linktexte und Unterüberschriften vorlesen; Codeblöcke, Fußnoten und
  Quellenverzeichnisse auslassen (numerische Verweise in eckigen Klammern
  werden außerhalb von Inline-Code als Quellenverweise behandelt).
- Abkürzungen vor der Satzsegmentierung normalisieren und lange Sätze
  oder Einzelwörter in Chunks von höchstens 250 Zeichen aufteilen.
- Kapitel in einer gemeinsamen Pipeline in Dokumentreihenfolge als WAV
  oder MP3 exportieren; MP3-Dateien enthalten Kapitelname, Album, Autor
  und Tracknummer.
- XTTS bei Bedarf einmal je Lauf auf CPU oder CUDA laden.

## Installation

Voraussetzungen sind [uv](https://docs.astral.sh/uv/) und Python 3.11 oder 3.12
(Windows/Linux, x86-64). Für die MP3-Ausgabe wird [FFmpeg](https://ffmpeg.org/)
mit MP3-Encoder (libmp3lame) im PATH benötigt. Für die CUDA-Synthese ist eine
CUDA-fähige NVIDIA-GPU mit einem kompatiblen Treiber für CUDA 12.8 erforderlich.
Die CPU-Synthese benötigt keine NVIDIA-GPU.

```bash
git clone https://github.com/vegedy/md_to_audiobook.git
cd md_to_audiobook
uv sync --locked --extra tts
```

Die Abhängigkeiten einschließlich der CUDA-Wheels für PyTorch und
TorchAudio sind in `uv.lock` festgeschrieben. uv verwaltet die virtuelle
Umgebung und installiert bei Bedarf eine unterstützte Python-Version.

Dieses Projekt lädt das Modell
[coqui/XTTS-v2](https://huggingface.co/coqui/XTTS-v2) von Hugging Face
(`tts_models/multilingual/multi-dataset/xtts_v2`), lizenziert unter der
[Coqui Public Model License](https://coqui.ai/cpml).

## Verwendung

Eine vollständige Konvertierung ohne Änderungen am Quellcode:

```bash
uv run --locked --extra tts md2audio examples/bericht.md --speaker speaker.wav --output audio_kapitel --format mp3 --language de --device auto --author "Beispielautor"
```

Dazu eine eigene WAV-Datei mit einer klaren Sprachaufnahme als
`speaker.wav` im Repository-Verzeichnis ablegen. Verwende nur
Sprecheraufnahmen, für deren Nutzung du berechtigt bist. Beim ersten
Syntheselauf benötigt XTTS Internetzugang für den Modell-Download,
ausreichend Speicherplatz und die Bestätigung der Modelllizenz.
Nach Aktivierung der virtuellen Umgebung kann `md2audio` direkt
aufgerufen werden, etwa `md2audio bericht.md --speaker speaker.wav`.

```bash
uv run --locked md2audio --help
```

| Argument | Standard / Bedeutung |
| --- | --- |
| `input` | Markdown-Datei (UTF-8; alternativ in TOML) |
| `--speaker` | Erforderliche WAV-Sprecherreferenz |
| `--output`, `-o` | `audio_kapitel` |
| `--format` | `wav` oder `mp3` |
| `--language` | `de`; weitere XTTS-Sprachen siehe `--help` |
| `--device` | `auto`: CUDA falls verfügbar, sonst CPU; alternativ `cpu` oder `cuda` |
| `--author` | `Perplexity AI` |
| `--config` | Optionale TOML-Datei |
| `--resume` / `--no-resume` | Wiederaufnahme aktivieren/deaktivieren (Standard: aus) |

Deutsch verwendet die bisherige Abkürzungsnormalisierung. Andere Sprachen
verwenden sprachabhängige Satzsegmentierung, soweit verfügbar, ansonsten
begrenzte Textabschnitte. Das Outro wird auf Deutsch oder Englisch
formuliert; bei anderen Sprachen enthält es Titel und Autor.

### TOML und Wiederaufnahme

```bash
uv run --locked --extra tts md2audio --config examples/config.toml
# Nach einem Abbruch (auch wenn der erste Lauf ohne --resume gestartet wurde):
uv run --locked --extra tts md2audio --config examples/config.toml --resume
```

Die [Beispielkonfiguration](examples/config.toml) enthält alle Einstellungen.
CLI-Argumente überschreiben TOML-Werte, diese wiederum die Standards.
Relative TOML-Pfade beziehen sich auf die Konfigurationsdatei, relative
CLI-Pfade auf das aktuelle Arbeitsverzeichnis. Ungültige Eingaben werden
vor Synthesebeginn gemeldet.

Jeder CLI-Lauf speichert nach dem erfolgreichen Export eines Kapitels
atomar ein Manifest (`.md2audio-manifest.json`) im Ausgabeordner.
Mit `--resume` werden nur vorhandene, unveränderte Ausgaben mit passender
SHA-256-Prüfsumme, identischem Sprechtext, Sprecherdatei und identischen
relevanten Einstellungen wiederverwendet. Geänderte, fehlende oder
beschädigte Kapitel werden neu erzeugt. Ohne `--resume` startet ein neuer
Lauf. Eine bereits fertige Datei bleibt bei einem fehlgeschlagenen Export
erhalten. Nicht mehr zum Buch gehörige alte Dateien werden nicht gelöscht;
für verschiedene Bücher empfiehlt sich jeweils ein eigener Ausgabeordner.
Parallele Läufe im selben Ausgabeordner werden nicht unterstützt.

Die bisherigen Skripte bleiben als alternative Einstiegspunkte erhalten.

Die Pipeline kann auch direkt aus Python aufgerufen werden:

```python
from pathlib import Path

from md_to_audiobook.pipeline import generate_audiobook

paths = generate_audiobook(
    Path("bericht.md"),
    Path("audio_kapitel"),
    output_format="mp3",
    speaker_wav=Path("stimme.wav"),
    author="Autor",
    device="auto",
)
```

## Entwicklung

Für die Entwicklung und die automatisierten Tests genügt die
Standardumgebung. Dabei werden weder PyTorch noch das XTTS-Modell
heruntergeladen.

```bash
uv sync --locked
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked pytest
```

GitHub Actions führt diese Prüfungen bei jedem Push und Pull Request
unter Windows und Linux aus. Änderungen an den Abhängigkeiten erfolgen
über `uv add` bzw. `uv remove`. Die geänderte `uv.lock` wird mit
eingecheckt.
