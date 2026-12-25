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

Bis zur CLI (Issue #4) werden die Einstellungen in
`src/md_to_audiobook/md_to_wav.py` vorgenommen: Markdown-Datei (`INPUT_MD`),
Ausgabeordner (`OUT_DIR`), Sprecherreferenz (`SPEAKER_WAV`), Autor
(`AUTHOR`), Gerät (`DEVICE`) und Ausgabeformat (`OUTPUT_FORMAT`).
`auto` (Standard) verwendet CUDA, wenn verfügbar, andernfalls die CPU;
`cpu` und `cuda` erlauben eine explizite Auswahl. Ist CUDA ausdrücklich
angefordert, aber nicht verfügbar, bricht die Synthese mit einem Fehler ab.

Anschließend aus dem Repository-Verzeichnis ausführen:

```bash
uv run --locked --extra tts python md_to_wav.py
```

Mit `OUTPUT_FORMAT = "mp3"` wird das Hörbuch direkt als MP3 erzeugt.
`wav_to_mp3.py` bleibt ein alternativer Einstiegspunkt für die direkte
MP3-Erzeugung aus Markdown mit denselben Einstellungen (kein zweiter
Konvertierungsschritt). Die Pipeline liest keine vorhandenen WAV-Dateien aus
dem Ausgabeordner ein. Abgeschlossene Kapitel werden einzeln veröffentlicht;
temporäre Synthese- und Exportdateien werden auch bei Fehlern entfernt.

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
