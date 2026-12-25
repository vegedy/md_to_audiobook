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
- Je Kapitel eine WAV-Datei erzeugen
- WAV-Dateien in MP3 konvertieren und Metadaten hinzufügen

## Installation

Voraussetzungen sind [uv](https://docs.astral.sh/uv/), Python 3.11 oder 3.12
(Windows/Linux, x86-64) und [FFmpeg](https://ffmpeg.org/) im PATH. Für XTTS
benötigt das bisherige Skript eine CUDA-fähige NVIDIA-GPU mit einem
kompatiblen Treiber für CUDA 12.8.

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

Für die bisherige Bedienung die Eingabepfade, Sprecherreferenz und
Metadaten in `src/md_to_audiobook/md_to_wav.py` und
`src/md_to_audiobook/wav_to_mp3.py` anpassen. Anschließend aus dem
Repository-Verzeichnis ausführen.

```bash
uv run --locked --extra tts python md_to_wav.py
uv run --locked --extra tts python wav_to_mp3.py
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
