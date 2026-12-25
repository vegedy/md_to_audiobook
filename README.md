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
- XTTS bei Bedarf einmal je Lauf auf CPU oder CUDA laden (Standard).
- Optional Google Cloud Text-to-Speech mit Chirp 3 HD, WaveNet oder Neural2,
  UTF-8-begrenzten Anfragen und kostenfreiem Dry-run verwenden.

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
| `--backend` | `xtts` (Standard) oder `google` |
| `--speaker` | Erforderliche WAV-Sprecherreferenz für XTTS (nicht für Google) |
| `--output`, `-o` | `audio_kapitel` |
| `--format` | `wav` oder `mp3` |
| `--language` | XTTS: `de`; Google: `de-DE` (vollständiger Sprachcode, siehe unten) |
| `--voice` | Nur Google: Name einer Stimme |
| `--endpoint` | Nur Google: API-Hostname |
| `--device` | Nur XTTS: `auto` (CUDA falls verfügbar, sonst CPU), `cpu` oder `cuda` |
| `--author` | `Perplexity AI` |
| `--config` | Optionale TOML-Datei |
| `--resume` / `--no-resume` | Wiederaufnahme aktivieren/deaktivieren (Standard: aus) |
| `--dry-run` / `--no-dry-run` | Zeichen und Kosten ohne Synthese oder Schreibzugriffe ermitteln (Standard: aus) |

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
relevanten Einstellungen wiederverwendet (bei Google: Backend, Stimme,
Sprachcode und Endpunkt anstelle der Sprecherdatei und des XTTS-Modells). Geänderte, fehlende oder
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

## Google Cloud Text-to-Speech (optional)

### Installation und Authentifizierung

Google benötigt weder PyTorch noch eine Sprecher-WAV.

```bash
uv sync --locked --extra google
```

1. Ein Google-Cloud-Projekt mit aktivierter [Abrechnung](https://cloud.google.com/billing/docs/how-to/modify-project) einrichten.
2. Die [Text-to-Speech-API](https://console.cloud.google.com/apis/library/texttospeech.googleapis.com)
   für das Projekt aktivieren.
3. Die [Google Cloud CLI](https://cloud.google.com/sdk/docs/install) installieren und
   mit Application Default Credentials (ADC) authentifizieren. Ersetze PROJECT_ID
   durch die eigene Projekt-ID (Berechtigungen im Projekt vorausgesetzt):

```bash
gcloud services enable texttospeech.googleapis.com --project=PROJECT_ID
gcloud auth application-default login
gcloud auth application-default set-quota-project PROJECT_ID
```

Für verwaltete Umgebungen siehe [ADC](https://cloud.google.com/docs/authentication/application-default-credentials).
Zugangsdaten werden ausschließlich über ADC bezogen; keine Schlüsseldateien
oder Tokens in TOML oder ins Repository eintragen. Das Manifest enthält
nur Fingerprints und Datei-Prüfsummen, keine Zugangsdaten.

### Verwendung

```bash
# Zuerst eine kostenfreie Schätzung (auch ohne SDK oder ADC möglich):
uv run --locked md2audio examples/bericht.md --backend google --language de-DE --voice de-DE-Chirp3-HD-Orus --endpoint eu-texttospeech.googleapis.com --format mp3 --resume -o audio_google --dry-run

# Synthese über Chirp 3 HD; Text wird an Google übertragen:
uv run --locked --extra google md2audio examples/bericht.md --backend google --language de-DE --voice de-DE-Chirp3-HD-Orus --endpoint eu-texttospeech.googleapis.com --format mp3 --resume -o audio_google

# Alternative Stimmen (globaler Endpunkt):
uv run --locked --extra google md2audio examples/bericht.md --backend google --voice de-DE-Neural2-H --resume -o audio_neural2
uv run --locked --extra google md2audio examples/bericht.md --backend google --voice de-DE-Wavenet-H --resume -o audio_wavenet
```

Die [Google-Beispielkonfiguration](examples/config.google.toml) nutzt den
EU-Endpunkt und startet als Dry-run. Mit `--no-dry-run` wird synthetisiert:

```bash
uv run --locked --extra google md2audio --config examples/config.google.toml --no-dry-run
```

Für Google sind `speaker` und `device` nicht zulässig (auch nicht in TOML).
`voice` und `endpoint` gelten ausschließlich für Google. Der Sprachcode
muss zur Stimme passen. Standardmäßig wird `de-DE-Chirp3-HD-Orus` verwendet;
`de` und `en` sind Kurzformen für `de-DE` und `en-US`. Weitere unterstützte
Stimmen und Hörproben: [Stimmenliste](https://cloud.google.com/text-to-speech/docs/list-voices-and-types).
Die tatsächliche Verfügbarkeit der Stimme am gewählten Endpunkt prüft Google
bei der Synthese; ein Dry-run führt bewusst auch keine Stimmenabfrage aus.

Standard-Endpunkt ist `texttospeech.googleapis.com`. Bei Anforderungen an
die Datenregion kann `eu-texttospeech.googleapis.com` für Chirp 3 HD genutzt
werden. Nur offizielle TTS-Hostnamen sind zulässig; die Unterstützung
einzelner Stimmen hängt vom Endpunkt ab (siehe [regionale Endpunkte](https://cloud.google.com/text-to-speech/docs/endpoints)).
Vertrauliche Inhalte nur nach Prüfung der Datenschutzanforderungen übertragen.

Auch Python-Aufrufe unterstützen das Backend:

```python
paths = generate_audiobook(
    Path("bericht.md"),
    Path("audio_google"),
    backend="google",
    language="de-DE",
    voice="de-DE-Chirp3-HD-Orus",
    endpoint="eu-texttospeech.googleapis.com",
    resume=True,
)
```

### Kosten, Limits und Wiederaufnahme

Schätzung anhand der öffentlich angegebenen [Google-Tarife](https://cloud.google.com/text-to-speech/pricing)
(Stand 25.12.2026), in USD je 1 Mio. Zeichen außerhalb der Freikontingente:

| Stimme | Tarif |
| --- | ---: |
| Chirp 3 HD | 30 USD |
| WaveNet | 4 USD |
| Neural2 | 16 USD |

`--dry-run` zählt die tatsächlich vorgesehenen normalisierten Sprechtexte
(einschließlich Intro/Outro und Leerzeichen). Zusammen mit `--resume`
werden bereits verifizierte Kapitel nicht eingerechnet. Für eine zum geplanten
Syntheselauf passende Schätzung müssen alle Einstellungen (insbesondere Format,
Stimme und Endpunkt) identisch sein; nur der Dry-run-Modus ändert sich. Es erfolgt
kein API-Aufruf, und auch Ausgabedateien oder Manifest werden nicht verändert.
Die Schätzung ist kein Kostendeckel: Freikontingente, Steuern, Änderungen
der Tarife, Wiederholungen und tatsächlicher Verbrauch beeinflussen die
Abrechnung. Prüfe die aktuellen Tarife vor der Synthese.

Synchron werden maximal 5.000 UTF-8-Bytes pro Anfrage an Google gesendet;
Absatz-/Satzgrenzen haben Vorrang, bei überlangen Sätzen Wortgrenzen.
Mehrbytezeichen werden nicht zertrennt. Google liefert WAV (LINEAR16),
danach folgen die gemeinsame Normalisierung und WAV-/MP3-Ausgabe.
Nur temporäre API-Fehler werden bis zu zweimal erneut versucht (1/2 s
Wartezeit; je Anfrage 60 s Timeout). Kontingentfehler, fehlende ADC
und ungültige Anfragen werden direkt gemeldet. Auch Wiederholungen
können Kosten verursachen. [Kontingente und Eingabegrenzen](https://cloud.google.com/text-to-speech/quotas).

### Reproduzierbarer Hörvergleich (manuell)

Der [Beispieltext](examples/hoervergleich.md) enthält deutsche Fachsprache,
Zahlen, Abkürzungen und mehrere Absätze. Beide Backends mit identischer
Sprache und gleichem Autor in getrennte Verzeichnisse exportieren:

```bash
uv run --locked --extra tts md2audio examples/hoervergleich.md --speaker speaker.wav --language de -o vergleich_xtts
uv run --locked --extra google md2audio examples/hoervergleich.md --backend google --language de-DE --voice de-DE-Chirp3-HD-Orus --endpoint eu-texttospeech.googleapis.com --dry-run -o vergleich_google
uv run --locked --extra google md2audio examples/hoervergleich.md --backend google --language de-DE --voice de-DE-Chirp3-HD-Orus --endpoint eu-texttospeech.googleapis.com -o vergleich_google
```

Beide WAV-Dateien anhören und anhand der folgenden Kriterien vergleichen
(z. B. 1 = schlecht bis 5 = sehr gut; Texttreue zusätzlich gegen den Text prüfen):

- Verständlichkeit (insbesondere Zahlen und Prozentangaben)
- Fachbegriffe / Abkürzungen (CNN, Confounder, Kalibrierung)
- Prosodie, Satz- und Absatzübergänge
- Vollständigkeit und Texttreue: keine Auslassungen, Wiederholungen oder Ergänzungen

Der reale Hörvergleich ist manuell durchzuführen; automatisierte Tests
nutzen ausschließlich simulierte Sprachausgaben und prüfen keine Hörqualität.

## Entwicklung

Für die Entwicklung und die automatisierten Tests genügt die
Standardumgebung mit optionalem Google-SDK für die gemockten Cloud-Tests.
Dabei werden weder PyTorch noch das XTTS-Modell heruntergeladen; keine
Cloud-Zugangsdaten sind erforderlich. Ohne Google-SDK werden die spezifischen
Cloud-Tests übersprungen.

```bash
uv sync --locked --extra google
uv run --locked --extra google ruff check
uv run --locked --extra google ruff format --check
uv run --locked --extra google pytest
```

GitHub Actions führt diese Prüfungen bei jedem Push und Pull Request
unter Windows und Linux aus. Änderungen an den Abhängigkeiten erfolgen
über `uv add` bzw. `uv remove`. Die geänderte `uv.lock` wird mit
eingecheckt.
