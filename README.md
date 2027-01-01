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
- Optionaler Studio-Modus mit gesprochenen Kapitelansagen und konfigurierbaren
  semantischen Pausen und optional eigener oder automatisch generierter Intro-/Outro-Musik, unabhängig
  vom Synthese-Backend.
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
| `--mode` | `plain` (Standard) oder `studio` |
| `--music` | Studio: `off` (Standard), `file` oder `auto` |
| `--music-backend` | Automatische Musik: `local` (Standard) oder `google` |
| `--music-device` | Lokales Musik-Rechengerät: `auto` (CPU), `cpu`, `cuda` |
| `--music-style` | Manueller Musikstil (englisch empfohlen) |
| `--music-google-project` | Google-Cloud-Projekt-ID für Lyria, alternativ Umgebungsvariable `GOOGLE_CLOUD_PROJECT` |
| `--music-file` | Lokale PCM-WAV-/MP3-Musikdatei bei `--music file` |
| `--fade-out-ms` | Studio: Musik-Ausblenddauer (3000 ms) |
| `--speaker` | Erforderliche WAV-Sprecherreferenz für XTTS (nicht für Google) |
| `--output`, `-o` | `audio_kapitel` |
| `--format` | `wav` oder `mp3` |
| `--language` | XTTS: `de`; Google: `de-DE` (vollständiger Sprachcode, siehe unten) |
| `--voice` | Nur Google: Name einer Stimme |
| `--endpoint` | Nur Google: API-Hostname |
| `--monthly-character-limit` | Nur Google: monatliche Zeichenobergrenze (Standard je SKU, 0 deaktiviert die Obergrenze) |
| `--configure-usage` | Separater Verwaltungsaufruf: lokale Verbrauchsdatenbank initialisieren bzw. das aktuelle SKU-Limit ändern |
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

Die [Beispielkonfiguration](examples/config.toml) zeigt den Plain-Modus;
eine separate [Studio-Konfiguration](examples/config.studio.toml) zeigt die Regieparameter.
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

## Studio-Modus (optional)

Der bisherige Plain-Modus bleibt Standard und vertont den Text wie bisher.
Der Studio-Modus ergänzt die Kapitelansagen und die syntaktisch bzw.
semantisch bestimmten Pausen, ohne den eigentlichen Dokumenttext zu
erweitern oder zusammenzufassen. Eine eigene Musikdatei kann Intro und Outro
mit Ducking und Fades unterlegen. Alternativ erzeugt `music = "auto"` ein
Instrumentalmotiv lokal oder über Google Lyria.

### Bedienung und Regie

```bash
uv run --locked --extra tts md2audio examples/bericht.md --speaker speaker.wav --mode studio -o audio_studio
uv run --locked --extra tts md2audio --config examples/config.studio.toml
# Google: zunächst den Zeichenbedarf und die Kosten prüfen (ohne SDK/API):
uv run --locked md2audio examples/bericht.md --backend google --mode studio --dry-run -o audio_studio_google
```

- Der erste Track enthält den Buchtitel und der letzte die Schlussansage
  mit Titel und Autor; ohne H1 wird der Dateiname ohne Endung als Buchtitel
  genutzt. Bei nur einem Track enthält dieser beide Ansagen.
- Ein Text vor dem ersten H2-Kapitel wird auf Deutsch als „Einleitung“ bzw.
  auf Englisch als „Introduction“ angesagt und nicht nummeriert.
- Nichtleere H2-Kapitel werden ab eins gezählt; bereits erkennbare arabische,
  römische oder ausgeschriebene Kapitelnummern werden nicht zusätzlich
  angesagt. Römische Nummern werden für die Sprachausgabe bei deutschen und
  englischen Ansagen in arabische Ziffern umgewandelt; Überschriften in
  Dateinamen und Metadaten bleiben unverändert. Ohne H2 gibt es keine weitere
  künstliche Kapitelansage.
- Deutsche und englische Kapitel- und Schlussansagen berücksichtigen
  auch regionale Sprachcodes (z. B. `en-US`, `de-DE`). Andere Sprachen
  sprechen nur vorhandene Kapitelüberschriften; der neutrale Abschluss
  enthält Titel und Autor.
- Dateinamen, Reihenfolge, Metadaten und die bisherige Filterung von
  Quellen, Fußnoten und Codeblöcken bleiben unverändert.

### Pausenkonfiguration

Die [Beispielkonfiguration](examples/config.studio.toml) nutzt die folgenden
Standardwerte in Millisekunden. Einzelne Werte können ohne Angabe der
übrigen Felder überschrieben werden. `0` deaktiviert die jeweilige Pause.

```toml
mode = "studio"

[studio.pauses]
paragraph_ms = 600
list_item_ms = 400
subheading_ms = 1200
chapter_heading_ms = 1500
chapter_transition_ms = 2500
```

- Absätze und andere normale Textblöcke werden mit `paragraph_ms` getrennt.
- Zwischen aufeinanderfolgenden Listenelementen gilt `list_item_ms`,
  zwischen Absätzen innerhalb desselben Listenelements `paragraph_ms`.
- Direkt vor und nach Unterüberschriften gilt `subheading_ms`; nach einer
  Kapitelansage hat `chapter_heading_ms` Vorrang.
- `chapter_transition_ms` folgt nur am Ende eines nichtletzten Tracks.
  Titel- und Schlussansage verwenden weiterhin jeweils 2.200 ms Abstand.
- Pro Grenze wird nur eine semantische Pause eingeplant; die
  technischen 200 ms zwischen TTS-Chunks innerhalb desselben
  Sprachelements bleiben unverändert.

Werte müssen nichtnegative Ganzzahlen sein; unbekannte TOML-Schlüssel
werden abgewiesen. `--mode plain` überschreibt `mode = "studio"` aus
der Konfiguration. Der Plain-Modus ignoriert gültige Studio-Pausenwerte.

Über die Python-Schnittstelle:

```python
from pathlib import Path

from md_to_audiobook.direction import StudioPauses
from md_to_audiobook.pipeline import generate_audiobook

generate_audiobook(
    Path("bericht.md"),
    Path("audio_studio"),
    speaker_wav=Path("stimme.wav"),
    mode="studio",
    studio_pauses=StudioPauses(paragraph_ms=800),
    resume=True,
)
```

### Eigene Musikdatei (optional)

```bash
uv run --locked --extra tts md2audio examples/bericht.md --speaker speaker.wav --mode studio --music file --music-file musik.wav --resume -o audio_studio
uv run --locked md2audio examples/bericht.md --backend google --mode studio --music file --music-file musik.wav --dry-run --resume -o audio_studio
```

Alternativ in der TOML-Konfiguration:

```toml
mode = "studio"

[studio]
music = "file"
music_file = "musik.wav"
fade_out_ms = 3000

[studio.pauses]
paragraph_ms = 600
```

- `music = "off"` ist Standard und deaktiviert Musik vollständig. Mit
  `--music off` lässt sie sich auch bei konfiguriertem Dateipfad abschalten.
  Gültige Studio-Einstellungen werden im Plain-Modus ignoriert.
- PCM-WAV (Mono/Stereo, 8/16/24/32 Bit, auch mit extensible-Header) und
  MP3 (mit FFmpeg im PATH) werden unterstützt. Verwende eine hörbare Datei
  von mindestens 20 ms, für ein musikalisches Motiv sinnvollerweise mehrere
  Sekunden. Die Datei wird vor TTS-Aufrufen vollständig eingelesen und decodiert,
  auch im Dry-run.
  Verwende ausschließlich Musik, für deren Nutzung du berechtigt bist.
- Das Intro beginnt mit 4 Sekunden Musik, die während der echten
  Titelansage abgesenkt wird. Beim Outro beginnt dasselbe Motiv kurz vor
  der Schlussansage (300 ms). Nach beiden Ansagen erfolgt ein Fade-out über
  `fade_out_ms` (positive Ganzzahl). Kurze Motive werden mit Crossfades
  wiederholt; lange Motive auf die benötigte Dauer zugeschnitten.
- Die Musik liegt ausschließlich unter den Titel-/Schlussansagen, nicht
  unter den Kapitelansagen oder dem Fließtext. Die ursprünglichen
  semantischen Pausen bleiben erhalten. Die Musik wird zeitabhängig gegenüber
  der lokalen Sprachlautstärke abgesenkt (geglättete Pegelhüllkurve). Nach dem
  Sprachende erholt sich der Musikpegel vor dem Ausblenden innerhalb der
  konfigurierten Ausblenddauer. Das fertige Kapitel wird auf maximal -3 dBFS
  normalisiert. Bei `music = "file"` kein zusätzlicher Download, Generierungsdienst oder API-Aufruf.
- Für Musik, Regie und Export mit sehr langen Dateien wird ausreichend
  Arbeitsspeicher benötigt.

Auch über Python konfigurierbar:

```python
from pathlib import Path

from md_to_audiobook.music import StudioMusic
from md_to_audiobook.pipeline import generate_audiobook

generate_audiobook(
    Path("bericht.md"),
    Path("audio_studio"),
    speaker_wav=Path("stimme.wav"),
    mode="studio",
    studio_music=StudioMusic(mode="file", file=Path("musik.wav"), fade_out_ms=3000),
    resume=True,
)
```

### Automatische Musikgenerierung (optional)

```toml
mode = "studio"

[studio]
music = "auto"
music_backend = "local"  # alternativ "google"
music_device = "auto"    # auto = CPU, alternativ "cuda"
# music_style = "minimal electronic ambient"
fade_out_ms = 3000
```

Das Backend ist unabhängig von der Wahl des TTS-Backends. Ein einziges
Instrumentalmotiv von rund 30 Sekunden wird für Intro und Outro verwendet.
Eine lokale, deterministische deutsch-/englischsprachige Stichwortsuche in
Buchtitel und Kapitelüberschriften wählt einen allgemeinen Musikstil
(elektronisch, atmosphärisch, Klavier oder Orchester, sonst neutrales Ambient).
`music_style` bzw. `--music-style` überschreibt die Auswahl. Englische
Stilbeschreibungen ohne Künstlernamen oder Referenzen auf existierende
Musikstücke sind empfohlen. Generierung und Seed sind separat vom Rendering. Der Seed ist
buchbezogen: Auch unterschiedliche lesbare Dokumente mit identischem Titel,
identischen Überschriften und identischem Stil-Prompt erhalten unabhängig
abgeleitete Seeds. Ein Seed garantiert weder bitgenaue Reproduzierbarkeit
über Modell- bzw. Hardwareversionen hinweg noch mathematisch garantierte
Eindeutigkeit im begrenzten Seed-Wertebereich.

#### Lokal: Stable Audio 3 Small-Music

Das Modell [Stable Audio 3 Small-Music](https://huggingface.co/stabilityai/stable-audio-3-small-music)
(433 Mio. Parameter, CPU- oder GPU-Inferenz) wird über den offiziellen
[Stable-Audio-CLI](https://github.com/Stability-AI/stable-audio-3) als
separater Prozess aufgerufen. Dadurch bleiben dessen Torch-Abhängigkeiten
von XTTS isoliert. Float32-WAV des Generators werden bei Bedarf verlustarm
in PCM16 umgewandelt; FFmpeg ist für WAV-Ausgabe nicht erforderlich.
Keine Installation oder Modellinitialisierung beim Import
von md2audio. CPU ist der konservative Standard, auch bei vorhandener GPU mit
wenig VRAM; für CUDA eine passende Torch-Installation und
`--music-device cuda` wählen. Laufzeit, RAM/VRAM und Qualität hängen von
der Hardware ab; sie wurden hier nicht auf der Zielhardware vermessen.

1. Modellbedingungen auf Hugging Face akzeptieren.
2. Den offiziellen CLI separat installieren, z. B. mit uv (CPU; die
   Revision fixiert die hier berücksichtigte CLI-Schnittstelle):

```bash
uv tool install --python 3.12 --torch-backend cpu "git+https://github.com/Stability-AI/stable-audio-3.git@4007b6f2987bcb760626c2b4ae3e3541753984e9"
uv tool update-shell
uvx --from huggingface-hub hf auth login
stable-audio --help
```

Terminal ggf. neu öffnen, damit `stable-audio` im PATH liegt. Für eine
NVIDIA-GPU kann stattdessen der zur Hardware und zum offiziellen Modell
passende CUDA-Torch-Backend installiert werden (siehe Upstream-Dokumentation).
Beim ersten echten Musiklauf können mehrere Modellkomponenten von Hugging
Face heruntergeladen werden. Die Inferenz erfolgt lokal, ohne Cloud-API
oder Upload des Prompts. Nach vollständigem Download kann die Inferenz
mit `HF_HUB_OFFLINE=1` offline betrieben werden.

```bash
uv run --locked --extra tts md2audio examples/bericht.md --speaker speaker.wav --mode studio --music auto --dry-run --resume -o audio_studio
uv run --locked --extra tts md2audio examples/bericht.md --speaker speaker.wav --mode studio --music auto --resume -o audio_studio
```

Keine API-Gebühren. Die Modellgewichte unterliegen der
[Stability AI Community License](https://stability.ai/license) und das
Text-Conditioning den [Gemma-Nutzungsbedingungen](https://ai.google.dev/gemma/terms).
Kommerzielle Nutzung ist nur unter den jeweiligen Bedingungen zulässig
(u. a. jährliche Umsatzgrenze von 1 Mio. USD und Registrierung für
kommerzielle Nutzung); die Lizenz des Projekts selbst bleibt MIT.

#### Google: Lyria 2

Google Lyria 2 (`lyria-002`) wird über die
[Vertex AI REST API](https://docs.cloud.google.com/gemini/platform/models/music/generate-music)
mit denselben ADC wie Google TTS angesprochen. Ein Projekt mit aktiver
Abrechnung, aktivierter Vertex AI API und geeigneten IAM-Berechtigungen
(z. B. Vertex AI User) ist erforderlich. Das bestehende TTS-Projekt
kann weiterverwendet werden:

```bash
uv sync --locked --extra google
gcloud services enable aiplatform.googleapis.com --project=PROJECT_ID
# Nur wenn ADC noch nicht eingerichtet:
gcloud auth application-default login
gcloud auth application-default set-quota-project PROJECT_ID
```

```toml
[studio]
music = "auto"
music_backend = "google"
# music_style = "minimal electronic ambient"

[studio.google]
project = "mein-google-cloud-projekt"
```

Alternativ `GOOGLE_CLOUD_PROJECT` setzen oder `--music-google-project PROJECT_ID`
verwenden (CLI > TOML > Umgebungsvariable). Die
[Google-Studio-Beispielkonfiguration](examples/config.studio.google.toml)
startet absichtlich als Dry-run; vor Nutzung die Projekt-ID ersetzen.

```bash
uv run --locked md2audio examples/bericht.md --backend google --mode studio --music auto --music-backend google --music-google-project PROJECT_ID --dry-run --resume -o audio_studio_google
uv run --locked --extra google md2audio examples/bericht.md --backend google --mode studio --music auto --music-backend google --music-google-project PROJECT_ID --resume -o audio_studio_google
```

- Der [Lyria-2-Tarif](https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/models/lyria-music-generation)
  beträgt 0,06 USD pro Clip (Stand 27.12.2026), unabhängig vom TTS-Tarif.
  Ein Cache-Hit verursacht keine Musik-API-Kosten. Preise verstehen sich
  als Schätzungen ohne Steuern.
- Nur der abgeleitete englische Musik-Prompt (bzw. der manuell angegebene
  Musikstil), Negativ-Prompt und Seed werden übertragen. Buchtitel und
  Kapitelüberschriften und der Buchtext werden nicht im Klartext übermittelt.
  Der Seed wird aus einem lokalen Fingerprint des lesbaren Buchinhalts per
  HMAC-SHA-256 mit einem zufällig erzeugten, lokal gespeicherten 256-Bit-Schlüssel
  abgeleitet und auf 31 Bit begrenzt. Ohne diesen Schlüssel kann der Seed nicht
  durch einfaches Hashen möglicher Buchtitel überprüft werden. Identische Seeds
  innerhalb desselben Caches können weiterhin korrelierbar sein; dies ist keine
  vollständige Anonymisierung. Ein manuell angegebener Stil sollte keine
  vertraulichen Daten enthalten.
  Die Musik-API verwendet den globalen Endpunkt; keine garantierte
  EU-Datenresidenz. Der bestehende TTS-Endpunkt ist davon unabhängig.
- [Google Cloud-Nutzungsbedingungen](https://cloud.google.com/terms)
  und Bedingungen für generative KI beachten. Überprüfe die Ergebnisse
  vor Veröffentlichung; kein Backend garantiert, dass ein Motiv frei von
  Rechten Dritter ist.

#### Lyria-Antworten und WAV-Reparatur

Der Import folgt ausschließlich den definierten Audiopositionen:
`audioContent`/`bytesBase64Encoded` enthalten Base64-Strings,
`result`/`audio`/`asset` enthalten ein Audioobjekt, einen Base64-String oder
eine einelementige Liste davon; `predictions`/`assets` sind Listen mit genau
einem Audioobjekt oder Base64-String. Diese Positionen dürfen verschachtelt
sein, pro Objekt ist jedoch nur eine Position zulässig. Explizite MIME-Typen
sind `audio/wav` für Audiowerte und zusätzlich `application/json` für
umschließende Objekte. Metadaten sind keine Quelle für Audiokandidaten;
zusätzliche RIFF-ähnliche Werte dort gelten als Widerspruch. Doppelte
JSON-Schlüssel, nicht unterstützte Strukturen, ungültiges Base64 und
unvollständige WAV-Container werden abgelehnt; es gibt keinen automatischen
zweiten API-Aufruf.

Bei der Studio-Hörprobe wurden verdoppelte Längenfelder im einfachen
Stereo-PCM-WAV (48 kHz, 16 Bit) beobachtet. Dieses Muster ist nicht von einer
tatsächlich halb abgeschnittenen Datei unterscheidbar. Der automatische
Import repariert es deshalb nicht. Nur wenn die Vollständigkeit einer
bereits gesicherten Datei **unabhängig** vom fehlerhaften Header bestätigt
wurde, können die Längenfelder lokal korrigiert werden:

```bash
uv run --offline --locked python -m md_to_audiobook.lyria_repair lyria.wav lyria-repariert.wav --confirm-complete
```

Die Quelle bleibt unverändert, die PCM-Daten bleiben bytegleich. Das Ziel
wird erst nach vollständigem Schreiben einer temporären Datei atomar und
ohne Überschreiben veröffentlicht (das Ziel-Dateisystem muss Hardlinks
unterstützen). Bei einem Schreibfehler bleibt kein unvollständiges Ziel
zurück. Die reparierte Datei kann anschließend mit
`--music file --music-file lyria-repariert.wav` verwendet werden, ohne
eine neue Musikgenerierung auszulösen. Die Bestätigung ist keine technische
Vollständigkeitsprüfung und darf bei unbekannter Herkunft nicht gesetzt werden.

#### Musikcache und Fehlerverhalten

Automatisch erzeugte Motive (PCM-WAV und SHA-256-Prüfsumme) liegen in
`.md2audio-music-cache/` im Ausgabeordner. Der versionierte Schlüssel
berücksichtigt einen lokalen Fingerprint des lesbaren Buchinhalts
(einschließlich Titel und Kapitelüberschriften), den effektiven Prompt,
Backend, Modell, Seed und Generierungsparameter. Der private Seed-Schlüssel
liegt als `seed.key` im gleichen Cache-Verzeichnis. Er wird beim ersten
echten Lauf erzeugt, bei intaktem Cache wiederverwendet und niemals an ein
Backend übertragen. Cache-Verzeichnis und Schlüssel nicht veröffentlichen
oder während eines aktiven Laufs löschen. Wird der Schlüssel gelöscht oder
beschädigt, wird er beim nächsten echten Lauf erneuert; alte Cache-Einträge
werden dadurch nicht mehr verwendet. Frühere Cache-Einträge aus der
Implementierung ohne privaten Schlüssel werden einmalig nicht wiederverwendet.
Die Cache-Version für Google-Musik ist 4, da zuvor reparierte Fragmente
oder falsch ausgewählte Audiokandidaten nicht zuverlässig von gültigen
Einträgen unterscheidbar sind. Vorhandene Google-Cache-Dateien der
Versionen 2 und 3 bleiben erhalten, werden aber nicht automatisch
übernommen; der Dry-run zeigt die möglicherweise erneut anfallenden
Generierungskosten.
Bereits unabhängig geprüfte Motive können als eigene Musikdatei verwendet
werden. Lokale Musikcache-Schlüssel bleiben unverändert.
Der Musikcache wird auch bei `--no-resume` oder Python-Aufrufen mit
`resume=None` gelesen und geschrieben. Änderungen an Fades, Pausen,
TTS-Stimme oder Audioformat erfordern keine neue Musik. Eine Änderung am
lesbaren Buchtext dagegen ergibt bewusst eine neue Buchidentität und somit
ein neues Motiv. Cache-Einträge werden vor dem Dekodieren anhand ihrer
Prüfsumme verifiziert; ungültige, stumme oder deutlich zu kurze Motive
(unter 90 % der nominalen Dauer, bei 30 Sekunden also unter 27 Sekunden)
werden nicht übernommen. Fehlende oder beschädigte Motive werden neu
generiert. Die Prüfung eigener Musikdateien bleibt davon unabhängig.
Nur der erste und letzte Track erhalten Musik; bei `--resume` wird
unveränderte Sprache aus dem Sprachcache weiterverwendet.

Der Dry-run zeigt Cache-Status, Anzahl ausstehender Musikgenerierungen
(0 oder 1) und geschätzte Musikkosten getrennt von TTS an, ohne Modell,
ADC oder API zu verwenden und ohne Dateien zu schreiben. Bei einem
Cache-Miss ist der spätere Musik-Hash noch unbekannt; Randtracks werden
bei der TTS-Schätzung konservativ geplant. Der Dry-run erzeugt weder einen
Seed-Schlüssel noch eine Lock-Datei; bei parallel laufender Generierung
kann die Schätzung daher zwischenzeitlich veralten.
Parallele echte `auto`-Läufe im selben Ausgabeordner werden über einen
prozessübergreifenden Dateilock serialisiert (einschließlich Rendering und
Manifest). Ein wartender Lauf prüft den Cache erneut und startet bei einem
Hit keine zweite Musikgenerierung. Andere Modi sollten nicht gleichzeitig
in denselben Ordner schreiben. Erkennbare Eingabe-/Ausgabekollisionen und
ungültige Datei- bzw. Verzeichnisziele werden vor der Musikgenerierung geprüft.
Nach Auswertung von Manifest und Caches werden nur noch ausstehende
Sprachchunks auf gültige Cache-Ziele und (bei echten Läufen) Schreibbarkeit
geprüft. Nur wenn Sprachsynthese nötig ist, prüft ein echter Auto-Lauf
die TTS-Abhängigkeiten, bei XTTS die Sprecherreferenz und Geräteverfügbarkeit
bzw. bei Google die Client-Initialisierung. Vollständig gecachte Sprache
benötigt weder ein TTS-Modell noch Schreibrechte im Sprachcache.
Bei einem Musikcache-Miss bleibt diese Planung konservativ, bis der
tatsächliche Musik-Hash feststeht. Der Dry-run bleibt frei von Modell-
und Cloud-Client-Initialisierung.
Fehlende Backends, ungültiges Audio und API-Fehler führen zum Abbruch mit
einem verständlichen Hinweis. Kein automatischer Cloud-Fallback, keine
automatischen kostenpflichtigen Wiederholungsversuche.
Nach der Bereitstellung des Motivs (auch bei Cache-Hit) erscheint ein
backendbezogener Lizenzhinweis in der Konsole. Musikcache bei Bedarf
manuell löschen, wenn kein Lauf aktiv ist.

### Sprachcache und Wiederaufnahme

Der Studio-Modus speichert bei CLI-Läufen zusätzlich einzelne normalisierte
TTS-Chunks als WAV mit SHA-256-Prüfsummen in `.md2audio-speech-cache/` im Ausgabeordner.
Der Cache-Schlüssel enthält den tatsächlich normalisierten TTS-Chunk,
Sprecherdatei bzw. Backend-/Stimmparameter und eine Cache-Version, aber
keine Regiepausen, Musik- oder Exporteinstellungen. Identische Chunks
benötigen innerhalb eines Laufs nur eine Synthese, auch wenn sie in
unterschiedlichen Sprachelementen vorkommen. Technische Chunk-Pausen werden
erst beim Zusammensetzen eingefügt. Fertige Kapitel
werden weiterhin über das Manifest geprüft; der Rendering-Schlüssel
berücksichtigt zusätzlich Musikinhalt (SHA-256), Fades und Regieplan.
Nur der erste und letzte Track werden durch Musikänderungen invalidiert.

- `--resume`: Fehlende oder beschädigte Kapitel werden aus geprüften
  Sprachchunks neu gerendert; nur fehlende oder beschädigte Chunks werden
  erneut synthetisiert. Nach einem Abbruch können auch bereits erzeugte
  Chunks eines unvollständigen Sprachelements weiterverwendet werden.
- `--no-resume` (Standard): bewusst frische Synthese und Aktualisierung des
  Sprachcaches, ohne vorhandene Sprachcache-Einträge zu verwenden. Für die
  Python-API deaktiviert `resume=None` den Sprachcache und das Manifest
  (der separate Musikcache bei `music = "auto"` bleibt aktiv). Plain-Manifeste
  und Studio-Manifeste ohne Musik aus Phase 1 bleiben gültig. Bisherige Sprachcache-Einträge auf Sprachelement-Ebene
  werden bei Resume als Fallback wiederverwendet, sofern das vollständige
  normalisierte Element unverändert ist und nicht alle aktuellen Chunks
  verifiziert vorliegen. Bei älteren Manifesten fehlt möglicherweise der
  Sprachcache.
- `--dry-run --resume` zählt nur tatsächlich fehlende normalisierte
  TTS-Chunks, auch bei Änderungen an Pausen, Musik und Format. Der Dry-run
  schreibt weder Cache noch Manifest oder Ausgabedateien, lädt kein
  Sprach- oder Musikmodell und ruft keine Cloud-API auf.
- Der Cache enthält lokale Sprachaufnahmen, benötigt zusätzlichen Platz
  und wird nicht automatisch bereinigt. Das Verzeichnis darf bei Bedarf
  manuell entfernt werden (nur wenn kein Lauf aktiv ist); vorhandene
  gültige Kapitel bleiben erhalten. Keine Eingabedateien dort ablegen.
  Parallele Läufe im selben Ausgabeordner werden nicht unterstützt.

Das lokale monatliche Google-Zeichenlimit berücksichtigt denselben
Sprachcache wie der Dry-run. Jeder tatsächlich begonnene API-Versuch
(einschließlich Retries) wird separat reserviert.

### Hörvergleich Plain / Studio (manuell)

Mit identischem Backend, derselben Stimme und getrennten Ausgabeordnern:

```bash
uv run --locked --extra tts md2audio examples/hoervergleich.md --speaker speaker.wav --mode plain -o vergleich_plain
uv run --locked --extra tts md2audio examples/hoervergleich.md --speaker speaker.wav --mode studio -o vergleich_studio
```

Der [Fachtext](examples/hoervergleich.md) enthält mehrere Kapitel, Absätze,
eine Unterüberschrift und eine Liste. Die Tracks beider Modi abspielen
und insbesondere Verständlichkeit, Kapitelnennung, natürliche Pausen,
Übergänge sowie Texttreue vergleichen; bei eigener oder generierter Musik zusätzlich die
Musikbalance und Fades prüfen. Alternativ ist das Google-Backend
mit identischer Stimme möglich; vor einem kostenpflichtigen Lauf
`--dry-run` verwenden. Die automatisierten Tests prüfen Regie und
Audiodauern mit Testsignalen, nicht die tatsächliche Hörqualität. Für Phase 3
gerne jeweils einen Durchlauf mit `--music auto --music-backend local` und
`--music auto --music-backend google` (mit Projekt-ID) in separaten Ordnern
vergleichen; mit Dry-run und anschließend Resume auch den Cache prüfen.
Eine reale Hörprobe oder ein lokaler Modellbenchmark wurde nicht durchgeführt.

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

Vor dem ersten Google-Dry-run bzw. der ersten Synthese einmalig die
[Verbrauchsdatenbank initialisieren](#kosten-limits-und-wiederaufnahme):

```bash
uv run --locked md2audio --configure-usage
```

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

**Einmalig vor der ersten Google-TTS-Nutzung (auch nach dem Upgrade):**

```bash
uv run --locked md2audio --configure-usage
```

Dieser Aufruf benötigt weder das Google-SDK noch ADC und erzeugt keine
Cloud-Kosten. Er initialisiert die lokale Verbrauchsdatenbank atomar, ohne
vorhandene Verbrauchsdaten zu löschen. Unter Linux muss das lokale
Dateisystem für die Erstinitialisierung Hardlinks unterstützen.
Nach einer fehlgeschlagenen Erstinitialisierung kann der Aufruf wiederholt
werden. Fehlt die Datenbank bei einem regulären Lauf, wird keine neue
angelegt und keine Google-TTS-Anfrage gesendet:
Bei Datenverlust zuerst eine Sicherung wiederherstellen und nicht unbedacht
neu initialisieren. Der Dry-run bleibt auch bei fehlender Datenbank
schreib- und API-frei; er meldet das unbekannte Restkontingent als Fehler.

Schätzung anhand der öffentlich angegebenen [Google-Tarife](https://cloud.google.com/text-to-speech/pricing)
(Stand 25.12.2026), in USD je 1 Mio. Zeichen außerhalb der Freikontingente:

| Stimme | Tarif | Monatliches Freikontingent | Lokales Standardlimit |
| --- | ---: | ---: | ---: |
| Chirp 3 HD | 30 USD | 1.000.000 | 950.000 |
| WaveNet | 4 USD | 4.000.000 | 3.800.000 |
| Neural2 | 16 USD | 1.000.000 | 950.000 |

Das lokale Limit enthält standardmäßig einen Sicherheitspuffer von 5 %.
Es gilt je Abrechnungs-SKU, nicht je Stimme, Sprache, Endpunkt,
Google-Cloud-Projekt oder Ausgabeverzeichnis. WaveNet und Standard
bzw. Neural2 und Polyglot teilen laut Google jeweils eine SKU; derzeit
unterstützt dieses Backend nur Chirp 3 HD, WaveNet und Neural2.
Der lokale Zähler fasst bewusst auch verschiedene Abrechnungskonten eines
Betriebssystembenutzers zusammen (konservativer als Googles getrennte
Freikontingente pro Abrechnungskonto).

`--dry-run` zählt die tatsächlich vorgesehenen normalisierten Sprechtexte
(einschließlich Intro/Outro und Leerzeichen). Zusammen mit `--resume`
werden bereits verifizierte Kapitel nicht eingerechnet. Für eine zum geplanten
Syntheselauf passende Schätzung müssen alle Einstellungen (insbesondere Format,
Stimme und Endpunkt) identisch sein; nur der Dry-run-Modus ändert sich. Es erfolgt
kein API-Aufruf, und auch Ausgabedateien, Manifest und Verbrauchsdatenbank
werden nicht verändert. Der Dry-run zeigt das lokale Limit, den erfassten
Verbrauch, das verbleibende Kontingent, den nächsten Abrechnungszeitraum
und ob die geplanten Zeichen hineinpassen. Dies ist nur eine Momentaufnahme:
Retries, andere parallele Läufe und ein Monatswechsel können das Ergebnis
bis zur tatsächlichen Synthese ändern.

Die Schätzung ist kein Kostendeckel: Freikontingente, Steuern, Änderungen
der Tarife, Wiederholungen und tatsächlicher Verbrauch beeinflussen die
Abrechnung. Prüfe die aktuellen Tarife vor der Synthese.

#### Lokales monatliches Zeichenlimit

Abweichende Limits werden über CLI oder TOML gesetzt; positive Ganzzahlen
begrenzen die Zeichen pro SKU und Monat, `0` deaktiviert ausdrücklich nur
die Obergrenze (die Datenbank wird weiterhin benötigt und alle Zeichen
werden erfasst). XTTS benötigt keine Verbrauchsdatenbank.

```toml
backend = "google"
voice = "de-DE-Chirp3-HD-Orus"
monthly_character_limit = 950000
```

```bash
uv run --locked md2audio examples/bericht.md --backend google --monthly-character-limit 850000 --dry-run
```

Das Limit wird bei der ersten Reservierung eines Monats für die SKU
gespeichert. Unterschiedliche Limits in gleichzeitig laufenden Prozessen
machen die Prüfung unsicher; daher werden abweichende Einstellungen im
laufenden Monat abgelehnt. Um das Limit bewusst zu ändern (auch auf `0`),
zuerst alle laufenden Synthesen beenden und separat konfigurieren:

```bash
uv run --locked md2audio --configure-usage --monthly-character-limit 850000
# Für eine andere SKU die entsprechende Stimme (und ggf. Sprache) angeben:
uv run --locked md2audio --configure-usage --voice de-DE-Wavenet-H --monthly-character-limit 3800000
```

Anschließend denselben Wert in CLI/TOML bzw. Python verwenden.
Die Änderung gilt für den laufenden Abrechnungsmonat und erhält den
bereits erfassten Verbrauch. Beim nächsten Monatswechsel greift erneut
die Konfiguration des ersten Syntheselaufs. Limitänderungen invalidieren
keine Audio-Caches oder Kapitel-Fingerprints.

Für Python-Aufrufe kann die Datenbank ebenfalls einmalig außerhalb eines
Dry-runs mit `from md_to_audiobook.usage import UsageLedger` und
`UsageLedger().initialize()` initialisiert werden; `generate_audiobook()`
und `GoogleSynthesizer` akzeptieren `monthly_character_limit` als
optionalen Keyword-Parameter.

**Speicherort und Datenschutz:**

- Linux: `$XDG_STATE_HOME/md-to-audiobook/usage.sqlite3`, andernfalls
  `~/.local/state/md-to-audiobook/usage.sqlite3`.
- Windows: `%LOCALAPPDATA%/md-to-audiobook/usage.sqlite3` (Fallback
  `~/AppData/Local/md-to-audiobook/usage.sqlite3`).
- SQLite speichert ausschließlich Monatskennung, SKU, Limit und
  reservierte Zeichensumme. Keine Sprechtexte, Zugangsdaten, Tokens oder
  Projekt-IDs. Datei sichern, nur bei inaktiven Läufen kopieren und nicht
  in Ausgabeverzeichnisse verschieben. Nicht gleichzeitig manuell bearbeiten.
- Der Monatswechsel erfolgt um Mitternacht des ersten Tages nach
  Pacific Time (`America/Los_Angeles`, mit Sommerzeit), entsprechend
  der Zeitzone der [Google-Billing-Reports](https://cloud.google.com/billing/docs/how-to/reports).
  Alte Monatszähler bleiben erhalten.

Vor dem ersten Synthese-Aufruf wird die geplante Zeichensumme geprüft.
Unmittelbar vor **jedem** API-Versuch werden die tatsächlich zu sendenden
Zeichen atomar und dauerhaft reserviert; parallele Prozesse mit derselben
Datenbank können das Limit nicht überschreiten. SDK- und gRPC-Retries
sind deaktiviert; nur die expliziten Anwendungs-Retries bleiben aktiv.
Bei Timeouts, sonstigen Fehlern oder Abbruch wird nichts zurückgebucht,
da Google den Versuch bereits verarbeitet haben könnte. Ist das Kontingent
unzureichend oder die Datenbank nicht zuverlässig les-/schreibbar, wird
keine weitere TTS-Anfrage geschickt. Verifizierte Kapitel und Sprachchunks
verbrauchen beim Resume kein zusätzliches Kontingent.

**Grenzen:** Dieses lokale Limit ist keine Garantie für eine Google-Rechnung
von 0 EUR. Die Datenbank kennt weder die tatsächlich von Google abgerechneten
Zeichen noch Anfragen anderer Anwendungen, Betriebssystembenutzer oder
Geräte. Bei gemeinsam genutzten Abrechnungskonten und bereits erfolgter
Nutzung muss das Limit vor der Synthese entsprechend reduziert werden:
Beispielsweise verbleiben bei 100.000 anderweitig verbrauchten
Chirp-Zeichen 850.000 Zeichen als lokale Obergrenze mit Sicherheitspuffer.
Bei bereits ausgeschöpftem Freikontingent nicht synthetisieren
(`0` bedeutet ausdrücklich unbegrenzt, nicht gesperrt).
Auch geänderte Google-Tarife/Freikontingente, abweichende Abrechnungszeiten
(z. B. Anfragen unmittelbar am Monatswechsel), ungenaue Systemuhren oder
Datenbankverlust können die lokale Bilanz von Googles tatsächlicher
Abrechnung abweichen lassen. Die lokale Datenbank ist kein globaler
Google-Abrechnungsschutz. Lyria und andere Cloud-Dienste werden separat
abgerechnet und sind nicht durch das TTS-Zeichenlimit geschützt.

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
Zahlen, Abkürzungen, mehrere Kapitel und Absätze. Beide Backends mit identischer
Sprache und gleichem Autor in getrennte Verzeichnisse exportieren:

```bash
uv run --locked --extra tts md2audio examples/hoervergleich.md --speaker speaker.wav --language de -o vergleich_xtts
uv run --locked --extra google md2audio examples/hoervergleich.md --backend google --language de-DE --voice de-DE-Chirp3-HD-Orus --endpoint eu-texttospeech.googleapis.com --dry-run -o vergleich_google
uv run --locked --extra google md2audio examples/hoervergleich.md --backend google --language de-DE --voice de-DE-Chirp3-HD-Orus --endpoint eu-texttospeech.googleapis.com -o vergleich_google
```

Die WAV-Tracks beider Backends anhören und anhand der folgenden Kriterien vergleichen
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
