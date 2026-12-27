import shutil
import subprocess
from pathlib import Path

import pytest
from mutagen.easyid3 import EasyID3
from mutagen.mp3 import MP3
from pydub import AudioSegment
from pydub.generators import Sine

from md_to_audiobook import pipeline, synthesis
from md_to_audiobook.pipeline import generate_audiobook


class FakeTTS:
    def __init__(self):
        self.calls = []
        self.paths = []
        self.fail_on = None

    def tts_to_file(self, *, text, file_path, speaker_wav, language):
        self.calls.append((text, speaker_wav, language))
        path = Path(file_path)
        self.paths.append(path)
        if text == self.fail_on:
            path.write_bytes(b"partial audio")
            raise RuntimeError("synthesis failed")
        with path.open("wb") as file:
            Sine(440).to_audio_segment(duration=10, volume=-12).export(
                file, format="wav"
            )


@pytest.fixture
def fake_tts(monkeypatch):
    model = FakeTTS()
    loads = []

    def load(device):
        loads.append(device)
        return model

    monkeypatch.setattr(synthesis, "load_xtts", load)
    return model, loads


def write_book(tmp_path, text):
    source = tmp_path / "book.md"
    source.write_text(text, encoding="utf-8")
    return source


def assert_clean(model, out_dir):
    assert all(not path.exists() and not path.parent.exists() for path in model.paths)
    assert not list(out_dir.glob(".md-to-audiobook-*"))


def test_pipeline_uses_parsed_chapters_and_bounded_normalized_chunks(
    tmp_path, fake_tts
):
    model, loads = fake_tts
    source = write_book(
        tmp_path,
        "# Das Buch\n\nEine Einleitung.\n\n"
        "## Leer\n\n```\nNicht lesen\n```\n\n"
        "## Kapitel\n\nDr. Müller nutzt [einen Link](https://example.org)[^1]. "
        + "x" * 80
        + "\n\n## Leer\n\n[^2]\n",
    )
    out_dir = tmp_path / "audio"
    speaker = tmp_path / "stimme.wav"
    paths = generate_audiobook(
        source, out_dir, speaker_wav=speaker, device="cpu", max_chars=25
    )

    assert [path.name for path in paths] == ["01_einleitung.wav", "02_kapitel.wav"]
    assert all(path.is_file() for path in paths)
    assert loads == ["cpu"]
    assert all(s == str(speaker) and lang == "de" for _, s, lang in model.calls)
    calls = [text for text, _, _ in model.calls]
    assert all(0 < len(chunk) <= 25 for chunk in calls)
    combined = " ".join(calls)
    assert "Eine Einleitung." in combined
    assert "Doktor Müller nutzt" in combined
    assert "einen Link." in combined
    assert sum(len(chunk) for chunk in calls if set(chunk) == {"x"}) == 80
    assert "Nicht lesen" not in combined
    assert "https://" not in combined
    assert "[^" not in combined
    assert_clean(model, out_dir)


def test_document_order_intro_outro_pauses_normalization_and_foreign_files(
    tmp_path, fake_tts
):
    model, loads = fake_tts
    source = write_book(
        tmp_path,
        "# Das Buch\n\n## Leer\n\n"
        "## Zulu\n\nErster Satz. Zweiter Satz.\n\n"
        "## Mitte\n\nMittlerer Satz.\n\n"
        "## Alpha\n\nLetzter Satz.\n\n## Leer\n",
    )
    out_dir = tmp_path / "audio"
    out_dir.mkdir()
    foreign = out_dir / "00_fremd.wav"
    foreign.write_bytes(b"unrelated file")

    paths = generate_audiobook(source, out_dir, author="Ada")
    assert [path.name for path in paths] == [
        "01_zulu.wav",
        "02_mitte.wav",
        "03_alpha.wav",
    ]
    assert [text for text, _, _ in model.calls] == [
        "Das Buch",
        "Erster Satz.",
        "Zweiter Satz.",
        "Mittlerer Satz.",
        "Letzter Satz.",
        "Sie hörten: Das Buch, geschrieben von Ada",
    ]
    assert loads == ["auto"]

    durations = [2430, 10, 2220]
    for path, duration in zip(paths, durations, strict=True):
        with path.open("rb") as wav:
            audio = AudioSegment.from_wav(wav)
        assert len(audio) == pytest.approx(duration, abs=2)
        assert audio.max_dBFS == pytest.approx(-3.0, abs=0.1)
    # The first chapter has both the intro pause and the inter-chunk pause.
    with paths[0].open("rb") as wav:
        first = AudioSegment.from_wav(wav)
    assert first[100:2100].rms == 0
    assert first[2240:2390].rms == 0

    assert foreign.read_bytes() == b"unrelated file"
    assert set(out_dir.iterdir()) == {*paths, foreign}
    assert_clean(model, out_dir)


def test_mp3_exports_only_current_chapters_with_metadata(
    tmp_path, fake_tts, monkeypatch
):
    model, loads = fake_tts
    source = write_book(
        tmp_path, "# Buchtitel\n\n## Zulu\n\nErster.\n\n## Alpha\n\nZweiter."
    )
    out_dir = tmp_path / "audio"
    out_dir.mkdir()
    foreign = out_dir / "fremd.wav"
    foreign.write_bytes(b"not a wav")
    conversions = []

    def encode(command, *, check):
        assert check
        assert command[0] == "ffmpeg"
        wav_path = Path(command[command.index("-i") + 1])
        mp3_path = Path(command[-1])
        with wav_path.open("rb") as wav:
            assert len(AudioSegment.from_wav(wav)) > 0
        assert wav_path.parent == mp3_path.parent
        assert wav_path.parent != out_dir
        conversions.append((wav_path, mp3_path))
        mp3_path.write_bytes(b"fake encoded audio")

    monkeypatch.setattr(pipeline.subprocess, "run", encode)
    paths = generate_audiobook(source, out_dir, output_format="mp3", author="Ada")

    assert [path.name for path in paths] == ["01_zulu.mp3", "02_alpha.mp3"]
    assert loads == ["auto"]
    assert len(conversions) == 2
    for track, (path, title) in enumerate(zip(paths, ["Zulu", "Alpha"]), start=1):
        tags = EasyID3(path)
        assert tags["title"] == [title]
        assert tags["album"] == ["Buchtitel"]
        assert tags["artist"] == ["Ada"]
        assert tags["tracknumber"] == [str(track)]
    assert all(not path.exists() for pair in conversions for path in pair)
    assert foreign.read_bytes() == b"not a wav"
    assert set(out_dir.iterdir()) == {*paths, foreign}
    assert_clean(model, out_dir)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg nicht installiert")
def test_real_mp3_encoding_with_simulated_speech(tmp_path, fake_tts):
    model, _ = fake_tts
    source = write_book(tmp_path, "Fließtext ohne Titel.")
    out_dir = tmp_path / "audio"

    (path,) = generate_audiobook(source, out_dir, output_format="mp3", author="Ada")

    assert MP3(path).info.length > 0
    tags = EasyID3(path)
    assert tags["title"] == ["Inhalt"]
    assert tags["album"] == ["book"]
    assert tags["artist"] == ["Ada"]
    assert tags["tracknumber"] == ["1"]
    assert [text for text, _, _ in model.calls] == ["Fließtext ohne Titel."]
    assert_clean(model, out_dir)


def test_failed_synthesis_removes_all_temporary_files(tmp_path, fake_tts):
    model, loads = fake_tts
    model.fail_on = "Fehler."
    source = write_book(
        tmp_path,
        "# Buch\n\n## Zuerst\n\nErfolg.\n\n## Danach\n\nFehler.\n\n## Leer\n",
    )
    out_dir = tmp_path / "audio"
    out_dir.mkdir()
    foreign = out_dir / "fremd.wav"
    foreign.write_bytes(b"unrelated")

    with pytest.raises(RuntimeError, match="synthesis failed"):
        generate_audiobook(source, out_dir)

    assert loads == ["auto"]
    assert set(out_dir.iterdir()) == {out_dir / "01_zuerst.wav", foreign}
    assert foreign.read_bytes() == b"unrelated"
    assert_clean(model, out_dir)


def test_failed_mp3_export_removes_temporary_files_and_preserves_existing_output(
    tmp_path, fake_tts, monkeypatch
):
    model, _ = fake_tts
    source = write_book(tmp_path, "Fließtext.")
    out_dir = tmp_path / "audio"
    out_dir.mkdir()
    existing = out_dir / "01_inhalt.mp3"
    existing.write_bytes(b"previous output")
    temporary = []

    def fail(command, *, check):
        wav_path = Path(command[command.index("-i") + 1])
        mp3_path = Path(command[-1])
        assert wav_path.exists()
        mp3_path.write_bytes(b"partial mp3")
        temporary.extend([wav_path, mp3_path])
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(pipeline.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        generate_audiobook(source, out_dir, output_format="mp3")

    assert all(not path.exists() and not path.parent.exists() for path in temporary)
    assert set(out_dir.iterdir()) == {existing}
    assert existing.read_bytes() == b"previous output"
    assert_clean(model, out_dir)


def test_empty_book_does_not_initialize_tts(tmp_path, fake_tts):
    model, loads = fake_tts
    source = write_book(tmp_path, "# Titel\n\n## Leeres Kapitel")
    out_dir = tmp_path / "audio"
    assert generate_audiobook(source, out_dir) == []
    assert not loads
    assert not model.calls
    assert not out_dir.exists()


def test_single_chapter_includes_both_intro_and_outro_and_loads_once_per_run(
    tmp_path, fake_tts
):
    model, loads = fake_tts
    source = write_book(tmp_path, "# Buch\n\nText.")
    for run in (1, 2):
        paths = generate_audiobook(source, tmp_path / f"audio{run}", author="Ada")
        assert len(paths) == 1
        with paths[0].open("rb") as wav:
            audio = AudioSegment.from_wav(wav)
        assert len(audio) == pytest.approx(4430, abs=2)
    assert loads == ["auto", "auto"]
    assert [text for text, _, _ in model.calls] == [
        "Buch",
        "Text.",
        "Sie hörten: Buch, geschrieben von Ada",
    ] * 2
    assert_clean(model, tmp_path / "audio2")


def test_resume_after_interruption_and_change(tmp_path, fake_tts):
    model, loads = fake_tts
    source = write_book(tmp_path, "## A\n\nFirst.\n\n## B\n\nSecond.\n\n## C\n\nThird.")
    out_dir = tmp_path / "audio"
    model.fail_on = "Second."
    with pytest.raises(RuntimeError, match="synthesis failed"):
        generate_audiobook(source, out_dir, resume=False, language="en")
    assert (out_dir / "01_a.wav").is_file()
    assert not (out_dir / "02_b.wav").exists()
    assert_clean(model, out_dir)

    model.fail_on = None
    model.calls.clear()
    paths = generate_audiobook(source, out_dir, resume=True, language="en")
    assert [text for text, _, _ in model.calls] == ["Second.", "Third."]
    assert all(lang == "en" for _, _, lang in model.calls)
    assert len(paths) == 3

    model.calls.clear()
    source.write_text(
        "## A\n\nFirst.\n\n## B\n\nChanged.\n\n## C\n\nThird.", encoding="utf-8"
    )
    assert generate_audiobook(source, out_dir, resume=True, language="en") == paths
    assert [text for text, _, _ in model.calls] == ["Changed."]

    model.calls.clear()
    loads.clear()
    assert generate_audiobook(source, out_dir, resume=True, language="en") == paths
    assert not model.calls
    assert not loads


def test_resume_rejects_missing_corrupted_and_changed_speaker(tmp_path, fake_tts):
    model, _ = fake_tts
    source = write_book(tmp_path, "## A\n\nFirst.\n\n## B\n\nSecond.")
    speaker = tmp_path / "speaker.wav"
    speaker.write_bytes(b"speaker 1")
    out_dir = tmp_path / "audio"
    paths = generate_audiobook(source, out_dir, speaker_wav=speaker, resume=False)
    paths[0].write_bytes(b"partial")
    paths[1].unlink()

    model.calls.clear()
    generate_audiobook(source, out_dir, speaker_wav=speaker, resume=True)
    assert [text for text, _, _ in model.calls] == ["First.", "Second."]

    speaker.write_bytes(b"speaker 2")
    model.calls.clear()
    generate_audiobook(source, out_dir, speaker_wav=speaker, resume=True)
    assert [text for text, _, _ in model.calls] == ["First.", "Second."]

    model.calls.clear()
    generate_audiobook(source, out_dir, speaker_wav=speaker, resume=True, device="cpu")
    assert [text for text, _, _ in model.calls] == ["First.", "Second."]


def test_resume_invalidates_boundary_audio_when_book_title_or_chapters_change(
    tmp_path, fake_tts
):
    model, _ = fake_tts
    source = write_book(tmp_path, "# Book\n\n## A\n\nFirst.\n\n## B\n\nSecond.")
    out_dir = tmp_path / "audio"
    generate_audiobook(source, out_dir, resume=False, language="en")
    model.calls.clear()
    source.write_text(
        "# Book\n\n## A\n\nFirst.\n\n## B\n\nSecond.\n\n## C\n\nThird.",
        encoding="utf-8",
    )
    generate_audiobook(source, out_dir, resume=True, language="en")
    assert [text for text, _, _ in model.calls] == [
        "Second.",
        "Third.",
        "You listened to: Book, written by Perplexity AI",
    ]


def test_corrupt_manifest_rebuilds(tmp_path, fake_tts):
    from md_to_audiobook.manifest import MANIFEST_NAME

    model, _ = fake_tts
    source = write_book(tmp_path, "Text.")
    out_dir = tmp_path / "audio"
    generate_audiobook(source, out_dir, resume=False)
    (out_dir / MANIFEST_NAME).write_text("{broken", encoding="utf-8")
    model.calls.clear()
    generate_audiobook(source, out_dir, resume=True)
    assert [text for text, _, _ in model.calls] == ["Text."]


def test_studio_xtts_chunk_and_semantic_pauses(tmp_path, fake_tts, capsys):
    model, loads = fake_tts
    source = write_book(tmp_path, "# Book\n\n## Basics\n\nFirst. Second.\n\nThird.")
    out_dir = tmp_path / "studio"
    settings = {"mode": "studio", "author": "Ada", "language": "en"}
    expected = [
        "Book",
        "Chapter 1: Basics",
        "First.",
        "Second.",
        "Third.",
        "You listened to: Book, written by Ada",
    ]
    planned = generate_audiobook(source, out_dir, **settings, dry_run=True)
    assert (
        f"{sum(map(len, expected))} Zeichen in {len(expected)} Chunks"
        in capsys.readouterr().out
    )
    assert not model.calls and not loads and not out_dir.exists()

    (path,) = generate_audiobook(source, out_dir, **settings)
    assert [path] == planned
    assert path.name == "01_basics.wav"
    assert [text for text, _, _ in model.calls] == expected
    assert loads == ["auto"]
    audio = AudioSegment.from_wav(path)
    # Six 10 ms chunks, title/outro pauses, heading pause, one technical
    # intra-paragraph pause, and one semantic paragraph pause, without overlap.
    assert len(audio) == pytest.approx(6760, abs=2)
    assert audio[50:2150].rms == 0
    assert audio[2250:3650].rms == 0
    assert audio[3740:3900].rms == 0
    assert audio[3950:4500].rms == 0
    assert audio.max_dBFS == pytest.approx(-3.0, abs=0.1)
    assert_clean(model, out_dir)


def test_studio_resume_mode_switch_legacy_fingerprint_and_changed_pause(
    tmp_path, fake_tts, capsys
):
    from md_to_audiobook.direction import StudioPauses
    from md_to_audiobook.manifest import Manifest, fingerprint

    model, loads = fake_tts
    source = write_book(tmp_path, "# Book\n\n## A\n\nFirst.\n\nAgain.\n\n## B\n\nLast.")
    out_dir = tmp_path / "audio"
    args = {"author": "Ada", "language": "en"}
    paths = generate_audiobook(source, out_dir, **args, resume=False)

    # Exact pre-studio fingerprint (existing v1 manifests need no migration).
    legacy_key = fingerprint(
        {
            "source": str(source.resolve()),
            "intro": "Book",
            "text": "First.\n\nAgain.",
            "outro": None,
            "title": "A",
            "album": "Book",
            "author": "Ada",
            "track": 1,
            "format": "wav",
            "speaker": None,
            "language": "en",
            "device": "auto",
            "model": synthesis.MODEL_NAME,
            "max_chars": synthesis.MAX_CHARS,
        }
    )
    assert Manifest(out_dir, resume=True).matches(paths[0], legacy_key)
    model.calls.clear()
    loads.clear()
    assert generate_audiobook(source, out_dir, **args, resume=True) == paths
    assert not model.calls and not loads

    assert (
        generate_audiobook(source, out_dir, **args, resume=True, mode="studio") == paths
    )
    assert [text for text, _, _ in model.calls] == [
        "Book",
        "Chapter 1: A",
        "First.",
        "Again.",
        "Chapter 2: B",
        "Last.",
        "You listened to: Book, written by Ada",
    ]
    first = AudioSegment.from_wav(paths[0])
    # No silence is repeated at the start of the second track.
    assert len(first) == pytest.approx(6840, abs=2)
    assert first[-2500:].rms == 0
    assert AudioSegment.from_wav(paths[1])[:10].rms > 0

    model.calls.clear()
    loads.clear()
    generate_audiobook(source, out_dir, **args, resume=True, mode="studio")
    assert not model.calls and not loads

    changed = StudioPauses(paragraph_ms=700)
    before = paths[1].read_bytes()
    manifest = (out_dir / ".md2audio-manifest.json").read_bytes()
    generate_audiobook(
        source,
        out_dir,
        **args,
        resume=True,
        mode="studio",
        studio_pauses=changed,
        dry_run=True,
    )
    assert "0 Zeichen in 0 Chunks" in capsys.readouterr().out
    assert not model.calls and not loads
    assert (out_dir / ".md2audio-manifest.json").read_bytes() == manifest
    generate_audiobook(
        source, out_dir, **args, resume=True, mode="studio", studio_pauses=changed
    )
    assert not model.calls and not loads
    assert len(AudioSegment.from_wav(paths[0])) == pytest.approx(6940, abs=2)
    assert paths[1].read_bytes() == before

    model.calls.clear()
    paths[1].write_bytes(b"bad")
    generate_audiobook(
        source, out_dir, **args, resume=True, mode="studio", studio_pauses=changed
    )
    assert not model.calls and not loads

    model.calls.clear()
    generate_audiobook(source, out_dir, **args, resume=True)
    assert [text for text, _, _ in model.calls] == [
        "Book",
        "First.",
        "Again.",
        "Last.",
        "You listened to: Book, written by Ada",
    ]
    assert Manifest(out_dir, resume=True).matches(paths[0], legacy_key)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg nicht installiert")
def test_studio_mp3_retains_track_metadata(tmp_path, fake_tts):
    from md_to_audiobook.music import StudioMusic

    model, _ = fake_tts
    source = write_book(tmp_path, "## A\n\nFirst.\n\n## B\n\nLast.")
    music = _write_motif(tmp_path / "motif.wav")
    paths = generate_audiobook(
        source,
        tmp_path / "studio",
        author="Ada",
        language="en",
        mode="studio",
        output_format="mp3",
        studio_music=StudioMusic("file", music, 500),
    )
    assert [path.name for path in paths] == ["01_a.mp3", "02_b.mp3"]
    for track, (path, title) in enumerate(zip(paths, ("A", "B"), strict=True), 1):
        assert MP3(path).info.length > 4
        tags = EasyID3(path)
        assert tags["title"] == [title]
        assert tags["album"] == ["book"]
        assert tags["artist"] == ["Ada"]
        assert tags["tracknumber"] == [str(track)]
    assert [text for text, _, _ in model.calls] == [
        "book",
        "Chapter 1: A",
        "First.",
        "Chapter 2: B",
        "Last.",
        "You listened to: book, written by Ada",
    ]


def test_studio_empty_book_does_not_initialize_tts(tmp_path, fake_tts):
    model, loads = fake_tts
    source = write_book(tmp_path, "# Book\n\n## Leer")
    out_dir = tmp_path / "studio"
    assert generate_audiobook(source, out_dir, mode="studio") == []
    assert not model.calls and not loads and not out_dir.exists()


@pytest.mark.parametrize("mode", ["", "unknown"])
def test_invalid_mode_before_synthesis(tmp_path, fake_tts, mode):
    model, loads = fake_tts
    source = write_book(tmp_path, "Text.")
    out_dir = tmp_path / "studio"
    with pytest.raises(ValueError, match="Modus"):
        generate_audiobook(source, out_dir, mode=mode)
    assert not model.calls and not loads and not out_dir.exists()


def test_studio_resume_after_interrupted_synthesis(tmp_path, fake_tts):
    model, _ = fake_tts
    source = write_book(tmp_path, "# Book\n\n## A\n\nFirst.\n\n## B\n\nFailure.")
    out_dir = tmp_path / "studio"
    settings = {"mode": "studio", "language": "en", "author": "Ada"}
    model.fail_on = "Failure."
    with pytest.raises(RuntimeError, match="synthesis failed"):
        generate_audiobook(source, out_dir, **settings, resume=False)
    assert (out_dir / "01_a.wav").is_file()
    assert not (out_dir / "02_b.wav").exists()
    assert_clean(model, out_dir)

    model.fail_on = None
    model.calls.clear()
    paths = generate_audiobook(source, out_dir, **settings, resume=True)
    assert len(paths) == 2
    assert [text for text, _, _ in model.calls] == [
        "Failure.",
        "You listened to: Book, written by Ada",
    ]


def _write_motif(path, frequency=250):
    Sine(frequency).to_audio_segment(duration=150, volume=-8).export(path, format="wav")
    return path


def test_studio_music_changes_only_boundary_tracks_and_reuses_speech(
    tmp_path, fake_tts, capsys
):
    from md_to_audiobook.music import StudioMusic

    model, loads = fake_tts
    source = write_book(
        tmp_path, "# Book\n\n## A\n\nFirst.\n\n## B\n\nMiddle.\n\n## C\n\nLast."
    )
    music = _write_motif(tmp_path / "music.wav")
    out = tmp_path / "out"
    args = {"mode": "studio", "author": "Ada", "language": "en"}
    tracks = generate_audiobook(source, out, **args, resume=False)
    before = [p.read_bytes() for p in tracks]
    model.calls.clear()
    loads.clear()

    config = StudioMusic("file", music, 500)
    generate_audiobook(
        source, out, **args, resume=True, studio_music=config, dry_run=True
    )
    assert "0 Zeichen in 0 Chunks" in capsys.readouterr().out
    assert [p.read_bytes() for p in tracks] == before
    assert (
        generate_audiobook(source, out, **args, resume=True, studio_music=config)
        == tracks
    )
    assert not model.calls and not loads
    assert tracks[0].read_bytes() != before[0]
    assert tracks[1].read_bytes() == before[1]
    assert tracks[2].read_bytes() != before[2]
    first = AudioSegment.from_wav(tracks[0])
    last = AudioSegment.from_wav(tracks[2])
    assert first[1000:1100].rms > 0
    assert first.max_dBFS == pytest.approx(-3, abs=0.1)
    assert last[-100:-50].rms > 0
    with_music = [p.read_bytes() for p in tracks]

    # Same path, different bytes: rerender only first and last.
    _write_motif(music, frequency=350)
    generate_audiobook(source, out, **args, resume=True, studio_music=config)
    changed = [p.read_bytes() for p in tracks]
    assert changed[0] != with_music[0]
    assert changed[1] == with_music[1]
    assert changed[2] != with_music[2]
    assert not model.calls and not loads

    # Fade changes and disabling music also need no speech synthesis.
    generate_audiobook(
        source, out, **args, resume=True, studio_music=StudioMusic("file", music, 700)
    )
    duration = len(AudioSegment.from_wav(tracks[0]))
    assert duration == pytest.approx(len(first) + 200, abs=2)
    assert tracks[1].read_bytes() == before[1]
    generate_audiobook(source, out, **args, resume=True)
    assert [p.read_bytes() for p in tracks] == before
    assert not model.calls and not loads


def test_studio_music_collision_and_validation_before_synthesis(tmp_path, fake_tts):
    from md_to_audiobook.music import StudioMusic
    from md_to_audiobook.speech_cache import SPEECH_CACHE_NAME

    model, loads = fake_tts
    source = write_book(tmp_path, "# Book\n\nText.")
    out = tmp_path / "out"
    out.mkdir()
    invalid = tmp_path / "bad.wav"
    invalid.write_bytes(b"bad")
    args = {"mode": "studio", "resume": True}
    with pytest.raises(ValueError, match="Musikdatei"):
        generate_audiobook(
            source, out, **args, studio_music=StudioMusic("file", invalid)
        )
    colliding = _write_motif(out / "01_book.wav")
    content = colliding.read_bytes()
    with pytest.raises(ValueError, match="überschreiben"):
        generate_audiobook(
            source, out, **args, studio_music=StudioMusic("file", colliding)
        )
    assert colliding.read_bytes() == content
    cache = out / SPEECH_CACHE_NAME
    cache.mkdir()
    reserved = _write_motif(cache / "motif.wav")
    with pytest.raises(ValueError, match="reservierten"):
        generate_audiobook(
            source, out, **args, studio_music=StudioMusic("file", reserved)
        )
    assert not model.calls and not loads
    assert not (out / ".md2audio-manifest.json").exists()


def test_studio_corrupt_cache_rebuilds_missing_audio(tmp_path, fake_tts, capsys):
    from md_to_audiobook.direction import StudioPauses
    from md_to_audiobook.speech_cache import SPEECH_CACHE_NAME

    model, loads = fake_tts
    source = write_book(tmp_path, "# Book\n\nFirst.\n\nSecond.")
    out = tmp_path / "out"
    args = {"mode": "studio", "language": "en", "author": "Ada"}
    generate_audiobook(source, out, **args, resume=False)
    cache = out / SPEECH_CACHE_NAME
    files = list(cache.glob("*.wav"))
    assert len(files) == 4
    files[0].write_bytes(b"truncated")
    changed = StudioPauses(paragraph_ms=800)
    model.calls.clear()
    loads.clear()
    before = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    generate_audiobook(
        source, out, **args, resume=True, dry_run=True, studio_pauses=changed
    )
    assert "in 1 Chunks" in capsys.readouterr().out
    assert not model.calls and not loads
    after = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert after == before
    generate_audiobook(source, out, **args, resume=True, studio_pauses=changed)
    assert len(model.calls) == 1
    assert len(loads) == 1
    assert len(AudioSegment.from_wav(files[0])) > 0

    # A missing checksum is never trusted even if the WAV is readable.
    files[1].with_suffix(".sha256").unlink()
    model.calls.clear()
    generate_audiobook(source, out, **args, resume=True, studio_pauses=StudioPauses())
    assert len(model.calls) == 1


def test_studio_music_off_and_plain_ignore_music(tmp_path, fake_tts):
    from md_to_audiobook.music import StudioMusic

    source = write_book(tmp_path, "Text.")
    missing = tmp_path / "missing.wav"
    # No attempt to decode a disabled file or any file in the Plain mode.
    generate_audiobook(
        source, tmp_path / "plain", studio_music=StudioMusic("file", missing)
    )
    generate_audiobook(
        source,
        tmp_path / "studio",
        mode="studio",
        studio_music=StudioMusic("off", missing),
    )


def test_xtts_resume_reuses_successful_chunks_inside_interrupted_paragraph(
    tmp_path, fake_tts, capsys
):
    model, loads = fake_tts
    first, second = "a" * 64, "b" * 64
    source = write_book(tmp_path, f"# Book\n\n{first} {second} {first}")
    out = tmp_path / "out"
    kwargs = {"mode": "studio", "language": "en", "author": "Ada", "max_chars": 64}
    outro = "You listened to: Book, written by Ada"
    model.fail_on = second

    with pytest.raises(RuntimeError, match="synthesis failed"):
        generate_audiobook(source, out, **kwargs, resume=False)
    assert [text for text, _, _ in model.calls] == ["Book", first, second]
    assert not list(out.glob("*.wav"))

    model.calls.clear()
    loads.clear()
    model.fail_on = None
    before = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    generate_audiobook(source, out, **kwargs, resume=True, dry_run=True)
    assert f"{len(second) + len(outro)} Zeichen in 2 Chunks" in capsys.readouterr().out
    assert not model.calls and not loads
    assert before == {
        p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()
    }

    (path,) = generate_audiobook(source, out, **kwargs, resume=True)
    assert [text for text, _, _ in model.calls] == [second, outro]
    assert loads == ["auto"]
    assert_clean(model, out)

    # Reusing a chunk must not remove its second occurrence or its chunk pause.
    (reference,) = generate_audiobook(source, tmp_path / "reference", **kwargs)
    assert path.read_bytes() == reference.read_bytes()
