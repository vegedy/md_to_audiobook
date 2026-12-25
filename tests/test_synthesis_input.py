from pathlib import Path

from pydub import AudioSegment

from md_to_audiobook import md_to_wav


def test_pipeline_uses_parsed_chapters_and_bounded_normalized_chunks(
    tmp_path, monkeypatch
):
    calls = []

    class FakeTTS:
        def tts_to_file(self, *, text, file_path, **kwargs):
            calls.append(text)
            AudioSegment.silent(duration=10).export(file_path, format="wav")

    monkeypatch.setattr(md_to_wav, "get_tts", lambda: FakeTTS())
    monkeypatch.setattr(md_to_wav.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(md_to_wav, "MAX_CHARS", 25)

    source = tmp_path / "book.md"
    source.write_text(
        "# Das Buch\n\nEine Einleitung.\n\n"
        "## Leer\n\n```\nNicht lesen\n```\n\n"
        "## Kapitel\n\nDr. Müller nutzt [einen Link](https://example.org)[^1]. "
        + "x" * 80
        + "\n\n## Leer\n\n[^2]\n",
        encoding="utf-8",
    )
    paths = md_to_wav.synthesize_chapters(source, tmp_path / "audio")

    assert [path.name for path in paths] == ["01_einleitung.wav", "02_kapitel.wav"]
    assert all(isinstance(path, Path) and path.is_file() for path in paths)
    assert all(0 < len(chunk) <= 25 for chunk in calls)
    combined = " ".join(calls)
    assert "Eine Einleitung." in combined
    assert "Doktor Müller nutzt" in combined
    assert "einen Link." in combined
    assert sum(len(chunk) for chunk in calls if set(chunk) == {"x"}) == 80
    assert "Nicht lesen" not in combined
    assert "https://" not in combined
    assert "[^" not in combined


def test_empty_book_does_not_initialize_tts(tmp_path, monkeypatch):
    def fail():
        raise AssertionError("TTS should not load for an empty book")

    monkeypatch.setattr(md_to_wav, "get_tts", fail)
    source = tmp_path / "empty.md"
    source.write_text("# Titel\n\n## Leeres Kapitel", encoding="utf-8")
    assert md_to_wav.synthesize_chapters(source, tmp_path / "audio") == []
