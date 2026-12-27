import subprocess
import sys
from pathlib import Path

import pytest
from pydub import AudioSegment

from md_to_audiobook import cli


@pytest.fixture
def inputs(tmp_path):
    source = tmp_path / "book.md"
    source.write_text("# Book\n\nHello.", encoding="utf-8")
    speaker = tmp_path / "speaker.wav"
    with speaker.open("wb") as file:
        AudioSegment.silent(duration=100).export(file, format="wav")
    return source, speaker


def test_cli_defaults_and_config_precedence(tmp_path, inputs, monkeypatch):
    source, speaker = inputs
    monkeypatch.chdir(tmp_path)
    assert cli.resolve_settings(["book.md", "--speaker", "speaker.wav"]) == (
        cli.DEFAULTS | {"input": Path("book.md"), "speaker": Path("speaker.wav")}
    )
    config = tmp_path / "config.toml"
    config.write_text(
        'input = "book.md"\nspeaker = "speaker.wav"\noutput = "configured"\n'
        'language = "en"\ndevice = "cpu"\nauthor = "TOML"\nresume = true\n',
        encoding="utf-8",
    )
    settings = cli.resolve_settings(
        ["--config", str(config), "--author", "CLI", "--no-resume", "-o", "cli"]
    )
    assert settings == {
        "input": source,
        "speaker": speaker,
        "output": Path("cli"),
        "format": "wav",
        "language": "en",
        "device": "cpu",
        "author": "CLI",
        "resume": False,
        "backend": "xtts",
        "dry_run": False,
    }
    settings = cli.resolve_settings(["--config", str(config)])
    assert settings["output"] == tmp_path / "configured"
    assert settings["resume"] is True
    assert settings["input"] == source
    assert settings["speaker"] == speaker


def test_cli_input_overrides_config(tmp_path, inputs, monkeypatch):
    source, speaker = inputs
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "config.toml"
    config.write_text(
        'input = "missing.md"\nspeaker = "speaker.wav"\n', encoding="utf-8"
    )
    settings = cli.resolve_settings([source.name, "--config", str(config)])
    assert settings["input"] == Path(source.name)
    assert settings["speaker"] == speaker


def test_missing_input_fails_before_pipeline(inputs, monkeypatch, capsys):
    _, speaker = inputs
    monkeypatch.setattr(
        cli, "generate_audiobook", lambda *a, **k: pytest.fail("synthesis")
    )
    assert cli.main(["--speaker", str(speaker)]) == 1
    error = capsys.readouterr().err
    assert "input: vorhandene Datei erforderlich" in error
    assert "==SUPPRESS==" not in error


@pytest.mark.parametrize(
    "config",
    [
        "resume = 1",
        'device = "gpu"',
        'language = "xx"',
        "unknown = true",
        'author = ""',
        'format = "flac"',
        "speaker = [1]",
        "[",
    ],
)
def test_invalid_config_fails_before_pipeline(
    tmp_path, inputs, monkeypatch, capsys, config
):
    source, speaker = inputs
    path = tmp_path / "invalid.toml"
    path.write_text(config, encoding="utf-8")
    monkeypatch.setattr(
        cli, "generate_audiobook", lambda *a, **k: pytest.fail("synthesis")
    )
    assert (
        cli.main([str(source), "--speaker", str(speaker), "--config", str(path)]) == 1
    )
    assert "Fehler:" in capsys.readouterr().err


def test_invalid_speaker_fails_before_pipeline(inputs, monkeypatch, capsys):
    source, speaker = inputs
    speaker.write_bytes(b"not audio")
    monkeypatch.setattr(
        cli, "generate_audiobook", lambda *a, **k: pytest.fail("synthesis")
    )
    assert cli.main([str(source), "--speaker", str(speaker)]) == 1
    assert "Sprecherreferenz" in capsys.readouterr().err


def test_cli_passes_settings_to_pipeline(inputs, monkeypatch, tmp_path):
    source, speaker = inputs
    calls = []
    monkeypatch.setattr(
        cli, "generate_audiobook", lambda *a, **k: calls.append((a, k)) or []
    )
    assert (
        cli.main(
            [
                str(source),
                "--speaker",
                str(speaker),
                "--language",
                "en",
                "--output",
                str(tmp_path / "out"),
                "--resume",
            ]
        )
        == 0
    )
    assert calls == [
        (
            (source, tmp_path / "out"),
            {
                "speaker_wav": speaker,
                "output_format": "wav",
                "language": "en",
                "author": cli.DEFAULT_AUTHOR,
                "device": "auto",
                "resume": True,
                "backend": "xtts",
                "voice": None,
                "endpoint": None,
                "dry_run": False,
            },
        )
    ]


def test_help_without_model(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "md_to_audiobook.cli", "--help"],
        cwd=tmp_path,
        capture_output=True,
        check=True,
        text=True,
    )
    for option in (
        "--speaker",
        "--output",
        "--format",
        "--language",
        "--device",
        "--author",
        "--config",
        "--resume",
    ):
        assert option in result.stdout


def test_missing_ffmpeg_fails_before_pipeline(inputs, monkeypatch, capsys):
    source, speaker = inputs
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    monkeypatch.setattr(
        cli, "generate_audiobook", lambda *a, **k: pytest.fail("synthesis")
    )
    assert cli.main([str(source), "--speaker", str(speaker), "--format", "mp3"]) == 1
    assert "FFmpeg" in capsys.readouterr().err


def test_output_file_fails_before_pipeline(inputs, monkeypatch, capsys):
    source, speaker = inputs
    monkeypatch.setattr(
        cli, "generate_audiobook", lambda *a, **k: pytest.fail("synthesis")
    )
    assert cli.main([str(source), "--speaker", str(speaker), "-o", str(source)]) == 1
    assert "Ausgabeziel" in capsys.readouterr().err


def test_google_dry_run_does_not_import_sdk_or_write(tmp_path, monkeypatch, capsys):
    import builtins

    source = tmp_path / "source.md"
    source.write_text("Test.", encoding="utf-8")
    out = tmp_path / "not-created"
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "google" or name.startswith("google."):
            pytest.fail("Google SDK must not be imported by dry-run")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    assert (
        cli.main([str(source), "--backend", "google", "--dry-run", "-o", str(out)]) == 0
    )
    assert "5 Zeichen" in capsys.readouterr().out
    assert not out.exists()


def test_backend_cli_overrides_toml(tmp_path):
    source = tmp_path / "source.md"
    source.write_text("Test.", encoding="utf-8")
    config = tmp_path / "config.toml"
    config.write_text('input = "source.md"\nbackend = "xtts"\n', encoding="utf-8")
    settings = cli.resolve_settings(["--config", str(config), "--backend", "google"])
    assert settings["backend"] == "google"
    assert settings["language"] == "de-DE"
    assert settings["voice"] == "de-DE-Chirp3-HD-Orus"
