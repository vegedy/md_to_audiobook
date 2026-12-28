import subprocess
import sys
from pathlib import Path

import pytest
from pydub import AudioSegment

from md_to_audiobook import cli
from md_to_audiobook.direction import StudioPauses
from md_to_audiobook.music import StudioMusic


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
        "mode": "plain",
        "studio": StudioPauses(),
        "studio_music": StudioMusic(),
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
        'mode = "unknown"',
        'studio = "studio"',
        "[studio]\nunknown = 1",
        '[studio]\nmusic = "unknown"',
        '[studio]\nmusic = "file"',
        '[studio]\nmusic_file = ""',
        "[studio]\nfade_out_ms = true",
        "[studio]\nfade_out_ms = 0",
        "[studio]\nfade_out_ms = -1",
        'music = "off"',
        "[studio]\npauses = 1",
        "[studio.pauses]\nparagraph_ms = true",
        "[studio.pauses]\nparagraph_ms = -1",
        "[studio.pauses]\nparagraph_ms = 1.5",
        '[studio.pauses]\nparagraph_ms = "600"',
        "[studio.pauses]\nunknown = 10",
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
                "monthly_character_limit": None,
                "dry_run": False,
                "mode": "plain",
                "studio_pauses": StudioPauses(),
                "studio_music": StudioMusic(),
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
        "--mode",
        "--music",
        "--music-file",
        "--fade-out-ms",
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

    from md_to_audiobook.usage import UsageLedger

    UsageLedger().initialize()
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


def test_studio_config_defaults_and_cli_override(tmp_path, inputs, monkeypatch):
    source, speaker = inputs
    config = tmp_path / "studio.toml"
    config.write_text(
        'input = "book.md"\nspeaker = "speaker.wav"\nmode = "studio"\n'
        "[studio.pauses]\nparagraph_ms = 0\nchapter_heading_ms = 1800\n",
        encoding="utf-8",
    )
    args = ["--config", str(config)]
    settings = cli.resolve_settings(args)
    assert settings["input"] == source
    assert settings["speaker"] == speaker
    assert settings["mode"] == "studio"
    assert settings["studio"] == StudioPauses(paragraph_ms=0, chapter_heading_ms=1800)
    assert cli.resolve_settings([*args, "--mode", "plain"])["mode"] == "plain"
    calls = []
    monkeypatch.setattr(
        cli, "generate_audiobook", lambda *a, **k: calls.append(k) or []
    )
    assert cli.main(args) == 0
    assert calls[0]["mode"] == "studio"
    assert calls[0]["studio_pauses"] == settings["studio"]
    assert (
        cli.resolve_settings(
            [str(source), "--speaker", str(speaker), "--mode", "studio"]
        )["studio"]
        == StudioPauses()
    )


def test_invalid_nested_studio_config_even_when_plain_is_selected(tmp_path, inputs):
    source, speaker = inputs
    config = tmp_path / "studio.toml"
    config.write_text(
        'mode = "studio"\n[studio.pauses]\nlist_item_ms = -5', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="list_item_ms"):
        cli.resolve_settings(
            [
                str(source),
                "--speaker",
                str(speaker),
                "--config",
                str(config),
                "--mode",
                "plain",
            ]
        )


def test_studio_music_cli_and_toml_precedence(tmp_path, inputs, monkeypatch):
    config = tmp_path / "studio.toml"
    config.write_text(
        'input = "book.md"\nspeaker = "speaker.wav"\nmode = "studio"\n'
        '[studio]\nmusic = "file"\nmusic_file = "motif.wav"\nfade_out_ms = 900\n'
        "[studio.pauses]\nparagraph_ms = 123\n",
        encoding="utf-8",
    )
    args = ["--config", str(config)]
    settings = cli.resolve_settings(args)
    assert settings["studio_music"] == StudioMusic("file", tmp_path / "motif.wav", 900)
    assert settings["studio"] == StudioPauses(paragraph_ms=123)
    monkeypatch.chdir(tmp_path)
    settings = cli.resolve_settings(
        [*args, "--music-file", "other.mp3", "--fade-out-ms", "500"]
    )
    assert settings["studio_music"] == StudioMusic("file", Path("other.mp3"), 500)
    settings = cli.resolve_settings([*args, "--music", "off"])
    assert settings["studio_music"].mode == "off"
    assert settings["studio_music"].file == tmp_path / "motif.wav"
    calls = []
    monkeypatch.setattr(
        cli, "generate_audiobook", lambda *a, **k: calls.append(k) or []
    )
    assert cli.main(args) == 0
    assert calls[0]["studio_music"] == StudioMusic("file", tmp_path / "motif.wav", 900)


def test_auto_music_configuration_and_cli_precedence(tmp_path, inputs):
    source, speaker = inputs
    config = tmp_path / "auto.toml"
    config.write_text(
        f'input = "{source.name}"\nspeaker = "{speaker.name}"\nmode = "studio"\n'
        '[studio]\nmusic = "auto"\nmusic_backend = "google"\n'
        'music_device = "cuda"\nmusic_style = "piano"\n'
        '[studio.google]\nproject = "test-project"\n',
        encoding="utf-8",
    )
    args = ["--config", str(config)]
    settings = cli.resolve_settings(args)
    assert settings["studio_music"] == StudioMusic(
        "auto",
        backend="google",
        device="cuda",
        style="piano",
        google_project="test-project",
    )
    settings = cli.resolve_settings(
        [
            *args,
            "--music-backend",
            "local",
            "--music-device",
            "cpu",
            "--music-style",
            "ambient",
            "--music-google-project",
            "other-project",
        ]
    )
    assert settings["studio_music"] == StudioMusic(
        "auto",
        backend="local",
        device="cpu",
        style="ambient",
        google_project="other-project",
    )


@pytest.mark.parametrize(
    "config",
    [
        '[studio]\nmusic_backend = "other"',
        '[studio]\nmusic_device = "gpu"',
        '[studio]\nmusic_style = ""',
        "[studio]\nmusic_style = 12",
        '[studio]\ngoogle = "project"',
        '[studio.google]\nunknown = "x"',
        '[studio.google]\nproject = "a/b"',
    ],
)
def test_invalid_auto_music_configuration(tmp_path, config):
    path = tmp_path / "config.toml"
    path.write_text(config, encoding="utf-8")
    with pytest.raises((TypeError, ValueError)):
        cli.read_config(path)


@pytest.mark.parametrize("value", ["-1", "true", "1.5", '"100"'])
def test_invalid_monthly_limit_in_toml(tmp_path, value):
    config = tmp_path / "config.toml"
    config.write_text(f"monthly_character_limit = {value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Ganzzahl"):
        cli.read_config(config)


def test_monthly_limit_toml_and_cli_precedence(tmp_path):
    source = tmp_path / "source.md"
    source.write_text("Test.", encoding="utf-8")
    config = tmp_path / "config.toml"
    config.write_text(
        'input = "source.md"\nbackend = "google"\nmonthly_character_limit = 42\n',
        encoding="utf-8",
    )
    args = ["--config", str(config)]
    assert cli.resolve_settings(args)["monthly_character_limit"] == 42
    assert (
        cli.resolve_settings([*args, "--monthly-character-limit", "0"])[
            "monthly_character_limit"
        ]
        == 0
    )
    assert (
        cli.resolve_settings([str(source), "--backend", "google"])[
            "monthly_character_limit"
        ]
        == 950_000
    )
    with pytest.raises(ValueError, match="Ganzzahl"):
        cli.resolve_settings([*args, "--monthly-character-limit", "-1"])


def test_monthly_limit_rejected_for_xtts(inputs):
    source, speaker = inputs
    with pytest.raises(ValueError, match="nur für Google"):
        cli.resolve_settings(
            [str(source), "--speaker", str(speaker), "--monthly-character-limit", "10"]
        )


def test_configure_usage_and_dry_run_of_missing_database(tmp_path, usage_path, capsys):
    from md_to_audiobook.usage import UsageLedger, voice_quota

    source = tmp_path / "source.md"
    source.write_text("Test.", encoding="utf-8")
    args = [str(source), "--backend", "google", "--dry-run"]
    assert cli.main(args) == 1
    assert "Restkontingent: unbekannt" in capsys.readouterr().err
    assert not usage_path.parent.exists()
    assert cli.main(["--configure-usage", "--dry-run"]) == 1
    assert not usage_path.parent.exists()
    assert cli.main(["--configure-usage", "--monthly-character-limit", "100"]) == 1
    assert not usage_path.parent.exists()
    assert cli.main(["--configure-usage"]) == 0
    assert usage_path.is_file()
    sku, default = voice_quota("de-DE-Chirp3-HD-Orus", None)
    ledger = UsageLedger()
    ledger.reserve(sku, default, 25)
    assert cli.main(["--configure-usage", "--monthly-character-limit", "100"]) == 0
    assert ledger.check(sku, 100, 0).used == 25
    assert cli.main([*args, "--monthly-character-limit", "100"]) == 0
