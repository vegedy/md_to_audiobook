"""Cloud backend tests; the official SDK is used with a mocked client only."""

from io import BytesIO
from unittest.mock import Mock

import pytest
from pydub import AudioSegment
from pydub.generators import Sine

from md_to_audiobook import cli, google, synthesis
from md_to_audiobook.manifest import MANIFEST_NAME
from md_to_audiobook.pipeline import generate_audiobook

# Base installation remains sufficient for the existing XTTS and parsing tests.
texttospeech = pytest.importorskip("google.cloud.texttospeech")
api_errors = pytest.importorskip("google.api_core.exceptions")
auth_errors = pytest.importorskip("google.auth.exceptions")


@pytest.fixture
def cloud(monkeypatch):
    with BytesIO() as wav:
        Sine(440).to_audio_segment(duration=10).export(wav, format="wav")
        response = texttospeech.SynthesizeSpeechResponse(audio_content=wav.getvalue())
    client = Mock()
    client.synthesize_speech.return_value = response
    factory = Mock(return_value=client)
    monkeypatch.setattr(texttospeech, "TextToSpeechClient", factory)
    monkeypatch.setattr(google.time, "sleep", Mock())
    return factory, client, response


def texts(client):
    return [
        c.kwargs["request"]["input"]["text"]
        for c in client.synthesize_speech.call_args_list
    ]


@pytest.mark.parametrize(
    "text", ["ä" * 2501, "😊" * 1251, "abc " * 2000, "αβγ " * 3000]
)
def test_utf8_chunks_are_bounded_and_lossless(text):
    chunks = google.google_chunks(text, language="de-DE")
    assert len(chunks) > 1
    assert all(0 < len(chunk.encode("utf-8")) <= 5000 for chunk in chunks)
    assert "".join("".join(chunks).split()) == "".join(text.split())


def test_prefer_paragraph_and_sentence_boundaries():
    assert google.google_chunks(
        "Dr. Müller. Noch ein Satz.\n\nAbsatz.", language="de-DE"
    ) == [
        "Doktor Müller. Noch ein Satz.",
        "Absatz.",
    ]
    first = ("a" * 4990) + "."
    assert google.google_chunks(first + " Zweiter Satz.", language="de-DE") == [
        first,
        "Zweiter Satz.",
    ]


def test_google_synthesis_request_and_lazy_client(cloud):
    factory, client, _ = cloud
    backend = google.GoogleSynthesizer(endpoint=google.EU_ENDPOINT)
    assert len(backend.synthesize(" ")) == 0
    factory.assert_not_called()
    audio = backend.synthesize("Anfang.\n\nEnde.")
    assert len(audio) == pytest.approx(220, abs=2)
    assert texts(client) == ["Anfang.", "Ende."]
    factory.assert_called_once_with(client_options={"api_endpoint": google.EU_ENDPOINT})
    call = client.synthesize_speech.call_args.kwargs
    # Validate that the dictionary is accepted by the actual protobuf request.
    request = texttospeech.SynthesizeSpeechRequest(call["request"])
    assert request.voice.language_code == "de-DE"
    assert request.voice.name == "de-DE-Chirp3-HD-Orus"
    assert request.audio_config.audio_encoding == texttospeech.AudioEncoding.LINEAR16
    assert call["retry"] is None
    assert call["timeout"] == 60


def test_google_cli_toml_precedence(tmp_path):
    source = tmp_path / "book.md"
    source.write_text("Test.", encoding="utf-8")
    config = tmp_path / "google.toml"
    config.write_text(
        'input = "book.md"\nbackend = "google"\nlanguage = "en-US"\n'
        'voice = "en-US-Neural2-A"\nendpoint = "eu-texttospeech.googleapis.com"\n'
        "resume = true\ndry_run = true\n",
        encoding="utf-8",
    )
    settings = cli.resolve_settings(
        [
            "--config",
            str(config),
            "--language",
            "de-DE",
            "--voice",
            "de-DE-Wavenet-H",
            "--endpoint",
            "texttospeech.googleapis.com",
            "--no-resume",
            "--no-dry-run",
        ]
    )
    assert settings["input"] == source
    assert settings["backend"] == "google"
    assert settings["language"] == "de-DE"
    assert settings["voice"] == "de-DE-Wavenet-H"
    assert settings["endpoint"] == google.DEFAULT_ENDPOINT
    assert settings["resume"] is False
    assert settings["dry_run"] is False
    assert "speaker" not in settings
    assert cli.resolve_settings(["--config", str(config)])["dry_run"] is True


@pytest.mark.parametrize(
    "args",
    [
        ["--voice", "en-US-Neural2-A"],
        ["--voice", "de-DE-Unknown-A"],
        ["--language", "xx"],
        ["--endpoint", "https://example.com"],
        ["--speaker", "unused.wav"],
        ["--device", "auto"],
    ],
)
def test_invalid_google_config_fails_before_client(args, tmp_path, cloud, capsys):
    factory, _, _ = cloud
    source = tmp_path / "book.md"
    source.write_text("Text.", encoding="utf-8")
    assert cli.main([str(source), "--backend", "google", *args]) == 1
    assert "Fehler" in capsys.readouterr().err
    factory.assert_not_called()


@pytest.mark.parametrize(
    ("family", "price"), [("Chirp3-HD-Orus", 30), ("Wavenet-H", 4), ("Neural2-H", 16)]
)
def test_dry_run_counts_normalized_text_and_no_api(
    tmp_path, cloud, capsys, family, price
):
    factory, client, _ = cloud
    source = tmp_path / "book.md"
    source.write_text("Dr. Müller.", encoding="utf-8")
    out = tmp_path / "audio"
    args = [
        str(source),
        "--backend",
        "google",
        "--voice",
        f"de-DE-{family}",
        "-o",
        str(out),
    ]
    assert cli.main([*args, "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "14 Zeichen" in printed  # Doktor Müller.
    assert f"{14 * price / 1_000_000:.6f} USD" in printed
    assert "Freikontingente" in printed
    factory.assert_not_called()
    assert not out.exists()
    assert cli.main(args) == 0
    assert texts(client) == ["Doktor Müller."]


def test_resume_preserves_verified_chapters_and_dry_run_is_read_only(
    tmp_path, cloud, capsys
):
    factory, client, response = cloud
    source = tmp_path / "book.md"
    source.write_text("## A\n\nErster.\n\n## B\n\nZweiter.", encoding="utf-8")
    out = tmp_path / "audio"
    client.synthesize_speech.side_effect = [
        response,
        api_errors.InvalidArgument("private text"),
    ]
    with pytest.raises(RuntimeError, match="ungültige Anfrage"):
        generate_audiobook(source, out, backend="google", resume=False)
    assert (out / "01_a.wav").is_file()
    assert not (out / "02_b.wav").exists()
    manifest = out / MANIFEST_NAME
    before = manifest.read_bytes()
    client.synthesize_speech.reset_mock(side_effect=True)
    factory.reset_mock()
    generate_audiobook(source, out, backend="google", resume=True, dry_run=True)
    assert "8 Zeichen" in capsys.readouterr().out
    factory.assert_not_called()
    assert manifest.read_bytes() == before
    paths = generate_audiobook(source, out, backend="google", resume=True)
    assert texts(client) == ["Zweiter."]
    assert len(paths) == 2

    factory.reset_mock()
    client.synthesize_speech.reset_mock()
    assert generate_audiobook(source, out, backend="google", resume=True) == paths
    factory.assert_not_called()
    generate_audiobook(source, out, backend="google", resume=True, dry_run=True)
    assert "0 Zeichen" in capsys.readouterr().out
    factory.assert_not_called()

    paths[0].write_bytes(b"partial")
    generate_audiobook(source, out, backend="google", resume=True)
    assert texts(client) == ["Erster."]


@pytest.mark.parametrize(
    "changed",
    [
        {"endpoint": google.EU_ENDPOINT},
        {"output_format": "mp3"},
        {"endpoint": google.EU_ENDPOINT, "output_format": "mp3"},
    ],
)
def test_dry_run_resume_respects_endpoint_and_format(tmp_path, cloud, capsys, changed):
    factory, client, _ = cloud
    source = tmp_path / "book.md"
    source.write_text("Text.", encoding="utf-8")
    out = tmp_path / "audio"
    generate_audiobook(source, out, backend="google", resume=False)
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    factory.reset_mock()
    client.synthesize_speech.reset_mock()

    generate_audiobook(source, out, backend="google", resume=True, dry_run=True)
    assert "0 Zeichen" in capsys.readouterr().out

    generate_audiobook(
        source, out, backend="google", resume=True, dry_run=True, **changed
    )
    assert "5 Zeichen" in capsys.readouterr().out
    factory.assert_not_called()
    client.synthesize_speech.assert_not_called()
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before


@pytest.mark.parametrize(
    "changed",
    [
        {"voice": "de-DE-Neural2-H"},
        {"language": "en-US"},
        {"endpoint": google.EU_ENDPOINT},
    ],
)
def test_resume_invalidates_google_settings(tmp_path, cloud, changed):
    _, client, _ = cloud
    source = tmp_path / "book.md"
    source.write_text("Text.", encoding="utf-8")
    out = tmp_path / "audio"
    generate_audiobook(source, out, backend="google", resume=False)
    client.synthesize_speech.reset_mock()
    generate_audiobook(source, out, backend="google", resume=True, **changed)
    assert texts(client) == ["Text."]


def test_resume_invalidates_switch_from_xtts(tmp_path, cloud, monkeypatch):
    _, client, _ = cloud
    source = tmp_path / "book.md"
    source.write_text("Text.", encoding="utf-8")
    out = tmp_path / "audio"
    monkeypatch.setattr(
        synthesis.Synthesizer, "synthesize", lambda *a: AudioSegment.silent(duration=10)
    )
    generate_audiobook(source, out, resume=False)
    generate_audiobook(source, out, backend="google", resume=True)
    assert texts(client) == ["Text."]


@pytest.mark.parametrize(
    ("error", "message", "attempts"),
    [
        (api_errors.ServiceUnavailable, "API-Anfrage", 3),
        (api_errors.DeadlineExceeded, "API-Anfrage", 3),
        (api_errors.ResourceExhausted, "Kontingent", 1),
        (api_errors.InvalidArgument, "ungültige Anfrage", 1),
        (api_errors.PermissionDenied, "Zugriff verweigert", 1),
        (api_errors.Unauthenticated, "Authentifizierung", 1),
    ],
)
def test_errors_are_bounded_and_sanitized(cloud, error, message, attempts):
    _, client, _ = cloud
    client.synthesize_speech.side_effect = error("credential-or-private-text")
    with pytest.raises(RuntimeError, match=message) as exc:
        google.GoogleSynthesizer().synthesize("Text.")
    assert "credential-or-private-text" not in str(exc.value)
    assert len(texts(client)) == attempts


def test_retry_recovers_from_transient_error(cloud):
    _, client, response = cloud
    client.synthesize_speech.side_effect = [
        api_errors.ServiceUnavailable("retry"),
        response,
    ]
    assert len(google.GoogleSynthesizer().synthesize("Text.")) > 0
    assert texts(client) == ["Text.", "Text."]


def test_missing_adc_is_actionable(cloud):
    factory, client, _ = cloud
    factory.side_effect = auth_errors.DefaultCredentialsError("private path")
    with pytest.raises(RuntimeError, match="ADC einrichten") as exc:
        google.GoogleSynthesizer().synthesize("Text.")
    assert "private path" not in str(exc.value)
    client.synthesize_speech.assert_not_called()


def test_studio_google_dry_run_counts_all_speech_and_resume(tmp_path, cloud, capsys):
    factory, client, _ = cloud
    source = tmp_path / "book.md"
    source.write_text(
        "# Book\n\nPreamble.\n\n## Basics\n\nDr. Ada.\n\n### Detail\n\n- One\n- Two",
        encoding="utf-8",
    )
    out = tmp_path / "studio"
    settings = {
        "backend": "google",
        "language": "en-US",
        "mode": "studio",
        "author": "Ada",
    }
    planned = generate_audiobook(source, out, **settings, dry_run=True, resume=True)
    printed = capsys.readouterr().out
    factory.assert_not_called()
    assert not out.exists()
    assert generate_audiobook(source, out, **settings, resume=False) == planned
    expected = [
        "Book",
        "Introduction",
        "Preamble.",
        "Chapter 1: Basics",
        "Dr. Ada.",
        "Detail",
        "One",
        "Two",
        "You listened to: Book, written by Ada",
    ]
    assert texts(client) == expected
    assert f"{sum(map(len, expected))} Zeichen in {len(expected)} Chunks" in printed
    # Two independent tracks; only their exact semantic pauses, no extra 200 ms
    # between separate synthesize calls.
    assert len(AudioSegment.from_wav(planned[0])) == pytest.approx(6230, abs=2)
    assert len(AudioSegment.from_wav(planned[1])) == pytest.approx(6560, abs=2)
    factory.reset_mock()
    client.synthesize_speech.reset_mock()
    before = (out / MANIFEST_NAME).read_bytes()
    generate_audiobook(source, out, **settings, resume=True, dry_run=True)
    assert "0 Zeichen" in capsys.readouterr().out
    assert generate_audiobook(source, out, **settings, resume=True) == planned
    factory.assert_not_called()
    assert (out / MANIFEST_NAME).read_bytes() == before


def test_studio_music_dry_run_counts_uncached_speech(tmp_path, cloud, capsys):
    from md_to_audiobook.music import StudioMusic

    factory, client, _ = cloud
    source = tmp_path / "book.md"
    source.write_text("# Book\n\nFirst.\n\nFirst.", encoding="utf-8")
    music = tmp_path / "motif.wav"
    Sine(250).to_audio_segment(duration=150).export(music, format="wav")
    out = tmp_path / "studio"
    settings = {
        "backend": "google",
        "language": "en-US",
        "mode": "studio",
        "author": "Ada",
        "studio_music": StudioMusic("file", music, 500),
        "resume": True,
    }
    generate_audiobook(source, out, **settings, dry_run=True)
    expected = ["Book", "First.", "You listened to: Book, written by Ada"]
    assert f"{sum(map(len, expected))} Zeichen in 3 Chunks" in capsys.readouterr().out
    factory.assert_not_called()
    assert not out.exists()
    generate_audiobook(source, out, **settings)
    assert texts(client) == expected

    client.synthesize_speech.reset_mock()
    factory.reset_mock()
    source.write_text("# Book\n\nFirst.\n\nChanged.", encoding="utf-8")
    generate_audiobook(source, out, **settings, dry_run=True)
    assert "8 Zeichen in 1 Chunks" in capsys.readouterr().out
    factory.assert_not_called()
    generate_audiobook(source, out, **settings)
    assert texts(client) == ["Changed."]


def test_studio_fresh_run_reuses_only_new_speech_segments(tmp_path, cloud, capsys):
    factory, client, _ = cloud
    source = tmp_path / "book.md"
    source.write_text("# Book\n\nFirst.\n\nFirst.", encoding="utf-8")
    out = tmp_path / "studio"
    settings = {
        "backend": "google",
        "language": "en-US",
        "mode": "studio",
        "author": "Ada",
        "resume": False,
    }
    expected = ["Book", "First.", "You listened to: Book, written by Ada"]
    for _ in range(2):
        client.synthesize_speech.reset_mock()
        factory.reset_mock()
        generate_audiobook(source, out, **settings, dry_run=True)
        assert (
            f"{sum(map(len, expected))} Zeichen in 3 Chunks" in capsys.readouterr().out
        )
        factory.assert_not_called()
        generate_audiobook(source, out, **settings)
        assert texts(client) == expected


def test_google_resume_reuses_successful_requests_inside_failed_paragraph(
    tmp_path, cloud, capsys
):
    factory, client, response = cloud
    first, second = "a" * 5000, "b" * 5000
    source = tmp_path / "book.md"
    source.write_text(f"# Book\n\n{first} {second} {first}", encoding="utf-8")
    out = tmp_path / "studio"
    settings = {
        "backend": "google",
        "language": "en-US",
        "mode": "studio",
        "author": "Ada",
    }
    outro = "You listened to: Book, written by Ada"
    client.synthesize_speech.side_effect = [
        response,
        response,
        api_errors.InvalidArgument("failed request"),
    ]

    with pytest.raises(RuntimeError, match="ungültige Anfrage"):
        generate_audiobook(source, out, **settings, resume=False)
    assert texts(client) == ["Book", first, second]

    client.synthesize_speech.side_effect = None
    client.synthesize_speech.reset_mock()
    factory.reset_mock()
    before = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    generate_audiobook(source, out, **settings, resume=True, dry_run=True)
    assert f"{len(second) + len(outro)} Zeichen in 2 Chunks" in capsys.readouterr().out
    factory.assert_not_called()
    client.synthesize_speech.assert_not_called()
    assert before == {
        p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()
    }

    (path,) = generate_audiobook(source, out, **settings, resume=True)
    assert texts(client) == [second, outro]
    (reference,) = generate_audiobook(source, tmp_path / "reference", **settings)
    assert path.read_bytes() == reference.read_bytes()


def test_google_preflight_initializes_client_without_synthesis(cloud):
    factory, client, _ = cloud
    backend = google.GoogleSynthesizer()
    backend.preflight()
    client.synthesize_speech.assert_not_called()
    backend.synthesize("Text.")
    factory.assert_called_once()
    client.synthesize_speech.assert_called_once()


def test_google_preflight_reports_missing_credentials(cloud):
    factory, client, _ = cloud
    factory.side_effect = auth_errors.DefaultCredentialsError("private details")
    with pytest.raises(RuntimeError, match="Google-Authentifizierung") as exc:
        google.GoogleSynthesizer().preflight()
    assert "private details" not in str(exc.value)
    client.synthesize_speech.assert_not_called()
