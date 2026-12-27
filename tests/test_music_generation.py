"""Automatic instrumental music: deterministic requests, adapters and cache."""

import base64
import hashlib
import subprocess
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import pytest
from pydub import AudioSegment
from pydub.generators import Sine

from md_to_audiobook import music_local, pipeline
from md_to_audiobook.markdown import parse_structured_markdown
from md_to_audiobook.music import StudioMusic, music_request, music_style
from md_to_audiobook.music_cache import MUSIC_CACHE_NAME, MusicCache
from md_to_audiobook.music_google import LyriaBackend
from md_to_audiobook.music_local import StableAudioBackend


def _wav(frequency=260):
    with BytesIO() as file:
        Sine(frequency).to_audio_segment(duration=500, volume=-12).export(
            file, format="wav"
        )
        return file.getvalue()


def _request(**kwargs):
    book = parse_structured_markdown(
        "# Deep Learning\n\n## SECRET_HEADING\n\nSECRET_BODY"
    )
    return music_request(book, book.title, StudioMusic(mode="auto", **kwargs))


@pytest.mark.parametrize(
    ("title", "headings", "style"),
    [
        ("Deep Learning", (), "electronic ambient"),
        ("Grundlagen der Physik", (), "atmospheric instrumental"),
        ("Einführung in die Philosophie", (), "minimalist piano"),
        ("Geschichte Europas", (), "cinematic chamber orchestra"),
        (
            "Lehrbuch",
            ("Maschinelles Lernen", "Algorithmen und Daten"),
            "electronic ambient",
        ),
        ("Ein Buch", (), "neutral ambient"),
    ],
)
def test_style_from_local_metadata(title, headings, style):
    assert style in music_style(title, headings)


def test_request_is_deterministic_private_and_versioned(monkeypatch):
    req = _request()
    assert req == _request()
    assert req.key == _request().key
    assert req.device == "cpu"
    assert req.duration_seconds == 30
    assert 0 <= req.seed <= 2**31 - 1
    assert "Deep Learning" not in req.prompt
    assert "SECRET_HEADING" not in req.prompt
    assert "SECRET_BODY" not in req.prompt
    assert "instrumental" in req.prompt
    assert "electronic ambient" in req.prompt
    assert _request(style="calm piano").key != req.key
    assert "calm piano" in _request(style="calm piano").prompt
    assert "electronic ambient" not in _request(style="calm piano").prompt
    assert _request(device="cuda").key != req.key
    assert _request(device="cpu", fade_out_ms=1500).key == req.key
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "example-project")
    google = _request(backend="google")
    assert google.google_project == "example-project"
    assert google.model == "lyria-002"
    assert google.key != req.key
    assert google.key == _request(backend="google", device="cuda").key
    assert _request(backend="google", google_project="other-project").key != google.key
    # Changing prose alone never triggers a new motif; metadata changes do.
    other = parse_structured_markdown(
        "# Deep Learning\n\n## SECRET_HEADING\n\nDifferent body."
    )
    changed = parse_structured_markdown("# Deep Learning\n\n## Changed\n\nText.")
    assert music_request(other, other.title, StudioMusic("auto")).key == req.key
    assert music_request(changed, changed.title, StudioMusic("auto")).key != req.key
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT")
    with pytest.raises(ValueError, match="Google-Musik benötigt"):
        _request(backend="google")


def test_local_cli_arguments_and_cleanup(monkeypatch):
    monkeypatch.setattr(music_local.shutil, "which", lambda name: "/stable-audio")
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert kwargs["check"]
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert kwargs["env"]["HF_HUB_DISABLE_TELEMETRY"] == "1"
        Path(command[command.index("--output") + 1]).write_bytes(_wav())

    monkeypatch.setattr(music_local.subprocess, "run", run)
    req = _request(device="cuda")
    assert StableAudioBackend().generate(req) == _wav()
    command = calls[0]
    assert command[:5] == [
        "/stable-audio",
        "--model",
        "small-music",
        "--device",
        "cuda",
    ]
    assert command[command.index("--prompt") + 1] == req.prompt
    assert command[command.index("--seed") + 1] == str(req.seed)
    assert command[command.index("--duration") + 1] == "30"
    assert not Path(command[command.index("--output") + 1]).parent.exists()
    assert "--no-half" not in command
    StableAudioBackend().generate(_request())
    assert "--no-half" in calls[-1]


def test_local_errors_without_cloud_fallback(monkeypatch):
    monkeypatch.setattr(music_local.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="stable-audio.*--music off"):
        StableAudioBackend().generate(_request())
    monkeypatch.setattr(music_local.shutil, "which", lambda _: "stable-audio")

    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0])

    monkeypatch.setattr(music_local.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="--music-device cpu"):
        StableAudioBackend().generate(_request())


@pytest.fixture
def cloud(monkeypatch):
    import google.auth
    import google.auth.transport.requests

    class Response:
        def __init__(self):
            self.status_code = 200
            self.payload = {
                "predictions": [
                    {
                        "mimeType": "audio/wav",
                        "audioContent": base64.b64encode(_wav()).decode(),
                    }
                ]
            }

        def json(self):
            return self.payload

    response = Response()
    credentials = object()
    calls = []

    class Session:
        def __init__(self, value, **kwargs):
            assert value is credentials
            assert kwargs == {"max_refresh_attempts": 0}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def post(self, url, **kwargs):
            calls.append((url, kwargs))
            return response

    def adc(**kwargs):
        assert kwargs["scopes"] == ["https://www.googleapis.com/auth/cloud-platform"]
        assert kwargs["quota_project_id"] == "my-project"
        return credentials, "different-project"

    monkeypatch.setattr(google.auth, "default", adc)
    monkeypatch.setattr(google.auth.transport.requests, "AuthorizedSession", Session)
    return response, calls


def test_google_single_request_adc_and_payload(cloud):
    _, calls = cloud
    req = _request(backend="google", google_project="my-project")
    assert LyriaBackend().generate(req) == _wav()
    assert len(calls) == 1
    url, options = calls[0]
    assert (
        url
        == "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/publishers/google/models/lyria-002:predict"
    )
    instance = options["json"]["instances"][0]
    assert instance["prompt"] == req.prompt
    assert instance["seed"] == req.seed
    assert "vocals" in instance["negative_prompt"]
    assert "sample_count" not in options["json"]
    assert options["allow_redirects"] is False
    assert options["timeout"] > 0


@pytest.mark.parametrize("status", [301, 400, 401, 403, 429, 500, 503])
def test_google_never_retries_status_errors(cloud, status):
    response, calls = cloud
    response.status_code = status
    with pytest.raises(RuntimeError, match="Google-Musik.*--music off"):
        LyriaBackend().generate(_request(backend="google", google_project="my-project"))
    assert len(calls) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"predictions": []},
        {"predictions": [{}, {}]},
        {"predictions": [{"mimeType": "audio/mp3", "audioContent": "secret"}]},
        {"predictions": [{"mimeType": "audio/wav", "audioContent": "!!!secret!!!"}]},
    ],
)
def test_google_malformed_response_is_sanitized(cloud, payload):
    response, calls = cloud
    response.payload = payload
    with pytest.raises(RuntimeError, match="Audiofehler") as exc:
        LyriaBackend().generate(_request(backend="google", google_project="my-project"))
    assert "secret" not in str(exc.value)
    assert len(calls) == 1


def test_google_runtime_error_sanitized(monkeypatch):
    import google.auth

    def fail(**kwargs):
        raise RuntimeError("private secret")

    monkeypatch.setattr(google.auth, "default", fail)
    with pytest.raises(RuntimeError, match="Authentifizierungs-") as exc:
        LyriaBackend().generate(_request(backend="google", google_project="my-project"))
    assert "private secret" not in str(exc.value)


class MockMusic:
    def __init__(self):
        self.calls = []
        self.failure = None

    def generate(self, request):
        self.calls.append(request)
        if self.failure:
            raise self.failure
        return _wav(260 + 20 * len(self.calls))


def test_cache_verified_and_atomic(tmp_path):
    backend = MockMusic()
    cache = MusicCache(tmp_path, [])
    req = _request()
    assert cache.read(req) is None
    assert not cache.directory.exists()
    asset = cache.generate(req, backend)
    assert len(backend.calls) == 1
    wav = cache.directory / f"{req.key}.wav"
    checksum = wav.with_suffix(".sha256")
    assert asset.digest == hashlib.sha256(wav.read_bytes()).hexdigest()
    assert cache.read(req).digest == asset.digest
    assert cache.read(replace(req, seed=10)) is None
    wav.write_bytes(b"corrupt")
    assert cache.read(req) is None
    assert cache.generate(req, backend).digest != asset.digest
    checksum.unlink()
    assert cache.read(req) is None
    backend.failure = RuntimeError("generation rejected")
    with pytest.raises(RuntimeError, match="generation rejected"):
        cache.generate(req, backend)
    assert cache.read(req) is None
    assert not list(cache.directory.glob(".md-to-audiobook-*"))
    assert not checksum.exists()


@pytest.mark.parametrize("data", [b"", b"not wav"])
def test_cache_rejects_bad_audio(tmp_path, monkeypatch, data):
    cache = MusicCache(tmp_path, [])
    backend = MockMusic()
    monkeypatch.setattr(backend, "generate", lambda _: data)
    with pytest.raises(RuntimeError, match="PCM-WAV"):
        cache.generate(_request(), backend)
    assert not list(cache.directory.iterdir())


class MockSpeech:
    def __init__(self):
        self.calls = []
        self.fail = False

    def chunks(self, text):
        return [text]

    def synthesize_chunk(self, text):
        self.calls.append(text)
        if self.fail:
            raise RuntimeError("speech failed")
        return Sine(1000).to_audio_segment(duration=100, volume=-12)

    def synthesize(self, text):
        return self.synthesize_chunk(text)


@pytest.fixture
def fake_backends(monkeypatch):
    speech = MockSpeech()
    local = MockMusic()
    google = MockMusic()
    monkeypatch.setattr(pipeline, "Synthesizer", lambda **kwargs: speech)
    monkeypatch.setattr(pipeline, "StableAudioBackend", lambda: local)
    monkeypatch.setattr(pipeline, "LyriaBackend", lambda: google)
    return speech, local, google


def _book(
    tmp_path,
    text="# Deep Learning\n\n## A\n\nFirst.\n\n## B\n\nMiddle.\n\n## C\n\nLast.",
):
    path = tmp_path / "book.md"
    path.write_text(text, encoding="utf-8")
    return path


def _snapshot(directory):
    return {
        p.relative_to(directory): p.read_bytes()
        for p in directory.rglob("*")
        if p.is_file()
    }


def test_auto_dry_run_resume_and_boundary_invalidation(
    tmp_path, fake_backends, capsys, monkeypatch
):
    speech, local, google = fake_backends
    source = _book(tmp_path)
    out = tmp_path / "out"
    args = {"mode": "studio", "language": "en", "resume": True}
    config = StudioMusic(
        "auto", backend="google", google_project="my-project", fade_out_ms=500
    )
    pipeline.generate_audiobook(source, out, **args, studio_music=config, dry_run=True)
    log = capsys.readouterr().out
    assert (
        "Musikcache: Miss" in log
        and "0.06 USD" in log
        and "Musikgenerierungen: 1" in log
    )
    assert not out.exists() and not google.calls and not speech.calls
    # Existing music-free outputs must not fool a dry-run with an unknown music digest.
    paths = pipeline.generate_audiobook(source, out, **args)
    before = _snapshot(out)
    speech.calls.clear()
    pipeline.generate_audiobook(source, out, **args, studio_music=config, dry_run=True)
    assert "0 Zeichen in 0 Chunks" in capsys.readouterr().out
    assert _snapshot(out) == before
    exports = []
    original_export = pipeline._export_chapter

    def export(audio, path, **kwargs):
        exports.append(path)
        original_export(audio, path, **kwargs)

    monkeypatch.setattr(pipeline, "_export_chapter", export)
    pipeline.generate_audiobook(source, out, **args, studio_music=config)
    assert len(google.calls) == 1 and not local.calls and not speech.calls
    assert exports == [paths[0], paths[-1]]
    assert paths[1].read_bytes() == before[paths[1].relative_to(out)]
    assert "Lizenzhinweis: Google" in capsys.readouterr().out
    assert AudioSegment.from_wav(paths[0])[1000:1100].rms > 0
    assert AudioSegment.from_wav(paths[-1])[-100:-50].rms > 0
    exports.clear()
    before = _snapshot(out)
    pipeline.generate_audiobook(source, out, **args, studio_music=config, dry_run=True)
    log = capsys.readouterr().out
    assert (
        "Musikcache: Hit" in log
        and "0.00 USD" in log
        and "Musikgenerierungen: 0" in log
    )
    assert "0 Zeichen in 0 Chunks" in log and _snapshot(out) == before
    pipeline.generate_audiobook(source, out, **args, studio_music=config)
    assert not exports and len(google.calls) == 1
    pipeline.generate_audiobook(
        source, out, **args, studio_music=replace(config, fade_out_ms=800)
    )
    assert exports == [paths[0], paths[-1]] and len(google.calls) == 1
    exports.clear()
    pipeline.generate_audiobook(
        source, out, **args, studio_music=replace(config, style="calm piano")
    )
    assert exports == [paths[0], paths[-1]] and len(google.calls) == 2
    assert not speech.calls
    # A missing music cache cannot be skipped based on a previous render fingerprint.
    exports.clear()
    for path in (out / MUSIC_CACHE_NAME).glob("*.sha256"):
        path.unlink()
    pipeline.generate_audiobook(source, out, **args, studio_music=config)
    assert len(google.calls) == 3 and not speech.calls
    assert exports == [paths[0], paths[-1]]


def test_auto_music_cache_independent_of_resume_and_single_track(
    tmp_path, fake_backends, capsys
):
    _, local, google = fake_backends
    source = _book(tmp_path, "A text without a heading.")
    out = tmp_path / "out"
    config = StudioMusic("auto", fade_out_ms=500)
    paths = pipeline.generate_audiobook(source, out, mode="studio", studio_music=config)
    assert len(paths) == len(local.calls) == 1
    assert not google.calls
    assert "Stability AI Community License" in capsys.readouterr().out
    audio = AudioSegment.from_wav(paths[0])
    assert audio[1000:1100].rms > 0 and audio[-100:-50].rms > 0
    assert not (out / ".md2audio-manifest.json").exists()
    assert not (out / ".md2audio-speech-cache").exists()
    pipeline.generate_audiobook(
        source, out, mode="studio", studio_music=config, resume=False
    )
    assert len(local.calls) == 1


def test_generation_failure_does_not_begin_tts_or_fallback(tmp_path, fake_backends):
    speech, local, google = fake_backends
    source = _book(tmp_path)
    out = tmp_path / "out"
    local.failure = RuntimeError("missing model")
    with pytest.raises(RuntimeError, match="missing model"):
        pipeline.generate_audiobook(
            source, out, mode="studio", studio_music=StudioMusic("auto")
        )
    assert len(local.calls) == 1 and not google.calls and not speech.calls
    assert not _snapshot(out)


def test_successful_music_survives_speech_failure(tmp_path, fake_backends):
    speech, local, _ = fake_backends
    source = _book(tmp_path)
    out = tmp_path / "out"
    args = {"mode": "studio", "studio_music": StudioMusic("auto"), "resume": True}
    speech.fail = True
    with pytest.raises(RuntimeError, match="speech failed"):
        pipeline.generate_audiobook(source, out, **args)
    assert len(local.calls) == 1
    speech.fail = False
    pipeline.generate_audiobook(source, out, **args)
    assert len(local.calls) == 1


def test_reserved_cache_input_rejected_before_backend(tmp_path, fake_backends):
    speech, local, google = fake_backends
    reserved = tmp_path / MUSIC_CACHE_NAME
    reserved.mkdir()
    source = _book(reserved)
    with pytest.raises(ValueError, match="reservierten Musik-Cache"):
        pipeline.generate_audiobook(
            source, tmp_path, mode="studio", studio_music=StudioMusic("auto")
        )
    assert not local.calls and not google.calls and not speech.calls


def test_off_plain_and_empty_avoid_generation(tmp_path, fake_backends):
    _, local, google = fake_backends
    source = _book(tmp_path)
    config = StudioMusic("auto", backend="google")  # no project necessary when inactive
    pipeline.generate_audiobook(source, tmp_path / "plain", studio_music=config)
    source.write_text("", encoding="utf-8")
    assert (
        pipeline.generate_audiobook(
            source, tmp_path / "empty", mode="studio", studio_music=config
        )
        == []
    )
    assert not google.calls and not local.calls
    assert not (tmp_path / "empty").exists()
