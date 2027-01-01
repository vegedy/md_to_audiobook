"""Automatic instrumental music: deterministic requests, adapters and cache."""

import base64
import hashlib
import json
import multiprocessing
import struct
import subprocess
import time
import wave
from dataclasses import asdict, replace
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import pytest
from pydub import AudioSegment
from pydub.generators import Sine

from md_to_audiobook import music_local, music_preparation, pipeline
from md_to_audiobook.lyria_repair import repair_confirmed_lyria_wav
from md_to_audiobook.manifest import MANIFEST_NAME, fingerprint
from md_to_audiobook.markdown import parse_structured_markdown
from md_to_audiobook.music import StudioMusic, music_request, music_style
from md_to_audiobook.music_cache import (
    LOCK_NAME,
    MUSIC_CACHE_NAME,
    SEED_KEY_NAME,
    MusicCache,
)
from md_to_audiobook.music_google import LyriaBackend
from md_to_audiobook.music_local import StableAudioBackend


@lru_cache(maxsize=32)
def _wav(frequency=260, duration=30000):
    with BytesIO() as file:
        Sine(frequency, sample_rate=8000).to_audio_segment(
            duration=duration, volume=-12
        ).export(file, format="wav")
        return file.getvalue()


TEST_SEED_KEY = b"a" * 32


def _request(*, seed_key=TEST_SEED_KEY, **kwargs):
    book = parse_structured_markdown(
        "# Deep Learning\n\n## SECRET_HEADING\n\nSECRET_BODY"
    )
    return music_request(
        book, book.title, StudioMusic(mode="auto", **kwargs), seed_key=seed_key
    )


@pytest.mark.parametrize(
    ("title", "headings", "style"),
    [
        ("Deep Learning", (), "electronic ambient"),
        ("Maschinelles Lernen", (), "electronic ambient"),
        ("KI", (), "electronic ambient"),
        ("KI-Modelle", (), "electronic ambient"),
        ("Künstliche Intelligenz", (), "electronic ambient"),
        ("Kinder und Kino", (), "neutral ambient"),
        ("Artificial intelligence", (), "electronic ambient"),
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
    assert req.parameters.device == "cpu"
    assert req.parameters.duration_seconds == 30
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
    assert google.parameters.project == "example-project"
    assert google.model == "lyria-002"
    assert google.key != req.key
    assert google.key == _request(backend="google", device="cuda").key
    assert _request(backend="google", google_project="other-project").key != google.key
    # Different readable documents are distinct even with identical metadata and style.
    other = parse_structured_markdown(
        "# Deep Learning\n\n## SECRET_HEADING\n\nDifferent body."
    )
    changed = parse_structured_markdown("# Deep Learning\n\n## Changed\n\nText.")
    other_request = music_request(
        other, other.title, StudioMusic("auto"), seed_key=TEST_SEED_KEY
    )
    changed_request = music_request(
        changed, changed.title, StudioMusic("auto"), seed_key=TEST_SEED_KEY
    )
    assert other_request.prompt == req.prompt == changed_request.prompt
    assert other_request.seed != req.seed and other_request.key != req.key
    assert changed_request.seed != req.seed and changed_request.key != req.key
    # The outgoing seed is keyed, not a public hash of the document. Different
    # independent cache secrets cannot be used to correlate the same book.
    assert _request(seed_key=b"b" * 32).seed != req.seed
    assert req.seed != int(req.book_id[:8], 16) & 0x7FFFFFFF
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
    from requests import Response as HTTPResponse

    class Response:
        def __init__(self):
            self.status_code = 200
            self.raw_json = None
            self.payload = {
                "predictions": [
                    {
                        "mimeType": "audio/wav",
                        "audioContent": base64.b64encode(_wav()).decode(),
                    }
                ]
            }

        def json(self, **kwargs):
            if self.raw_json is not None:
                # Exercise the actual requests JSON parser without a network call.
                response = HTTPResponse()
                response.encoding = "utf-8"
                response._content = self.raw_json.encode("utf-8")
                return response.json(**kwargs)
            if isinstance(self.payload, Exception):
                raise self.payload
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


def test_google_reads_a_single_wav_in_an_alternate_response_shape(cloud):
    response, calls = cloud
    audio = base64.b64encode(_wav()).decode()
    response.payload = {"result": {"asset": audio}}
    req = _request(backend="google", google_project="my-project")
    assert LyriaBackend().generate(req) == _wav()
    assert len(calls) == 1


@lru_cache(maxsize=8)
def _lyria_wav(duration_ms=32800):
    with BytesIO() as file:
        with wave.open(file, "wb") as writer:
            writer.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
            writer.writeframes(b"\x00\x02\x00\xfe" * (48 * duration_ms))
        return file.getvalue()


def _doubled_wav(duration_ms=32800):
    original = _lyria_wav(duration_ms)
    malformed = bytearray(original)
    size = len(original) - 44
    struct.pack_into("<I", malformed, 4, 2 * size + 36)
    struct.pack_into("<I", malformed, 40, 2 * size)
    return bytes(malformed)


def _encoded(data):
    return base64.b64encode(data).decode()


@pytest.mark.parametrize("shape", ["prediction", "alternate"])
def test_google_rejects_indistinguishable_header_and_truncation(cloud, shape):
    response, calls = cloud
    original = _lyria_wav()
    genuinely_truncated = _lyria_wav(65600)[: len(original)]
    # No algorithm looking only at these bytes can tell which happened.
    assert genuinely_truncated == _doubled_wav()
    encoded = _encoded(genuinely_truncated)
    response.payload = (
        {"predictions": [{"mimeType": "audio/wav", "audioContent": encoded}]}
        if shape == "prediction"
        else {"result": {"asset": encoded}}
    )
    req = _request(backend="google", google_project="my-project")
    with pytest.raises(RuntimeError, match="Audiofehler.*automatische Reparatur"):
        LyriaBackend().generate(req)
    assert len(calls) == 1


@pytest.mark.parametrize("duration", [32000, 32800, 33000])
def test_offline_lyria_repair_requires_confirmation_and_preserves_samples(duration):
    malformed = _doubled_wav(duration)
    with pytest.raises(ValueError, match="bestätigt"):
        repair_confirmed_lyria_wav(malformed)
    repaired = repair_confirmed_lyria_wav(malformed, confirm_complete=True)
    assert repaired == _lyria_wav(duration)
    assert repaired[44:] == malformed[44:]


@pytest.mark.parametrize(
    "kind", ["outside-low", "outside-high", "riff", "data", "frame", "format"]
)
def test_offline_lyria_repair_rejects_other_patterns(kind):
    if kind == "outside-low":
        data = _doubled_wav(31999)
    elif kind == "outside-high":
        data = _doubled_wav(33001)
    else:
        data = bytearray(_doubled_wav())
        if kind == "riff":
            struct.pack_into("<I", data, 4, len(data) - 8)
        elif kind == "data":
            struct.pack_into("<I", data, 40, len(data) - 44)
        elif kind == "frame":
            del data[-1:]
        else:
            struct.pack_into("<H", data, 22, 1)
    with pytest.raises(ValueError, match="Längenmuster"):
        repair_confirmed_lyria_wav(bytes(data), confirm_complete=True)


def test_offline_lyria_repair_cli_never_overwrites(tmp_path, monkeypatch):
    import sys

    from md_to_audiobook.lyria_repair import main

    source = tmp_path / "source.wav"
    target = tmp_path / "target.wav"
    malformed = _doubled_wav()
    source.write_bytes(malformed)
    argv = ["lyria_repair", str(source), str(target)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2 and not target.exists()
    monkeypatch.setattr(sys, "argv", [*argv, "--confirm-complete"])
    main()
    assert target.read_bytes() == _lyria_wav()
    assert source.read_bytes() == malformed
    with pytest.raises(SystemExit):
        main()
    assert target.read_bytes() == _lyria_wav()
    monkeypatch.setattr(
        sys, "argv", ["lyria_repair", str(source), str(source), "--confirm-complete"]
    )
    with pytest.raises(SystemExit):
        main()
    assert source.read_bytes() == malformed


@pytest.mark.parametrize("stage", ["write-error", "short-write", "publish-error"])
def test_offline_lyria_repair_cleans_up_failed_publication(
    tmp_path, monkeypatch, stage
):
    import sys

    from md_to_audiobook.lyria_repair import main

    source = tmp_path / "source.wav"
    target = tmp_path / "target.wav"
    malformed = _doubled_wav()
    source.write_bytes(malformed)
    monkeypatch.setattr(
        sys, "argv", ["lyria_repair", str(source), str(target), "--confirm-complete"]
    )
    original_write = Path.write_bytes

    def fail_write(path, data):
        assert path.parent.parent == tmp_path and path != target
        assert not target.exists()
        written = original_write(path, data[:100])
        if stage == "write-error":
            raise OSError("simulated full disk")
        return written

    def fail_publish(path, temporary):
        assert path == target and not path.exists()
        assert temporary.read_bytes() == _lyria_wav()
        raise OSError("simulated publication failure")

    with monkeypatch.context() as patch:
        if stage == "publish-error":
            patch.setattr(Path, "hardlink_to", fail_publish)
        else:
            patch.setattr(Path, "write_bytes", fail_write)
        with pytest.raises(SystemExit) as exc:
            main()
    assert exc.value.code == 2
    assert list(tmp_path.iterdir()) == [source]
    assert source.read_bytes() == malformed
    # The same operation can be retried after the failure without cleanup.
    main()
    assert target.read_bytes() == _lyria_wav()
    assert set(tmp_path.iterdir()) == {source, target}


def test_offline_lyria_repair_does_not_replace_concurrently_created_target(
    tmp_path, monkeypatch
):
    import sys

    from md_to_audiobook.lyria_repair import main

    source = tmp_path / "source.wav"
    target = tmp_path / "target.wav"
    malformed = _doubled_wav()
    source.write_bytes(malformed)
    monkeypatch.setattr(
        sys, "argv", ["lyria_repair", str(source), str(target), "--confirm-complete"]
    )
    original_link = Path.hardlink_to

    def competing_writer(path, temporary):
        assert path == target and not path.exists()
        assert temporary.read_bytes() == _lyria_wav()
        path.write_bytes(b"concurrent output")
        original_link(path, temporary)

    monkeypatch.setattr(Path, "hardlink_to", competing_writer)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert target.read_bytes() == b"concurrent output"
    assert source.read_bytes() == malformed
    assert set(tmp_path.iterdir()) == {source, target}


@pytest.mark.parametrize(
    "kind",
    [
        "two",
        "valid-plus-malformed",
        "canonical-malformed",
        "canonical-type",
        "conflicting-mime",
        "outer",
        "missing-prediction",
        "unidentified",
        "typed-unidentified",
        "typed-malformed-audio",
        "raw-prediction-list",
        "typed-asset-list",
        "plural-asset-list",
        "empty-asset-list",
        "conflicting-fields",
        "metadata-wav",
        "nested-wrong-mime",
        "scalar-predictions",
        "nested-untyped-wrapper",
    ],
)
def test_google_rejects_ambiguous_audio_before_cache(cloud, tmp_path, kind):
    response, calls = cloud
    valid = _encoded(_wav())
    malformed = valid[:100] + "!secret"
    cases = {
        "two": {"predictions": [{"audioContent": valid, "other": valid}]},
        "valid-plus-malformed": {"result": {"asset": valid, "other": malformed}},
        "canonical-malformed": {
            "predictions": [{"audioContent": "secret", "debug": valid}]
        },
        "canonical-type": {"predictions": [{"audioContent": None, "debug": valid}]},
        "conflicting-mime": {
            "result": [
                {"mimeType": "audio/wav", "asset": valid},
                {"mimeType": "audio/mp3", "asset": malformed},
            ]
        },
        "outer": {"predictions": [{"audioContent": valid}], "result": {"asset": valid}},
        "missing-prediction": {"predictions": [{}], "result": {"asset": valid}},
        "unidentified": {"debug": {"reference": valid}},
        "typed-unidentified": {"result": {"mimeType": "audio/wav", "debug": valid}},
        "typed-malformed-audio": {
            "predictions": [
                {"mimeType": "audio/wav", "audio": "!!!secret!!!", "debug": valid}
            ]
        },
        "raw-prediction-list": {"predictions": [["!!!secret!!!", valid]]},
        "typed-asset-list": {
            "result": {"mimeType": "audio/wav", "asset": ["!!!secret!!!", valid]}
        },
        "plural-asset-list": {"result": {"assets": [valid, None]}},
        "empty-asset-list": {"result": {"assets": []}},
        "conflicting-fields": {"result": {"asset": valid, "audioContent": None}},
        "metadata-wav": {
            "predictions": [{"audioContent": valid, "metadata": {"reference": valid}}]
        },
        "nested-wrong-mime": {
            "result": {"mimeType": "audio/mp3", "asset": {"audioContent": valid}}
        },
        "scalar-predictions": {"predictions": valid},
        "nested-untyped-wrapper": {"result": {"unknown": {"audioContent": valid}}},
    }
    response.raw_json = json.dumps(cases[kind])
    req = _request(backend="google", google_project="my-project")
    cache = MusicCache(tmp_path, [])
    with pytest.raises(RuntimeError, match="Audiofehler") as exc:
        cache.generate(req, LyriaBackend())
    assert "secret" not in str(exc.value)
    assert len(calls) == 1 and cache.read(req) is None
    assert not list(cache.directory.glob("*.wav"))
    assert not list(cache.directory.glob("*.sha256"))


@pytest.mark.parametrize(
    "shape",
    [
        "metadata-reference",
        "audio-field",
        "bytes-field",
        "raw-single-prediction",
        "singleton-asset-list",
        "nested-asset-envelope",
        "nested-json-envelope",
        "root-audio",
    ],
)
def test_google_supported_response_paths_are_verified_and_cached(
    cloud, tmp_path, shape
):
    response, calls = cloud
    data = _wav()
    valid = _encoded(data)
    shapes = {
        "metadata-reference": {
            "predictions": [
                {
                    "mimeType": "audio/wav",
                    "audioContent": valid,
                    "metadata": {"asset": "projects/my-project/assets/123"},
                }
            ]
        },
        "audio-field": {"predictions": [{"mimeType": "audio/wav", "audio": valid}]},
        "bytes-field": {"predictions": [{"bytesBase64Encoded": valid}]},
        "raw-single-prediction": {"predictions": [valid]},
        "singleton-asset-list": {"result": {"asset": [valid]}},
        "nested-asset-envelope": {"result": {"asset": {"audioContent": valid}}},
        "nested-json-envelope": {
            "result": {
                "mimeType": "application/json",
                "assets": [{"mimeType": "audio/wav", "bytesBase64Encoded": valid}],
            }
        },
        "root-audio": {"audioContent": valid},
    }
    response.raw_json = json.dumps(shapes[shape])
    req = _request(backend="google", google_project="my-project")
    cache = MusicCache(tmp_path, [])
    first = cache.generate(req, LyriaBackend())
    wav, checksum = cache._paths(req)
    digest = hashlib.sha256(data).hexdigest()
    assert wav.read_bytes() == data and checksum.read_text().strip() == digest
    assert cache.generate(req, LyriaBackend()).digest == first.digest == digest
    assert len(calls) == 1


def _duplicate_audio_response():
    first = json.dumps(_encoded(_wav()))
    second = json.dumps(_encoded(_wav(frequency=440)))
    return (
        '{"predictions":[{"mimeType":"audio/wav","audioContent":'
        + first
        + ',"audioContent":'
        + second
        + "}]}"
    )


@pytest.mark.parametrize(
    "kind", ["audioContent", "predictions", "mimeType", "escaped-key", "metadata"]
)
def test_google_rejects_duplicate_raw_json_keys_before_cache(cloud, tmp_path, kind):
    response, calls = cloud
    first = json.dumps(_encoded(_wav()))
    second = json.dumps(_encoded(_wav(frequency=440)))
    if kind == "audioContent":
        response.raw_json = _duplicate_audio_response()
    elif kind == "predictions":
        response.raw_json = (
            '{"predictions":[{"audioContent":'
            + first
            + '}],"predictions":[{"audioContent":'
            + second
            + "}]}"
        )
    elif kind == "mimeType":
        response.raw_json = (
            '{"mimeType":"audio/mp3","mimeType":"audio/wav","audioContent":'
            + first
            + "}"
        )
    elif kind == "escaped-key":
        # JSON spelling differences still name the same decoded key.
        response.raw_json = (
            '{"audioContent":' + first + r',"\u0061udioContent":' + second + "}"
        )
    else:
        response.raw_json = (
            '{"audioContent":' + first + ',"metadata":{"secret":1,"secret":1}}'
        )
    req = _request(backend="google", google_project="my-project")
    cache = MusicCache(tmp_path, [])
    with pytest.raises(RuntimeError, match="Audiofehler") as exc:
        cache.generate(req, LyriaBackend())
    assert "secret" not in str(exc.value) and "Authentifizierungs" not in str(exc.value)
    assert len(calls) == 1 and cache.read(req) is None
    assert not list(cache.directory.glob("*.wav"))
    assert not list(cache.directory.glob("*.sha256"))


def test_google_nested_mime_describes_the_audio_object_not_its_envelope(cloud):
    response, calls = cloud
    response.payload = {
        "result": {
            "mimeType": "application/json",
            "assets": [
                {"mimeType": "audio/wav", "bytesBase64Encoded": _encoded(_wav())}
            ],
        }
    }
    req = _request(backend="google", google_project="my-project")
    assert LyriaBackend().generate(req) == _wav()
    assert len(calls) == 1


@pytest.mark.parametrize(
    "kind", ["json", "recursion", "deep", "base64", "truncated", "riff-length"]
)
def test_google_decode_errors_have_audio_classification(cloud, kind):
    response, calls = cloud
    if kind == "json":
        response.raw_json = '{"secret":'
    elif kind == "recursion":
        response.payload = RecursionError("secret")
    elif kind == "deep":
        nested = "secret"
        for _ in range(1500):
            nested = [nested]
        response.payload = {"result": nested}
    elif kind == "base64":
        response.payload = {"result": {"asset": "UklGRsecretä"}}
    elif kind == "truncated":
        response.payload = {"result": {"asset": _encoded(_wav()[:-2])}}
    else:
        data = bytearray(_wav())
        struct.pack_into("<I", data, 4, len(data) + 99)
        response.payload = {"result": {"asset": _encoded(data)}}
    req = _request(backend="google", google_project="my-project")
    with pytest.raises(RuntimeError, match="Audiofehler") as exc:
        LyriaBackend().generate(req)
    assert "secret" not in str(exc.value)
    assert "Authentifizierungs" not in str(exc.value)
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (301, "HTTP 301"),
        (400, "HTTP 400"),
        (401, "Authentifizierung oder Zugriff verweigert"),
        (403, "Authentifizierung oder Zugriff verweigert"),
        (429, "Kontingent oder Rate-Limit"),
        (500, "HTTP 500"),
        (503, "HTTP 503"),
    ],
)
def test_google_never_retries_status_errors(cloud, status, message):
    response, calls = cloud
    response.status_code = status
    response.payload = AssertionError("must not decode a non-200 response")
    with pytest.raises(RuntimeError, match=f"Google-Musik.*{message}.*--music off"):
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


def test_cache_rejects_bad_riff_with_valid_checksum(tmp_path, monkeypatch):
    cache = MusicCache(tmp_path, [])
    req = _request(backend="google", google_project="my-project")
    backend = MockMusic()
    cache.generate(req, backend)
    wav = cache.directory / f"{req.key}.wav"
    checksum = wav.with_suffix(".sha256")
    damaged = bytearray(wav.read_bytes())
    struct.pack_into("<I", damaged, 4, len(damaged) - 7)
    wav.write_bytes(damaged)
    checksum.write_text(hashlib.sha256(damaged).hexdigest(), encoding="ascii")
    assert cache.read(req) is None
    before = wav.read_bytes(), checksum.read_bytes()
    monkeypatch.setattr(backend, "generate", lambda _: bytes(damaged))
    with pytest.raises(RuntimeError, match="PCM-WAV"):
        cache.generate(req, backend)
    assert cache.read(req) is None
    assert (wav.read_bytes(), checksum.read_bytes()) == before
    assert not list(cache.directory.glob(".md-to-audiobook-*"))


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
    assert not list(cache.directory.glob("*.wav"))
    assert not list(cache.directory.glob("*.sha256"))
    assert not list(cache.directory.glob(".md-to-audiobook-*"))


class MockSpeech:
    def __init__(self):
        self.calls = []
        self.fail = False

    def preflight(self):
        pass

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
    monkeypatch.setattr(music_preparation, "StableAudioBackend", lambda: local)
    monkeypatch.setattr(music_preparation, "LyriaBackend", lambda: google)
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


def test_google_cache_version_invalidates_only_old_google_entries(tmp_path):
    cache = MusicCache(tmp_path, [])
    cache.directory.mkdir()
    google = _request(backend="google", google_project="my-project")
    local = _request()

    def key_at_version(req, version):
        return fingerprint(
            {"version": version, "backend": req.backend, "request": asdict(req)}
        )

    for req, version in ((google, 2), (google, 3), (local, 2)):
        data = _wav()
        path = cache.directory / f"{key_at_version(req, version)}.wav"
        path.write_bytes(data)
        path.with_suffix(".sha256").write_text(
            hashlib.sha256(data).hexdigest(), encoding="ascii"
        )
    assert google.key == key_at_version(google, 4)
    assert cache.read(google) is None
    assert local.key == key_at_version(local, 2)
    assert cache.read(local) is not None
    assert len(list(cache.directory.glob("*.wav"))) == 3


def test_google_legacy_cache_miss_is_reported_without_calls(
    tmp_path, cloud, monkeypatch, capsys
):
    response, calls = cloud
    speech = MockSpeech()
    monkeypatch.setattr(pipeline, "Synthesizer", lambda **kwargs: speech)
    source = _book(tmp_path)
    out = tmp_path / "out"
    config = StudioMusic("auto", backend="google", google_project="my-project")
    cache = MusicCache(out, [source])
    seed = cache.ensure_seed_key()
    book = parse_structured_markdown(source.read_text(encoding="utf-8"))
    req = music_request(book, book.title, config, seed_key=seed)
    old_key = fingerprint(
        {"version": 3, "backend": req.backend, "request": asdict(req)}
    )
    old_wav = cache.directory / f"{old_key}.wav"
    old_checksum = old_wav.with_suffix(".sha256")
    old_data = _wav(frequency=440)
    old_wav.write_bytes(old_data)
    old_checksum.write_text(hashlib.sha256(old_data).hexdigest(), encoding="ascii")
    before = _snapshot(out)
    args = {"mode": "studio", "resume": True, "studio_music": config}
    pipeline.generate_audiobook(source, out, **args, dry_run=True)
    log = capsys.readouterr().out
    assert "Musikcache: Miss" in log and "0.06 USD" in log
    assert not calls and not speech.calls and _snapshot(out) == before
    response.raw_json = json.dumps({"result": {"asset": _encoded(_wav())}})
    paths = pipeline.generate_audiobook(source, out, **args)
    assert len(calls) == 1 and len(paths) == 3 and speech.calls
    assert cache.read(req).digest == hashlib.sha256(_wav()).hexdigest()
    assert old_wav.read_bytes() == old_data
    assert old_checksum.read_bytes() == before[old_checksum.relative_to(out)]


def test_google_real_adapter_cache_render_and_resume(tmp_path, cloud, monkeypatch):
    response, calls = cloud
    data = _lyria_wav()
    response.raw_json = json.dumps(
        {"result": {"asset": _encoded(data), "metadata": {"asset": "resource-id"}}}
    )
    speech = MockSpeech()
    monkeypatch.setattr(pipeline, "Synthesizer", lambda **kwargs: speech)
    source = _book(tmp_path)
    out = tmp_path / "out"
    args = {
        "mode": "studio",
        "language": "en",
        "resume": True,
        "studio_music": StudioMusic(
            "auto", backend="google", google_project="my-project", fade_out_ms=500
        ),
    }
    paths = pipeline.generate_audiobook(source, out, **args)
    assert len(paths) == 3 and len(calls) == 1 and speech.calls
    music_dir = out / MUSIC_CACHE_NAME
    (cached,) = music_dir.glob("*.wav")
    assert cached.read_bytes() == data
    expected_digest = hashlib.sha256(data).hexdigest()
    assert cached.with_suffix(".sha256").read_text().strip() == expected_digest
    assert (out / MANIFEST_NAME).is_file()
    assert AudioSegment.from_wav(paths[0])[1000:1100].rms > 0
    assert AudioSegment.from_wav(paths[-1])[-100:-50].rms > 0
    previous = _snapshot(out)
    speech.calls.clear()
    exports = []
    original_export = pipeline._export_chapter

    def export(audio, path, **kwargs):
        exports.append(path)
        original_export(audio, path, **kwargs)

    monkeypatch.setattr(pipeline, "_export_chapter", export)
    assert pipeline.generate_audiobook(source, out, **args, dry_run=True) == paths
    assert _snapshot(out) == previous
    assert pipeline.generate_audiobook(source, out, **args) == paths
    assert not exports and not speech.calls and len(calls) == 1
    paths[-1].unlink()
    assert pipeline.generate_audiobook(source, out, **args) == paths
    assert exports == [paths[-1]] and not speech.calls and len(calls) == 1
    assert paths[-1].read_bytes() == previous[paths[-1].relative_to(out)]


def test_google_confirmed_offline_repair_renders_as_file_without_music_calls(
    tmp_path, cloud, monkeypatch
):
    _, calls = cloud
    speech = MockSpeech()
    monkeypatch.setattr(pipeline, "Synthesizer", lambda **kwargs: speech)
    source = _book(tmp_path)
    out = tmp_path / "out"
    motif = tmp_path / "motif.wav"
    motif.write_bytes(repair_confirmed_lyria_wav(_doubled_wav(), confirm_complete=True))
    args = {
        "mode": "studio",
        "resume": True,
        "studio_music": StudioMusic("file", file=motif, fade_out_ms=500),
    }
    paths = pipeline.generate_audiobook(source, out, **args)
    assert len(paths) == 3 and not calls
    assert not (out / MUSIC_CACHE_NAME).exists()
    before = _snapshot(out)
    speech.calls.clear()
    assert pipeline.generate_audiobook(source, out, **args) == paths
    assert not calls and not speech.calls and _snapshot(out) == before


@pytest.mark.parametrize(
    "kind",
    ["doubled", "ambiguous", "truncated", "typed-audio", "list", "duplicate-json"],
)
def test_google_real_adapter_failure_preserves_existing_outputs(
    tmp_path, cloud, monkeypatch, kind
):
    response, calls = cloud
    speech = MockSpeech()
    monkeypatch.setattr(pipeline, "Synthesizer", lambda **kwargs: speech)
    source = _book(tmp_path)
    out = tmp_path / "out"
    args = {"mode": "studio", "language": "en", "resume": True}
    paths = pipeline.generate_audiobook(source, out, **args)
    before = _snapshot(out)
    speech.calls.clear()
    if kind == "doubled":
        response.payload = {"result": {"asset": _encoded(_doubled_wav())}}
    elif kind == "ambiguous":
        response.payload = {
            "predictions": [{"audioContent": _encoded(_wav()), "other": "UklGR!"}]
        }
    elif kind == "typed-audio":
        response.raw_json = json.dumps(
            {
                "predictions": [
                    {
                        "mimeType": "audio/wav",
                        "audio": "invalid",
                        "debug": _encoded(_wav()),
                    }
                ]
            }
        )
    elif kind == "list":
        response.raw_json = json.dumps({"predictions": [["invalid", _encoded(_wav())]]})
    elif kind == "duplicate-json":
        response.raw_json = _duplicate_audio_response()
    else:
        response.payload = {"result": {"asset": _encoded(_lyria_wav()[:-4])}}
    config = StudioMusic("auto", backend="google", google_project="my-project")
    with pytest.raises(RuntimeError, match="Audiofehler"):
        pipeline.generate_audiobook(source, out, **args, studio_music=config)
    assert len(calls) == 1 and not speech.calls
    assert all((out / path).read_bytes() == data for path, data in before.items())
    assert list(out.glob("*.wav")) and all(path.is_file() for path in paths)
    music_dir = out / MUSIC_CACHE_NAME
    assert not list(music_dir.glob("*.wav")) and not list(music_dir.glob("*.sha256"))
    assert not list(music_dir.glob(".md-to-audiobook-*"))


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
    assert not list(out.glob("*.wav"))
    assert not list((out / MUSIC_CACHE_NAME).glob("*.wav"))
    assert not list((out / MUSIC_CACHE_NAME).glob("*.sha256"))
    assert not (out / ".md2audio-manifest.json").exists()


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


def _zero_sample_rate_wav():
    data = bytearray(_wav())
    struct.pack_into("<II", data, data.index(b"fmt ") + 12, 0, 0)
    return bytes(data)


@pytest.mark.parametrize("valid_checksum", [True, False])
def test_invalid_pcm_recovered_from_cache(tmp_path, valid_checksum):
    cache = MusicCache(tmp_path, [])
    request = _request()
    backend = MockMusic()
    asset = cache.generate(request, backend)
    wav = cache.directory / f"{request.key}.wav"
    damaged = _zero_sample_rate_wav()
    wav.write_bytes(damaged)
    if valid_checksum:
        wav.with_suffix(".sha256").write_text(
            hashlib.sha256(damaged).hexdigest(), encoding="ascii"
        )
    assert cache.read(request) is None
    repaired = cache.generate(request, backend)
    assert repaired.digest != asset.digest
    assert cache.read(request).digest == repaired.digest
    assert len(backend.calls) == 2


def test_checksum_mismatch_skips_decoding(tmp_path, monkeypatch):
    from md_to_audiobook import music

    cache = MusicCache(tmp_path, [])
    request = _request()
    cache.generate(request, MockMusic())
    wav = cache.directory / f"{request.key}.wav"
    wav.write_bytes(b"not valid audio")
    monkeypatch.setattr(
        music, "read_pcm_wav", lambda _: pytest.fail("must verify hash before decoding")
    )
    assert cache.read(request) is None


@pytest.mark.parametrize("backend_name", ["local", "google"])
@pytest.mark.parametrize("duration", [20, 500, 26999])
def test_generated_motif_too_short(tmp_path, backend_name, duration):
    cache = MusicCache(tmp_path, [])
    backend = MockMusic()
    backend.generate = lambda _: _wav(duration=duration)
    req = _request(backend=backend_name, google_project="my-project")
    with pytest.raises(RuntimeError, match="zu kurzes"):
        cache.generate(req, backend)
    assert cache.read(req) is None
    # Even a fragment with a valid checksum must not count as a cache hit.
    wav = cache.directory / f"{req.key}.wav"
    data = _wav(duration=duration)
    wav.write_bytes(data)
    wav.with_suffix(".sha256").write_text(
        hashlib.sha256(data).hexdigest(), encoding="ascii"
    )
    assert cache.read(req) is None


def test_generated_motif_rejects_bad_sample_rate(tmp_path):
    backend = MockMusic()
    backend.generate = lambda _: _zero_sample_rate_wav()
    with pytest.raises(RuntimeError, match="PCM-WAV"):
        MusicCache(tmp_path, []).generate(_request(), backend)


def test_seed_key_persisted_and_dry_run_read_only(tmp_path):
    cache = MusicCache(tmp_path, [])
    assert cache.read_seed_key() is None and not cache.directory.exists()
    key = cache.ensure_seed_key()
    assert len(key) == 32
    assert (cache.directory / SEED_KEY_NAME).read_bytes() == key
    assert MusicCache(tmp_path, []).ensure_seed_key() == key
    # A missing/damaged secret invalidates the old seed; reading never repairs it.
    cache.seed_path.write_bytes(b"damaged")
    assert cache.read_seed_key() is None and cache.seed_path.read_bytes() == b"damaged"
    new_key = cache.ensure_seed_key()
    assert new_key != key and len(new_key) == 32


def _concurrent_music_worker(
    source, out, start, entered, release, call_log, results, index, through_pipeline
):
    # Spawn processes rather than only testing threads: the native Windows/Linux
    # lock and two distinct backend instances must cooperate.
    cache = MusicCache(Path(out), [])
    book = parse_structured_markdown(source.read_text(encoding="utf-8"))
    settings = StudioMusic("auto", backend="google", google_project="my-project")

    class Backend:
        def generate(self, request):
            with Path(call_log).open("a", encoding="ascii") as file:
                file.write(f"{index}\n")
            entered.set()
            if not release.wait(30):
                raise RuntimeError("test timeout")
            return _wav(260 + index)

    try:
        if through_pipeline:
            # Patch inside the spawned process, not in the parent.
            pipeline.Synthesizer = lambda **kwargs: MockSpeech()
            music_preparation.LyriaBackend = Backend
            start.wait(30)
            paths = pipeline.generate_audiobook(
                source, out, mode="studio", studio_music=settings, resume=True
            )
            assert all(path.is_file() for path in paths)
            request = music_request(
                book, book.title, settings, seed_key=cache.read_seed_key()
            )
            asset = cache.read(request)
        else:
            # Exercise the cache API without relying on the outer pipeline lock.
            request = music_request(
                book, book.title, settings, seed_key=cache.ensure_seed_key()
            )
            start.wait(30)
            asset = cache.generate(request, Backend())
        results.put((request.key, request.seed, asset.digest))
    except Exception as exc:
        results.put(repr(exc))
        raise


@pytest.mark.parametrize("through_pipeline", [False, True])
def test_parallel_cache_misses_generate_only_once(tmp_path, through_pipeline):
    ctx = multiprocessing.get_context("spawn")
    start = ctx.Barrier(2)
    entered, release = ctx.Event(), ctx.Event()
    results = ctx.Queue()
    source = _book(tmp_path, "# Deep Learning\n\nText.")
    out = tmp_path / "out"
    log = tmp_path / "calls.txt"
    processes = [
        ctx.Process(
            target=_concurrent_music_worker,
            args=(
                source,
                out,
                start,
                entered,
                release,
                log,
                results,
                index,
                through_pipeline,
            ),
        )
        for index in range(2)
    ]
    try:
        for process in processes:
            process.start()
        assert entered.wait(30)
        # Give the other process an opportunity to attempt the same lock.
        time.sleep(0.25)
        release.set()
        first, second = results.get(timeout=30), results.get(timeout=30)
        assert isinstance(first, tuple) and first == second
        assert len(log.read_text(encoding="ascii").splitlines()) == 1
        key, seed, digest = first
        cache = MusicCache(out, [])
        book = parse_structured_markdown(source.read_text(encoding="utf-8"))
        request = music_request(
            book,
            book.title,
            StudioMusic("auto", backend="google", google_project="my-project"),
            seed_key=cache.read_seed_key(),
        )
        assert (request.key, request.seed) == (key, seed)
        assert cache.read(request).digest == digest
        for process in processes:
            process.join(30)
            assert process.exitcode == 0
    finally:
        release.set()
        for process in processes:
            if process.is_alive():
                process.terminate()
            if process.pid is not None:
                process.join(5)


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize(
    "target",
    [
        "01_a.wav",
        ".md2audio-manifest.json",
        MUSIC_CACHE_NAME,
        ".md2audio-speech-cache",
        f"{MUSIC_CACHE_NAME}/{SEED_KEY_NAME}",
        f"{MUSIC_CACHE_NAME}/{LOCK_NAME}",
    ],
)
def test_invalid_output_target_rejected_before_music(
    tmp_path, fake_backends, dry_run, target
):
    speech, local, google = fake_backends
    source = _book(tmp_path)
    out = tmp_path / "out"
    if target in {MUSIC_CACHE_NAME, ".md2audio-speech-cache"}:
        out.mkdir()
        (out / target).write_text("not a directory")
    else:
        (out / target).mkdir(parents=True)
    before = _snapshot(out)
    with pytest.raises(ValueError, match="Datei|Cache"):
        pipeline.generate_audiobook(
            source,
            out,
            mode="studio",
            resume=True,
            dry_run=dry_run,
            studio_music=StudioMusic(
                "auto", backend="google", google_project="my-project"
            ),
        )
    assert not speech.calls and not local.calls and not google.calls
    assert before == _snapshot(out)


@pytest.mark.parametrize("dry_run", [True, False])
def test_parent_file_rejected_before_music(tmp_path, fake_backends, dry_run):
    speech, local, google = fake_backends
    source = _book(tmp_path)
    out = tmp_path / "not_dir"
    out.write_text("existing")
    with pytest.raises(ValueError, match="kein Verzeichnis"):
        pipeline.generate_audiobook(
            source,
            out / "nested",
            mode="studio",
            dry_run=dry_run,
            studio_music=StudioMusic("auto"),
        )
    assert not speech.calls and not local.calls and not google.calls


def test_local_parameter_changes_are_fingerprinted_and_forwarded(monkeypatch):
    monkeypatch.setattr(music_local.shutil, "which", lambda _: "/stable-audio")
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        Path(command[command.index("--output") + 1]).write_bytes(_wav())

    monkeypatch.setattr(music_local.subprocess, "run", run)
    original = _request()
    modified = replace(
        original,
        parameters=replace(
            original.parameters,
            model="medium",
            steps=9,
            cfg_scale=1.5,
            duration_seconds=35,
            chunked_decode=False,
        ),
    )
    assert modified.key != original.key
    StableAudioBackend().generate(modified)
    command = calls[0]
    for flag, value in [
        ("--model", "medium"),
        ("--steps", "9"),
        ("--cfg-scale", "1.5"),
        ("--duration", "35"),
    ]:
        assert command[command.index(flag) + 1] == value
    assert "--no-chunked-decode" in command
    assert "--chunked-decode" not in command


def test_google_parameter_changes_are_fingerprinted_and_forwarded(cloud):
    _, calls = cloud
    original = _request(backend="google", google_project="my-project")
    modified = replace(
        original,
        parameters=replace(
            original.parameters, model="test-model", negative_prompt="speech"
        ),
    )
    assert modified.key != original.key
    LyriaBackend().generate(modified)
    url, options = calls[0]
    assert url.endswith("/models/test-model:predict")
    assert options["json"] == {
        "instances": [
            {
                "prompt": modified.prompt,
                "seed": modified.seed,
                "negative_prompt": "speech",
            }
        ]
    }


def test_distinct_books_receive_distinct_seeds_with_same_style(
    tmp_path, fake_backends, capsys
):
    _, _, google = fake_backends
    out = tmp_path / "out"
    config = StudioMusic(
        "auto", backend="google", google_project="my-project", style="ambient"
    )
    source = _book(tmp_path, "# Same title\n\n## Same heading\n\nFirst book.")
    args = {"mode": "studio", "studio_music": config, "resume": True}
    pipeline.generate_audiobook(source, out, **args)
    first = google.calls[0]
    source.write_text(
        "# Same title\n\n## Same heading\n\nSecond book.", encoding="utf-8"
    )
    pipeline.generate_audiobook(source, out, **args)
    second = google.calls[1]
    assert first.prompt == second.prompt
    assert first.book_id != second.book_id and first.key != second.key
    assert first.seed != second.seed
    assert len(list((out / MUSIC_CACHE_NAME).glob("*.wav"))) == 2
    before = _snapshot(out)
    pipeline.generate_audiobook(source, out, **args, dry_run=True)
    assert "Musikcache: Hit" in capsys.readouterr().out
    assert before == _snapshot(out)
    pipeline.generate_audiobook(source, out, **args)
    assert len(google.calls) == 2
    # Returning to the original content finds its old motif with the same seed.
    source.write_text(
        "# Same title\n\n## Same heading\n\nFirst book.", encoding="utf-8"
    )
    pipeline.generate_audiobook(source, out, **args)
    assert len(google.calls) == 2


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize("suffix", [".wav", ".sha256"])
def test_invalid_music_cache_target_rejected_before_billing(
    tmp_path, fake_backends, dry_run, suffix
):
    speech, local, google = fake_backends
    source = _book(tmp_path)
    out = tmp_path / "out"
    cache = MusicCache(out, [source])
    settings = StudioMusic("auto", backend="google", google_project="my-project")
    book = parse_structured_markdown(source.read_text(encoding="utf-8"))
    request = music_request(
        book, book.title, settings, seed_key=cache.ensure_seed_key()
    )
    (cache.directory / f"{request.key}{suffix}").mkdir()
    before = _snapshot(out)
    with pytest.raises(ValueError, match="Musik-Cache"):
        pipeline.generate_audiobook(
            source, out, studio_music=settings, mode="studio", dry_run=dry_run
        )
    assert before == _snapshot(out)
    assert not speech.calls and not google.calls and not local.calls


@pytest.mark.parametrize("dry_run", [True, False])
def test_invalid_speech_cache_target_rejected_before_music(
    tmp_path, fake_backends, dry_run
):
    speech, _, google = fake_backends
    source = _book(tmp_path)
    out = tmp_path / "out"
    settings = StudioMusic("auto", backend="google", google_project="my-project")
    args = {"mode": "studio", "studio_music": settings, "resume": True}
    pipeline.generate_audiobook(source, out, **args)
    speech.calls.clear()
    target = next((out / ".md2audio-speech-cache").glob("*.wav"))
    for chapter in out.glob("*.wav"):
        chapter.unlink()
    target.unlink()
    target.mkdir()
    for checksum in (out / MUSIC_CACHE_NAME).glob("*.sha256"):
        checksum.unlink()
    before = _snapshot(out)
    with pytest.raises(ValueError, match="Sprach-Cache"):
        pipeline.generate_audiobook(source, out, **args, dry_run=dry_run)
    assert before == _snapshot(out)
    assert len(google.calls) == 1 and not speech.calls


def test_xtts_dependency_missing_before_music(tmp_path, monkeypatch):
    import sys

    source = _book(tmp_path)
    speaker = tmp_path / "speaker.wav"
    speaker.write_bytes(_wav(duration=500))
    google = MockMusic()
    monkeypatch.setattr(music_preparation, "LyriaBackend", lambda: google)
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(RuntimeError, match="uv sync --extra tts"):
        pipeline.generate_audiobook(
            source,
            tmp_path / "out",
            speaker_wav=speaker,
            mode="studio",
            studio_music=StudioMusic(
                "auto", backend="google", google_project="my-project"
            ),
        )
    assert not google.calls


@pytest.mark.parametrize("speaker_data", [None, b"not a wav"])
def test_python_speaker_validation_before_music(tmp_path, monkeypatch, speaker_data):
    source = _book(tmp_path)
    speaker = tmp_path / "speaker.wav"
    if speaker_data is not None:
        speaker.write_bytes(speaker_data)
    google = MockMusic()
    monkeypatch.setattr(music_preparation, "LyriaBackend", lambda: google)
    with pytest.raises(ValueError, match="speaker|Sprecherreferenz"):
        pipeline.generate_audiobook(
            source,
            tmp_path / "out",
            speaker_wav=speaker,
            mode="studio",
            studio_music=StudioMusic(
                "auto", backend="google", google_project="my-project"
            ),
        )
    assert not google.calls


def test_google_tts_dependency_missing_before_music(tmp_path, monkeypatch):
    import sys

    from md_to_audiobook.usage import UsageLedger

    UsageLedger().initialize()
    source = _book(tmp_path)
    music = MockMusic()
    monkeypatch.setattr(music_preparation, "StableAudioBackend", lambda: music)
    monkeypatch.setitem(sys.modules, "google.cloud.texttospeech", None)
    # The package may already have the submodule as an attribute.
    if "google.cloud" in sys.modules:
        monkeypatch.delattr(sys.modules["google.cloud"], "texttospeech", raising=False)
    with pytest.raises(RuntimeError, match="uv sync --extra google"):
        pipeline.generate_audiobook(
            source,
            tmp_path / "out",
            backend="google",
            mode="studio",
            studio_music=StudioMusic("auto"),
        )
    assert not music.calls


def test_speech_cache_permission_error_before_backends(
    tmp_path, fake_backends, monkeypatch
):
    import tempfile

    source = _book(tmp_path)
    out = tmp_path / "out"
    cache_dir = out / ".md2audio-speech-cache"
    cache_dir.mkdir(parents=True)
    speech, _, google = fake_backends
    original = tempfile.TemporaryDirectory

    def temporary_directory(*args, **kwargs):
        if kwargs.get("dir") == cache_dir:
            raise PermissionError("speech cache is read-only")
        return original(*args, **kwargs)

    monkeypatch.setattr(tempfile, "TemporaryDirectory", temporary_directory)
    with pytest.raises(PermissionError, match="read-only"):
        pipeline.generate_audiobook(
            source,
            out,
            resume=False,
            mode="studio",
            studio_music=StudioMusic(
                "auto", backend="google", google_project="my-project"
            ),
        )
    assert not google.calls and not speech.calls


@pytest.mark.parametrize("dry_run", [True, False])
def test_resume_completed_ignores_invalid_unused_speech_targets(
    tmp_path, fake_backends, monkeypatch, dry_run
):
    source = _book(tmp_path)
    out = tmp_path / "out"
    speech, _, google = fake_backends
    args = {
        "mode": "studio",
        "resume": True,
        "studio_music": StudioMusic(
            "auto", backend="google", google_project="my-project"
        ),
    }
    paths = pipeline.generate_audiobook(source, out, **args)
    speech.calls.clear()
    for target in (out / ".md2audio-speech-cache").glob("*.wav"):
        target.unlink()
        target.mkdir()
    before = _snapshot(out)

    def unexpected():
        pytest.fail("unused speech backend must not be validated")

    monkeypatch.setattr(speech, "preflight", unexpected)
    assert pipeline.generate_audiobook(source, out, **args, dry_run=dry_run) == paths
    assert _snapshot(out) == before
    assert not speech.calls and len(google.calls) == 1


def test_cached_speech_rerender_needs_no_tts_or_writable_speech_cache(
    tmp_path, fake_backends, monkeypatch
):
    import tempfile

    source = _book(tmp_path)
    out = tmp_path / "out"
    speech, _, google = fake_backends
    args = {
        "mode": "studio",
        "resume": True,
        "studio_music": StudioMusic(
            "auto", backend="google", google_project="my-project"
        ),
    }
    paths = pipeline.generate_audiobook(source, out, **args)
    speech.calls.clear()
    paths[0].unlink()
    original = tempfile.TemporaryDirectory

    def temporary_directory(*args, **kwargs):
        if kwargs.get("dir") == out / ".md2audio-speech-cache":
            pytest.fail("read-only speech cache needs no write probe")
        return original(*args, **kwargs)

    def unexpected():
        pytest.fail("cached speech must not require TTS backend")

    monkeypatch.setattr(tempfile, "TemporaryDirectory", temporary_directory)
    monkeypatch.setattr(speech, "preflight", unexpected)
    # Force a new music request while speech is fully cached.
    args["studio_music"] = replace(args["studio_music"], style="gentle strings")
    pipeline.generate_audiobook(source, out, **args)
    assert paths[0].is_file() and not speech.calls and len(google.calls) == 2


def test_missing_music_identical_digest_keeps_verified_chapters(
    tmp_path, fake_backends, monkeypatch
):
    source = _book(tmp_path)
    out = tmp_path / "out"
    speech, _, google = fake_backends
    monkeypatch.setattr(google, "generate", lambda _: _wav())
    args = {
        "mode": "studio",
        "resume": True,
        "studio_music": StudioMusic(
            "auto", backend="google", google_project="my-project"
        ),
    }
    pipeline.generate_audiobook(source, out, **args)
    for checksum in (out / MUSIC_CACHE_NAME).glob("*.sha256"):
        checksum.unlink()

    def unexpected(*args, **kwargs):
        pytest.fail("identical regenerated motif must not trigger rendering")

    monkeypatch.setattr(pipeline, "_export_chapter", unexpected)
    monkeypatch.setattr(speech, "preflight", unexpected)
    pipeline.generate_audiobook(source, out, **args)


def test_resume_missing_boundary_ignores_invalid_middle_cache(
    tmp_path, fake_backends, monkeypatch
):
    from md_to_audiobook.speech_cache import SpeechCache

    source = _book(tmp_path)
    out = tmp_path / "out"
    speech, _, google = fake_backends
    args = {
        "mode": "studio",
        "resume": True,
        "language": "en",
        "studio_music": StudioMusic(
            "auto", backend="google", google_project="my-project"
        ),
    }
    paths = pipeline.generate_audiobook(source, out, **args)
    assert "Middle." in speech.calls
    synthesis = pipeline._prepare_synthesis(
        backend="xtts",
        speaker_wav=None,
        device="auto",
        language="en",
        max_chars=pipeline.MAX_CHARS,
        voice=None,
        endpoint=None,
    )
    cache = SpeechCache(
        out, speech, {**synthesis.settings, "speaker": None}, resume=True
    )
    target, _ = cache._paths(cache._key("Middle."))
    target.unlink()
    target.mkdir()
    middle = paths[1].read_bytes()
    speech.calls.clear()
    paths[0].unlink()

    def unexpected():
        pytest.fail("only verified cached boundary speech is required")

    monkeypatch.setattr(speech, "preflight", unexpected)
    pipeline.generate_audiobook(source, out, **args)
    assert paths[0].is_file() and paths[1].read_bytes() == middle
    assert len(google.calls) == 1 and not speech.calls
