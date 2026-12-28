"""Google Lyria 2 via Vertex AI REST and the existing Google ADC credentials."""

import base64
import binascii
import struct
from collections.abc import Iterator

from md_to_audiobook.music import (
    MUSIC_HELP,
    GoogleMusicParameters,
    MusicRequest,
    validate_google_project,
)

_SCOPE = "https://www.googleapis.com/auth/cloud-platform"


class _GoogleMusicError(RuntimeError):
    """A safe, user-facing status message."""


def _wav_candidates(value: object) -> Iterator[bytes]:
    if isinstance(value, dict):
        if value.get("mimeType", "audio/wav") == "audio/wav":
            for item in value.values():
                yield from _wav_candidates(item)
    elif isinstance(value, list):
        for item in value:
            yield from _wav_candidates(item)
    elif isinstance(value, str) and value.startswith("UklGR"):
        try:
            header = base64.b64decode(value[:16], validate=True)
            if header[:4] == b"RIFF" and header[8:12] == b"WAVE":
                yield base64.b64decode(value, validate=True)
        except binascii.Error:
            return


def _decode_clip(payload: object) -> bytes:
    if not isinstance(payload, dict):
        raise TypeError("expected a JSON object")
    if "predictions" in payload:
        predictions = payload["predictions"]
        if not isinstance(predictions, list) or len(predictions) != 1:
            raise ValueError("expected one prediction")
        payload = predictions[0]
    (clip,) = _wav_candidates(payload)
    return _repair_doubled_pcm_lengths(clip)


def _repair_doubled_pcm_lengths(clip: bytes) -> bytes:
    # Lyria returned a complete 32.8 s stereo PCM clip with doubled sizes in
    # its simple WAV header. Limit the repair to this exact format and pattern.
    if (
        len(clip) < 44
        or clip[12:20] != b"fmt \x10\x00\x00\x00"
        or clip[36:40] != b"data"
    ):
        return clip
    fmt = struct.unpack_from("<HHIIHH", clip, 20)
    data_size = len(clip) - 44
    riff_size = struct.unpack_from("<I", clip, 4)[0]
    declared_size = struct.unpack_from("<I", clip, 40)[0]
    if (
        fmt == (1, 2, 48000, 192000, 4, 16)
        and data_size % 4 == 0
        and 32 * 192000 <= data_size <= 33 * 192000
        and declared_size == 2 * data_size
        and riff_size == declared_size + 36
    ):
        return (
            clip[:4]
            + struct.pack("<I", data_size + 36)
            + clip[8:40]
            + struct.pack("<I", data_size)
            + clip[44:]
        )
    return clip


class LyriaBackend:
    def generate(self, request: MusicRequest) -> bytes:
        params = request.parameters
        if not isinstance(params, GoogleMusicParameters):
            raise TypeError("Google-Musikrequest erforderlich.")
        try:
            import google.auth
            from google.auth.transport.requests import AuthorizedSession
        except ImportError:
            raise _GoogleMusicError(
                "Google-Musik fehlt. Installation: uv sync --extra google. "
                + MUSIC_HELP
            ) from None

        # No arbitrary endpoint: the ADC access token must only be sent to Google.
        project = validate_google_project(params.project)
        url = (
            f"https://aiplatform.googleapis.com/v1/projects/{project}/locations/{params.location}"
            f"/publishers/google/models/{params.model}:predict"
        )
        body = {
            "instances": [
                {
                    "prompt": request.prompt,
                    "negative_prompt": params.negative_prompt,
                    "seed": request.seed,
                }
            ]
        }
        try:
            credentials, _ = google.auth.default(
                scopes=[_SCOPE], quota_project_id=project
            )
            # Do not let the transport resend a potentially billable generation.
            with AuthorizedSession(credentials, max_refresh_attempts=0) as session:
                response = session.post(
                    url, json=body, timeout=180, allow_redirects=False
                )
                status = response.status_code
                if status in (401, 403):
                    raise _GoogleMusicError(
                        "Google-Musik: Authentifizierung oder Zugriff verweigert. "
                        "ADC, Vertex AI API, Abrechnung und IAM prüfen. " + MUSIC_HELP
                    )
                if status == 429:
                    raise _GoogleMusicError(
                        "Google-Musik: Kontingent oder Rate-Limit überschritten. "
                        + MUSIC_HELP
                    )
                if status != 200:
                    raise _GoogleMusicError(
                        f"Google-Musik: API-Anfrage fehlgeschlagen (HTTP {status}). "
                        + MUSIC_HELP
                    )
                try:
                    return _decode_clip(response.json())
                except (TypeError, ValueError):
                    raise _GoogleMusicError(
                        "Google-Musik: Audiofehler in der Lyria-Antwort. " + MUSIC_HELP
                    ) from None
        except _GoogleMusicError:
            raise
        except Exception:  # noqa: BLE001
            # Never include credentials, prompts, response bodies or SDK errors.
            raise _GoogleMusicError(
                "Google-Musik: Authentifizierungs- oder Verbindungsfehler. "
                "ADC mit gcloud auth application-default login einrichten und "
                "Google-Projekt prüfen. " + MUSIC_HELP
            ) from None
