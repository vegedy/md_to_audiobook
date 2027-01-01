"""Google Lyria 2 via Vertex AI REST and the existing Google ADC credentials."""

import base64
from collections.abc import Iterator

from md_to_audiobook.audio_io import normalize_generated_wav
from md_to_audiobook.lyria_repair import has_doubled_pcm_lengths
from md_to_audiobook.music import (
    MUSIC_HELP,
    GoogleMusicParameters,
    MusicRequest,
    validate_google_project,
)

_SCOPE = "https://www.googleapis.com/auth/cloud-platform"


class _GoogleMusicError(RuntimeError):
    """A safe, user-facing status message."""


# Known audio fields are candidates even if their values are malformed. Other
# RIFF-looking strings are also potential candidates, not silently discarded.
_AUDIO_FIELDS = {"audioContent", "bytesBase64Encoded"}


def _wav_candidates(
    value: object, *, raw_prediction: bool = False
) -> Iterator[tuple[object, object, bool]]:
    # Iterative traversal avoids stack exhaustion on deeply nested JSON.
    # A WAV-looking value in an unspecified field is a competing candidate,
    # but not sufficient on its own to identify the generated asset.
    stack: list[tuple[object, object, bool]] = [(value, "audio/wav", raw_prediction)]
    while stack:
        item, mime, identified = stack.pop()
        if isinstance(item, dict):
            mime = item.get("mimeType", "audio/wav")
            for key, child in item.items():
                if key == "mimeType":
                    continue
                if key in _AUDIO_FIELDS or (
                    key == "asset" and not isinstance(child, (dict, list))
                ):
                    yield child, mime, True
                else:
                    stack.append((child, mime, item.get("mimeType") == "audio/wav"))
        elif isinstance(item, list):
            # Nested objects establish their own MIME; bare list values don't.
            stack.extend((child, mime, identified) for child in item)
        elif isinstance(item, str) and item.startswith("UklGR"):
            yield item, mime, identified


def _decode_clip(payload: object) -> bytes:
    if not isinstance(payload, dict):
        raise TypeError("expected a JSON object")
    if "predictions" in payload:
        predictions = payload["predictions"]
        if not isinstance(predictions, list) or len(predictions) != 1:
            raise ValueError("expected one prediction")
        # A prediction is authoritative; never substitute an unrelated root
        # value for it or accept competing WAV candidates outside it.
        (candidate,) = _wav_candidates(predictions[0], raw_prediction=True)
        other = {key: value for key, value in payload.items() if key != "predictions"}
        if next(_wav_candidates(other), None) is not None:
            raise ValueError("ambiguous audio response")
    else:
        (candidate,) = _wav_candidates(payload)
    encoded, mime, identified = candidate
    if not identified or mime != "audio/wav" or not isinstance(encoded, str):
        raise ValueError("expected WAV audio")
    clip = base64.b64decode(encoded, validate=True)
    if has_doubled_pcm_lengths(clip):
        raise _GoogleMusicError(
            "Google-Musik: Audiofehler in der Lyria-Antwort. "
            "Widersprüchliche WAV-Längen; automatische Reparatur nicht sicher. "
            + MUSIC_HELP
        )
    return normalize_generated_wav(clip)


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
                except (TypeError, ValueError, RecursionError):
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
