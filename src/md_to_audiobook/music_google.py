"""Google Lyria 2 via Vertex AI REST and the existing Google ADC credentials."""

import base64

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


# Only these fields declare audio positions. Metadata is never a fallback
# source of audio, even when an enclosing object has MIME type audio/wav.
_ENCODED_FIELDS = {"audioContent", "bytesBase64Encoded"}
_ENVELOPE_FIELDS = {"result", "audio", "asset"}
_LIST_FIELDS = {"predictions", "assets"}
_AUDIO_FIELDS = _ENCODED_FIELDS | _ENVELOPE_FIELDS | _LIST_FIELDS


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject duplicate keys before a JSON decoder can discard their values."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _contains_riff_like(value: object) -> bool:
    """Detect competing audio in metadata without using it as a candidate."""
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, str) and item.startswith("UklGR"):
            return True
    return False


def _encoded_audio(payload: object) -> str:
    # Walk only supported audio positions. Every object must select one field
    # and every supported array must contain exactly one element, even if an
    # element is malformed. Never search for one successfully decodable WAV.
    if not isinstance(payload, dict):
        raise TypeError("expected a JSON object")
    item = payload
    while True:
        (field,) = item.keys() & _AUDIO_FIELDS
        for key, value in item.items():
            if key != field and _contains_riff_like(value):
                raise ValueError("competing audio in response metadata")
        mime = item.get("mimeType", "audio/wav")
        if mime not in ("audio/wav", "application/json"):
            raise ValueError("unsupported audio or envelope MIME type")
        candidate = item[field]
        if field in _LIST_FIELDS or (
            field in _ENVELOPE_FIELDS and isinstance(candidate, list)
        ):
            if not isinstance(candidate, list) or len(candidate) != 1:
                raise ValueError("expected exactly one audio list element")
            candidate = candidate[0]
        if field not in _ENCODED_FIELDS and isinstance(candidate, dict):
            # Nested objects establish their own MIME. JSON envelopes may
            # contain audio objects, but a bare audio string must be WAV.
            item = candidate
            continue
        if mime != "audio/wav" or not isinstance(candidate, str):
            raise ValueError("expected WAV audio")
        return candidate


def _decode_clip(payload: object) -> bytes:
    encoded = _encoded_audio(payload)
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
                    payload = response.json(object_pairs_hook=_unique_json_object)
                    return _decode_clip(payload)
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
