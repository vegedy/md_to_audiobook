"""Google Lyria 2 via Vertex AI REST and the existing Google ADC credentials."""

import base64

from md_to_audiobook.music import (
    MUSIC_HELP,
    GoogleMusicParameters,
    MusicRequest,
    validate_google_project,
)

_SCOPE = "https://www.googleapis.com/auth/cloud-platform"


class _GoogleMusicError(RuntimeError):
    """A safe, user-facing status message."""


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
                predictions = response.json()["predictions"]
                if not isinstance(predictions, list) or len(predictions) != 1:
                    raise ValueError("expected one clip")
                clip = predictions[0]
                if clip["mimeType"] != "audio/wav":
                    raise ValueError("expected WAV")
                return base64.b64decode(clip["audioContent"], validate=True)
        except _GoogleMusicError:
            raise
        except Exception:  # noqa: BLE001
            # Never include credentials, prompts, response bodies or SDK errors.
            raise _GoogleMusicError(
                "Google-Musik: Authentifizierungs-, Verbindungs- oder Audiofehler. "
                "ADC mit gcloud auth application-default login einrichten und "
                "Google-Projekt prüfen. " + MUSIC_HELP
            ) from None
