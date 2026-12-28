"""Optional, lazily initialized Google Cloud Text-to-Speech backend."""

import re
import time
from io import BytesIO

from pydub import AudioSegment

from md_to_audiobook.synthesis import combine_chunks
from md_to_audiobook.text import normalized_sentences
from md_to_audiobook.usage import UsageError, UsageLedger, UsageStatus, voice_quota

MAX_BYTES = 5000
DEFAULT_ENDPOINT = "texttospeech.googleapis.com"
EU_ENDPOINT = "eu-texttospeech.googleapis.com"
# USD per million characters, excluding free usage (Google Cloud pricing).
PRICES = {"Chirp3-HD": 30, "Wavenet": 4, "Neural2": 16}


def google_settings(
    language: str, voice: str | None, endpoint: str | None
) -> tuple[str, str, str]:
    # Preserve the default language of existing Python and CLI calls.
    language = {"de": "de-DE", "en": "en-US"}.get(language, language)
    if not re.fullmatch(r"[a-z]{2,3}(?:-[A-Z][a-z]{3})?-[A-Z]{2}", language):
        raise ValueError("Google benötigt einen Sprachcode wie de-DE oder en-US.")
    if voice is None:
        voice = f"{language}-Chirp3-HD-Orus"
    families = "|".join(PRICES)
    if not re.fullmatch(rf"{language}-(?:{families})-[A-Za-z0-9]+", voice):
        raise ValueError(
            "Google-Stimme muss zur Sprache passen und Chirp3-HD, Wavenet "
            "oder Neural2 verwenden (z. B. de-DE-Chirp3-HD-Orus)."
        )
    if endpoint is None:
        endpoint = DEFAULT_ENDPOINT
    # Only official TTS hosts; never send ADC to a user-supplied arbitrary host.
    if not re.fullmatch(r"(?:[a-z0-9-]+-)?texttospeech\.googleapis\.com", endpoint):
        raise ValueError("Google-Endpunkt muss ein offizieller TTS-Hostname sein.")
    return language, voice, endpoint


def _split_bytes(sentence: str) -> list[str]:
    """Prefer words; decode only complete Unicode code points when hard-splitting."""
    remaining = " ".join(sentence.split())
    parts = []
    while remaining:
        prefix = remaining.encode("utf-8")[:MAX_BYTES].decode("utf-8", errors="ignore")
        if len(prefix) < len(remaining) and remaining[len(prefix)] != " ":
            boundary = prefix.rfind(" ")
            if boundary > 0:
                prefix = prefix[:boundary]
        parts.append(prefix.rstrip())
        remaining = remaining[len(prefix) :].lstrip()
    return parts


def google_chunks(text: str, *, language: str) -> list[str]:
    """Pack sentences within paragraphs up to the API's UTF-8 byte limit."""
    chunks = []
    # Markdown paragraphs are separated by blank lines.
    for paragraph in re.split(r"\n\s*\n", text):
        current = ""
        for sentence in normalized_sentences(
            paragraph, language=language.split("-")[0]
        ):
            sentence = " ".join(sentence.split())
            if not sentence:
                continue
            if len(sentence.encode("utf-8")) > MAX_BYTES:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(_split_bytes(sentence))
                continue
            candidate = f"{current} {sentence}" if current else sentence
            if len(candidate.encode("utf-8")) > MAX_BYTES:
                chunks.append(current)
                current = sentence
            else:
                current = candidate
        if current:
            chunks.append(current)
    return chunks


def _google_sdk():
    try:
        from google.api_core import exceptions as api_errors
        from google.auth import exceptions as auth_errors
        from google.cloud import texttospeech
    except ImportError:
        raise RuntimeError(
            "Google Cloud TTS fehlt. Installation: uv sync --extra google"
        ) from None
    return texttospeech, api_errors, auth_errors


def _transport_without_retries(**kwargs):
    # GAPIC retry=None alone does not disable gRPC's transparent retries.
    # Preserve the SDK's ADC, endpoint and channel configuration.
    from google.cloud.texttospeech_v1.services.text_to_speech.transports import (
        TextToSpeechGrpcTransport,
    )

    def channel(host, *, options, **channel_kwargs):
        return TextToSpeechGrpcTransport.create_channel(
            host,
            options=[*options, ("grpc.enable_retries", 0)],
            **channel_kwargs,
        )

    return TextToSpeechGrpcTransport(channel=channel, **kwargs)


class GoogleSynthesizer:
    def __init__(
        self,
        *,
        language: str = "de",
        voice: str | None = None,
        endpoint: str | None = None,
        monthly_character_limit: int | None = None,
    ) -> None:
        self.language, self.voice, self.endpoint = google_settings(
            language, voice, endpoint
        )
        self.sku, self.monthly_character_limit = voice_quota(
            self.voice, monthly_character_limit
        )
        self.usage = UsageLedger()
        self._client = None

    def check_usage(self, characters: int, *, dry_run: bool = False) -> UsageStatus:
        return self.usage.check(
            self.sku, self.monthly_character_limit, characters, dry_run=dry_run
        )

    @property
    def price_per_million(self) -> int:
        return next(
            price for family, price in PRICES.items() if f"-{family}-" in self.voice
        )

    def preflight(self) -> None:
        texttospeech, _, auth_errors = _google_sdk()
        try:
            self._ensure_client(texttospeech)
        except auth_errors.GoogleAuthError:
            raise RuntimeError(
                "Google-Authentifizierung fehlgeschlagen. ADC einrichten "
                "(gcloud auth application-default login)."
            ) from None
        except Exception:  # noqa: BLE001
            raise RuntimeError("Google TTS: Clientfehler.") from None

    def _ensure_client(self, texttospeech):
        if self._client is None:
            self._client = texttospeech.TextToSpeechClient(
                client_options={"api_endpoint": self.endpoint},
                transport=_transport_without_retries,
            )

    def chunks(self, text: str) -> list[str]:
        return google_chunks(text, language=self.language)

    def synthesize(self, text: str) -> AudioSegment:
        chunks = self.chunks(text)
        if chunks:
            self.check_usage(sum(map(len, chunks)))
        return combine_chunks(self.synthesize_chunk(chunk) for chunk in chunks)

    def synthesize_chunk(self, chunk: str) -> AudioSegment:
        """Synthesize one already normalized API request, without adding a pause."""
        self.check_usage(len(chunk))
        texttospeech, api_errors, auth_errors = _google_sdk()
        try:
            self._ensure_client(texttospeech)
            request = {
                "input": {"text": chunk},
                "voice": {"language_code": self.language, "name": self.voice},
                "audio_config": {"audio_encoding": texttospeech.AudioEncoding.LINEAR16},
            }
            # Disable SDK retries; there are at most three attempts per chunk.
            for attempt in range(3):
                self.usage.reserve(self.sku, self.monthly_character_limit, len(chunk))
                try:
                    response = self._client.synthesize_speech(
                        request=request, retry=None, timeout=60
                    )
                    break
                except (
                    api_errors.ServiceUnavailable,
                    api_errors.InternalServerError,
                    api_errors.DeadlineExceeded,
                ):
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
            # LINEAR16 responses include a WAV header.
            with BytesIO(response.audio_content) as wav:
                audio = AudioSegment.from_wav(wav)
            if not len(audio):
                raise ValueError("empty audio")
            return audio
        except UsageError:
            raise
        except (auth_errors.GoogleAuthError, api_errors.Unauthenticated):
            raise RuntimeError(
                "Google-Authentifizierung fehlgeschlagen. ADC einrichten "
                "(gcloud auth application-default login)."
            ) from None
        except api_errors.PermissionDenied:
            raise RuntimeError(
                "Google TTS: Zugriff verweigert. API, Abrechnung und IAM-Berechtigungen prüfen."
            ) from None
        except api_errors.TooManyRequests:
            raise RuntimeError(
                "Google TTS: Kontingent oder Rate-Limit überschritten."
            ) from None
        except api_errors.InvalidArgument:
            raise RuntimeError(
                "Google TTS: ungültige Anfrage; Stimme, Sprache und Endpunkt prüfen."
            ) from None
        except api_errors.GoogleAPIError:
            raise RuntimeError("Google TTS: API-Anfrage fehlgeschlagen.") from None
        except Exception:  # noqa: BLE001
            # Do not log request/response bodies, auth details or SDK error strings.
            raise RuntimeError("Google TTS: Client- oder Audiofehler.") from None
