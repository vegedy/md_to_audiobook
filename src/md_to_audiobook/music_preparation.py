"""Prepare optional generated instrumental music without coupling it to TTS."""

import secrets
from dataclasses import dataclass

from md_to_audiobook.markdown import StructuredBook
from md_to_audiobook.music import (
    GOOGLE_MUSIC_PRICE_USD,
    SEED_KEY_BYTES,
    MusicAsset,
    MusicBackend,
    MusicRequest,
    StudioMusic,
    music_license,
    music_request,
)
from md_to_audiobook.music_cache import MusicCache
from md_to_audiobook.music_google import LyriaBackend
from md_to_audiobook.music_local import StableAudioBackend


@dataclass(frozen=True)
class MusicPreparation:
    request: MusicRequest
    asset: MusicAsset | None

    def generate(self, cache: MusicCache) -> MusicAsset:
        music = self.asset
        if music is None:
            backend: MusicBackend = (
                LyriaBackend()
                if self.request.backend == "google"
                else StableAudioBackend()
            )
            music = cache.generate(self.request, backend)
        print(f"Lizenzhinweis: {music_license(self.request.backend)}")
        return music


def prepare_music(
    cache: MusicCache,
    book: StructuredBook,
    album: str,
    settings: StudioMusic,
    *,
    dry_run: bool,
) -> MusicPreparation:
    """Plan a motif and report cache status/costs without running a backend.

    Real runs hold the output directory's music lock across this call and
    rendering; dry-runs are read-only and use an ephemeral key on a cache miss.
    """
    key = cache.read_seed_key() if dry_run else cache.ensure_seed_key()
    request = music_request(
        book, album, settings, seed_key=key or secrets.token_bytes(SEED_KEY_BYTES)
    )
    if key is not None:
        cache.validate_request(request)
    music = cache.read(request) if key is not None else None
    print(f"Musikbackend: {request.model}")
    print(f"Musikcache: {'Hit' if music is not None else 'Miss'}")
    print(f"Musikgenerierungen: {int(music is None)}")
    price = (
        GOOGLE_MUSIC_PRICE_USD if request.backend == "google" and music is None else 0
    )
    print(f"Geschätzte Musikkosten: {price:.2f} USD (ohne Steuern)")
    return MusicPreparation(request, music)
