"""Prepare optional generated instrumental music without coupling it to TTS."""

import secrets

from md_to_audiobook.markdown import StructuredBook
from md_to_audiobook.music import (
    GOOGLE_MUSIC_PRICE_USD,
    SEED_KEY_BYTES,
    MusicAsset,
    MusicBackend,
    StudioMusic,
    music_license,
    music_request,
)
from md_to_audiobook.music_cache import MusicCache
from md_to_audiobook.music_google import LyriaBackend
from md_to_audiobook.music_local import StableAudioBackend


def prepare_music(
    cache: MusicCache,
    book: StructuredBook,
    album: str,
    settings: StudioMusic,
    *,
    dry_run: bool,
) -> MusicAsset | None:
    """Report cache status/costs and provide one verified motif.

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
    if not dry_run:
        if music is None:
            backend: MusicBackend = (
                LyriaBackend() if request.backend == "google" else StableAudioBackend()
            )
            music = cache.generate(request, backend)
        print(f"Lizenzhinweis: {music_license(request.backend)}")
    return music
