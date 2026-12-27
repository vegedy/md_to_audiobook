"""Per-request cache reuse, fresh runs and compatibility with version 1."""

import pytest
from pydub.generators import Sine

from md_to_audiobook.speech_cache import SpeechCache
from md_to_audiobook.synthesis import combine_chunks


class Backend:
    def __init__(self):
        self.calls = []
        self.frequency = 1000

    def chunks(self, text):
        return text.split("|")

    def synthesize_chunk(self, chunk):
        self.calls.append(chunk)
        return Sine(self.frequency).to_audio_segment(duration=10)

    def synthesize(self, text):
        return combine_chunks(
            self.synthesize_chunk(chunk) for chunk in self.chunks(text)
        )


def test_cache_shares_chunks_across_elements_but_preserves_all_pauses(tmp_path):
    backend = Backend()
    cache = SpeechCache(tmp_path, backend, {}, resume=False)
    assert cache.pending_chunks("a|b|a") == ["a", "b"]
    assert cache.pending_chunks("b|c") == ["c"]
    assert not cache.directory.exists()
    assert not backend.calls
    assert len(cache.synthesize("a|b|a")) == pytest.approx(430, abs=1)
    assert len(cache.synthesize("b|c")) == pytest.approx(220, abs=1)
    assert backend.calls == ["a", "b", "c"]

    # Every existing chunk is reusable, even inside a previously unseen element.
    backend.calls.clear()
    resumed = SpeechCache(tmp_path, backend, {}, resume=True)
    assert resumed.pending_chunks("c|a") == []
    assert len(resumed.synthesize("c|a")) == pytest.approx(220, abs=1)
    assert not backend.calls

    # Fresh runs ignore disk entries but deduplicate newly generated requests.
    fresh = SpeechCache(tmp_path, backend, {}, resume=False)
    assert fresh.pending_chunks("b|b") == ["b"]
    fresh.synthesize("b|b")
    assert backend.calls == ["b"]


@pytest.mark.parametrize("chunks", [["a"], ["a", "b"]])
def test_valid_legacy_element_reused_without_splitting_or_synthesis(tmp_path, chunks):
    backend = Backend()
    cache = SpeechCache(tmp_path, backend, {}, resume=True)
    text = "|".join(chunks)
    original = backend.synthesize(text)
    cache._write(cache._legacy_key(chunks), original)
    backend.calls.clear()

    assert cache.pending_chunks(text) == []
    assert cache.synthesize(text).raw_data == original.raw_data
    assert not backend.calls


@pytest.mark.parametrize("current_status", ["valid", "missing", "corrupt"])
def test_resume_prefers_fresh_chunks_to_legacy_element(tmp_path, current_status):
    backend = Backend()
    chunks = ["a", "b", "a"]
    text = "|".join(chunks)
    legacy_cache = SpeechCache(tmp_path, backend, {}, resume=True)
    old = backend.synthesize(text)
    legacy_cache._write(legacy_cache._legacy_key(chunks), old)

    # A deliberate fresh run produces (potentially different) per-request audio.
    backend.frequency = 700
    backend.calls.clear()
    fresh = SpeechCache(tmp_path, backend, {}, resume=False)
    new = fresh.synthesize(text)
    assert backend.calls == ["a", "b"]
    assert new.raw_data != old.raw_data

    # Incomplete or damaged new entries still allow a verified legacy fallback.
    wav, _ = fresh._paths(fresh._key("b"))
    if current_status == "missing":
        wav.unlink()
    elif current_status == "corrupt":
        wav.write_bytes(b"corrupt")
    before = {p.name: p.read_bytes() for p in fresh.directory.iterdir()}

    backend.calls.clear()
    resumed = SpeechCache(tmp_path, backend, {}, resume=True)
    assert resumed.pending_chunks(text) == []
    result = resumed.synthesize(text)
    expected = new if current_status == "valid" else old
    assert result.raw_data == expected.raw_data
    assert not backend.calls
    assert before == {p.name: p.read_bytes() for p in fresh.directory.iterdir()}
