"""Rendering and input validation with deterministic synthetic test signals."""

import shutil
import subprocess

import pytest
from pydub import AudioSegment
from pydub.generators import Sine

from md_to_audiobook.direction import Pause, Speech, TrackPlan
from md_to_audiobook.music import StudioMusic, load_music
from md_to_audiobook.rendering import INTRO_LEAD_MS, OUTRO_LEAD_MS, render_track


class MockSpeech:
    def __init__(self, duration):
        self.duration = duration

    def chunks(self, text):
        return [text]

    def synthesize(self, text):
        return Sine(1000).to_audio_segment(duration=self.duration, volume=-9)


@pytest.mark.parametrize("duration", [150, 2100])
def test_music_uses_actual_speech_duration_and_keeps_body_music_free(duration):
    speech = MockSpeech(duration)
    motif = Sine(250).to_audio_segment(duration=120, volume=-1)
    plan = TrackPlan(
        (Speech("Title"), Pause(600), Speech("Body"), Pause(700), Speech("End"))
    )
    fade = 500
    audio = render_track(
        plan, speech, music=motif, intro=True, outro=True, fade_out_ms=fade
    )

    assert len(audio) == pytest.approx(
        INTRO_LEAD_MS + OUTRO_LEAD_MS + 2 * fade + 3 * duration + 1300, abs=2
    )
    # Intro music fades in, ducks for speech, and fades out before the original pause.
    assert audio[:20].rms < audio[1000:1100].rms
    assert audio[1000:1100].rms > 0
    speech_start = INTRO_LEAD_MS
    assert audio[speech_start : speech_start + duration].rms > audio[1000:1100].rms
    intro_end = INTRO_LEAD_MS + duration + fade
    early_tail = audio[intro_end - 200 : intro_end - 170]
    assert audio[intro_end - 30 : intro_end].rms < early_tail.rms
    assert audio[intro_end + 10 : intro_end + 590].rms == 0
    body_start = intro_end + 600
    # In the main section exactly the speech signal, with only a gain adjustment.
    reference = speech.synthesize("Body")
    body = audio[body_start : body_start + duration]
    assert body.rms > 0
    assert body.max_dBFS == pytest.approx(-6, abs=0.1)
    assert len(reference) == len(body)
    assert audio[body_start + duration + 10 : body_start + duration + 690].rms == 0
    assert audio[-30:].rms < audio[-200:-170].rms
    assert audio.max_dBFS < -3


def test_music_not_rendered_without_cues():
    speech = MockSpeech(200)
    plan = TrackPlan((Speech("Body"), Pause(200), Speech("Next")))
    music = Sine(250).to_audio_segment(duration=100)
    assert (
        render_track(plan, speech, music=music).raw_data
        == render_track(plan, speech).raw_data
    )


@pytest.mark.parametrize("kind", ["missing", "corrupt", "empty", "truncated", "silent"])
def test_invalid_music_rejected(tmp_path, kind):
    path = tmp_path / "motif.wav"
    if kind == "corrupt":
        path.write_bytes(b"not audio")
    elif kind == "empty":
        AudioSegment.silent(duration=0).export(path, format="wav")
    elif kind == "silent":
        AudioSegment.silent(duration=500).export(path, format="wav")
    elif kind == "truncated":
        Sine(250).to_audio_segment(duration=500).export(path, format="wav")
        path.write_bytes(path.read_bytes()[:-100])
    with pytest.raises(ValueError, match="Musikdatei"):
        load_music(path)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg nicht installiert")
def test_mp3_music_decoded_without_writing_files(tmp_path):
    path = tmp_path / "motif.mp3"
    wav = tmp_path / "motif.wav"
    Sine(250).to_audio_segment(duration=500).export(wav, format="wav")
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(wav), str(path)], check=True)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    music = load_music(path)
    assert len(music.audio) >= 450
    assert music.audio.rms > 0
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize("value", [0, -1, True, 0.1, "100"])
def test_invalid_fade_duration(value):
    with pytest.raises(ValueError, match="fade_out_ms"):
        StudioMusic(fade_out_ms=value)


def test_ducking_follows_quiet_speech_without_pumping():
    from md_to_audiobook.rendering import DUCK_MARGIN_DB, DUCK_WINDOW_MS, _duck_music

    # Whole-utterance RMS would mask the quiet middle section.
    loud = Sine(1000).to_audio_segment(duration=500, volume=-6)
    quiet = loud.apply_gain(-30)
    speech = loud + quiet + AudioSegment.silent(duration=200, frame_rate=44100) + loud
    bed = Sine(250).to_audio_segment(duration=len(speech), volume=-12)
    ducked, first_gain, last_gain = _duck_music(speech, bed)

    assert len(ducked) == len(speech)
    assert first_gain == pytest.approx(-DUCK_MARGIN_DB)
    assert last_gain == pytest.approx(-DUCK_MARGIN_DB)
    for start in range(0, len(speech), DUCK_WINDOW_MS):
        voice = speech[start : start + DUCK_WINDOW_MS]
        music = ducked[start : start + DUCK_WINDOW_MS]
        if voice.rms:
            assert music.dBFS <= voice.dBFS - DUCK_MARGIN_DB + 0.5
        else:
            assert music.dBFS < -65
    # The envelope anticipates a quiet passage and recovers gradually.
    assert ducked[350:400].rms > ducked[450:500].rms
    assert ducked[1200:1250].rms < ducked[1450:1500].rms


@pytest.mark.parametrize("duration", [17, 151, 1003])
def test_ducking_preserves_length_with_different_sample_rates(duration):
    from md_to_audiobook.rendering import _duck_music

    speech = Sine(1000).to_audio_segment(duration=duration).set_frame_rate(24000)
    bed = (
        Sine(250)
        .to_audio_segment(duration=duration, volume=-12)
        .set_frame_rate(48000)
        .set_channels(2)
    )
    ducked, _, _ = _duck_music(speech, bed)
    assert len(ducked) == len(bed)
    assert ducked.channels == 2
    assert ducked.frame_rate == 48000


@pytest.mark.parametrize("intro", [True, False])
@pytest.mark.parametrize("ending", ["silence", "quiet"])
def test_music_tail_recovers_after_speech_without_masking_it(intro, ending):
    from md_to_audiobook.rendering import _music_cue

    voice = Sine(1000).to_audio_segment(duration=500, volume=-6)
    if ending == "silence":
        voice += AudioSegment.silent(duration=150, frame_rate=44100)
    else:
        voice += Sine(1000).to_audio_segment(duration=250, volume=-42)
    music = Sine(250).to_audio_segment(duration=8000, volume=-12)
    lead = INTRO_LEAD_MS if intro else OUTRO_LEAD_MS
    fade = 3000
    cue = _music_cue(voice, music, lead=lead, fade_out=fade, intro=intro)
    tail = cue[lead + len(voice) :]

    assert len(cue) == pytest.approx(lead + len(voice) + fade, abs=1)
    # A quiet final word/synthetic trailing silence must not mute the whole fade.
    assert tail[250:500].dBFS > -35
    assert tail[-50:].rms < tail[250:500].rms / 10
    last_voice = cue[lead + 500 : lead + len(voice)]
    if ending == "quiet":
        # The recovery starts only after the actual quiet speech.
        assert last_voice.dBFS == pytest.approx(voice[500:].dBFS, abs=0.5)
        assert tail[:20].rms < tail[150:200].rms
    else:
        # The trailing silent padding can already carry the music.
        assert last_voice[-50:].dBFS > -35
    assert cue.max_dBFS < -3


@pytest.mark.parametrize("fade", [1, 50, 500])
def test_music_tail_respects_short_configured_fades(fade):
    from md_to_audiobook.rendering import _music_cue

    speech = Sine(1000).to_audio_segment(duration=500, volume=-6)
    speech += Sine(1000).to_audio_segment(duration=250, volume=-42)
    music = Sine(250).to_audio_segment(duration=2000, volume=-12)
    cue = _music_cue(speech, music, lead=OUTRO_LEAD_MS, fade_out=fade, intro=False)
    assert len(cue) == pytest.approx(OUTRO_LEAD_MS + len(speech) + fade, abs=1)
