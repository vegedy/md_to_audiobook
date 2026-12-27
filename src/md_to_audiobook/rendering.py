"""Render speech, semantic silence, and optional intro/outro music."""

from pydub import AudioSegment, effects

from md_to_audiobook.direction import Pause, TrackPlan
from md_to_audiobook.synthesis import SynthesisBackend

INTRO_LEAD_MS = 4000
OUTRO_LEAD_MS = 300
DUCK_MS = 250
MUSIC_PEAK_HEADROOM = 12.0
VOICE_PEAK_HEADROOM = 6.0


def _fit_music(music: AudioSegment, duration: int) -> AudioSegment:
    """Repeat short motifs with crossfades, then trim to the exact duration."""
    crossfade = min(100, len(music) // 4)
    while len(music) < duration:
        music = music.append(music, crossfade=crossfade)
    return music[:duration]


def _music_cue(
    speech: AudioSegment,
    music: AudioSegment,
    *,
    lead: int,
    fade_out: int,
    intro: bool,
) -> AudioSegment:
    music = effects.normalize(music, headroom=MUSIC_PEAK_HEADROOM)
    bed = _fit_music(music, lead + len(speech) + fade_out)
    # Duck by at least 14 dB; reduce further for particularly quiet speech.
    under = bed[lead : lead + len(speech)]
    duck = (
        min(-14.0, speech.dBFS - under.dBFS - 14.0)
        if speech.rms and under.rms
        else -14.0
    )
    opening = bed[:lead]
    if intro:
        opening = opening.fade_in(300).fade(
            from_gain=0, to_gain=duck, start=lead - DUCK_MS, duration=DUCK_MS
        )
    else:
        opening = opening.apply_gain(duck).fade_in(lead)
    middle = speech.overlay(under.apply_gain(duck))
    tail = bed[lead + len(speech) :].apply_gain(duck).fade_out(fade_out)
    return opening + middle + tail


def render_track(
    plan: TrackPlan,
    synthesizer: SynthesisBackend,
    *,
    music: AudioSegment | None = None,
    intro: bool = False,
    outro: bool = False,
    fade_out_ms: int = 3000,
) -> AudioSegment:
    segments = [
        AudioSegment.silent(duration=element.duration_ms)
        if isinstance(element, Pause)
        else synthesizer.synthesize(element.text)
        for element in plan.elements
    ]
    if music is not None and (intro or outro):
        # Apply the same gain to all speech, reserving headroom for mixing.
        peak = max(segment.max_dBFS for segment in segments)
        if peak != float("-inf"):
            gain = -VOICE_PEAK_HEADROOM - peak
            segments = [segment.apply_gain(gain) for segment in segments]
        if intro:
            segments[0] = _music_cue(
                segments[0], music, lead=INTRO_LEAD_MS, fade_out=fade_out_ms, intro=True
            )
        if outro:
            segments[-1] = _music_cue(
                segments[-1],
                music,
                lead=OUTRO_LEAD_MS,
                fade_out=fade_out_ms,
                intro=False,
            )
    audio = AudioSegment.silent(duration=0)
    for segment in segments:
        audio += segment
    return audio
