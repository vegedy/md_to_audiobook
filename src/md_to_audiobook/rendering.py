"""Render speech, semantic silence, and optional intro/outro music."""

from itertools import pairwise

from pydub import AudioSegment, effects

from md_to_audiobook.direction import Pause, TrackPlan
from md_to_audiobook.synthesis import SynthesisBackend

INTRO_LEAD_MS = 4000
OUTRO_LEAD_MS = 300
DUCK_MS = 250
DUCK_WINDOW_MS = 50
DUCK_MARGIN_DB = 14.0
DUCK_STEP_DB = 6.0
DUCK_SILENCE_DB = -60.0
MUSIC_PEAK_HEADROOM = 12.0
VOICE_PEAK_HEADROOM = 6.0


def _fit_music(music: AudioSegment, duration: int) -> AudioSegment:
    """Repeat short motifs with crossfades, then trim to the exact duration."""
    crossfade = min(100, len(music) // 4)
    while len(music) < duration:
        music = music.append(music, crossfade=crossfade)
    return music[:duration]


def _duck_music(
    speech: AudioSegment, bed: AudioSegment
) -> tuple[AudioSegment, float, float]:
    """Apply a continuous gain envelope bounded by each local speech level."""
    windows = [
        (speech[start : start + DUCK_WINDOW_MS], bed[start : start + DUCK_WINDOW_MS])
        for start in range(0, len(speech), DUCK_WINDOW_MS)
    ]
    if not windows:
        return bed.apply_gain(-DUCK_MARGIN_DB), -DUCK_MARGIN_DB, -DUCK_MARGIN_DB

    # Digital silence after the last voiced window is not a speech pause.
    # Let the music recover there, while retaining the stronger ducking in
    # internal pauses (e.g. between synthesis chunks).
    last_voiced = next(
        (index for index in reversed(range(len(windows))) if windows[index][0].rms),
        -1,
    )
    limits = []
    for index, (voice, music) in enumerate(windows):
        if index > last_voiced:
            gain = -DUCK_MARGIN_DB
        elif not voice.rms:
            gain = DUCK_SILENCE_DB
        elif not music.rms:
            gain = -DUCK_MARGIN_DB
        else:
            gain = min(-DUCK_MARGIN_DB, voice.dBFS - music.dBFS - DUCK_MARGIN_DB)
        limits.append(gain)

    # Each window's endpoints are no louder than its own limit. Smooth both
    # directions (look-ahead and release), only by further attenuating music.
    gains = [limits[0]]
    gains.extend(min(left, right) for left, right in pairwise(limits))
    gains.append(limits[-1])
    for index in range(1, len(gains)):
        gains[index] = min(gains[index], gains[index - 1] + DUCK_STEP_DB)
    for index in range(len(gains) - 2, -1, -1):
        gains[index] = min(gains[index], gains[index + 1] + DUCK_STEP_DB)

    data = []
    for (_, music), start_gain, end_gain in zip(
        windows, gains[:-1], gains[1:], strict=True
    ):
        if start_gain == end_gain:
            adjusted = music.apply_gain(start_gain)
        else:
            adjusted = music.fade(
                from_gain=start_gain, to_gain=end_gain, start=0, end=len(music)
            )
        data.append(adjusted.raw_data)
    return (
        AudioSegment(
            data=b"".join(data),
            sample_width=bed.sample_width,
            frame_rate=bed.frame_rate,
            channels=bed.channels,
        ),
        gains[0],
        gains[-1],
    )


def _fade_tail(tail: AudioSegment, end_gain: float) -> AudioSegment:
    """Recover to an audible music level, then fade within the allotted tail."""
    duration = len(tail)
    if not duration:
        return tail
    release = min(DUCK_MS, duration // 2) if end_gain < -DUCK_MARGIN_DB else 0
    if not release:
        return tail.apply_gain(end_gain).fade_out(duration)
    # Match the gain at the speech boundary, without jumping the music level.
    # Even for very quiet final words the fade then starts at the nominal level.
    return tail.fade(
        from_gain=end_gain, to_gain=-DUCK_MARGIN_DB, start=0, duration=release
    ).fade_out(duration - release)


def _music_cue(
    speech: AudioSegment,
    music: AudioSegment,
    *,
    lead: int,
    fade_out: int,
    intro: bool,
) -> AudioSegment:
    # Avoid coarse gain quantization with 8-bit music.
    music = music.set_sample_width(max(2, music.sample_width, speech.sample_width))
    music = effects.normalize(music, headroom=MUSIC_PEAK_HEADROOM)
    bed = _fit_music(music, lead + len(speech) + fade_out)
    under, start_gain, end_gain = _duck_music(speech, bed[lead : lead + len(speech)])
    opening = bed[:lead]
    if intro:
        opening = opening.fade_in(300).fade(
            from_gain=0, to_gain=start_gain, start=lead - DUCK_MS, duration=DUCK_MS
        )
    else:
        opening = opening.apply_gain(start_gain).fade_in(lead)
    middle = speech.overlay(under)
    tail = _fade_tail(bed[lead + len(speech) :], end_gain)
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
