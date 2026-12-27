"""Render a speech/pause plan using the selected synthesis backend."""

from pydub import AudioSegment

from md_to_audiobook.direction import Pause, TrackPlan
from md_to_audiobook.synthesis import SynthesisBackend


def render_track(plan: TrackPlan, synthesizer: SynthesisBackend) -> AudioSegment:
    audio = AudioSegment.silent(duration=0)
    for element in plan.elements:
        if isinstance(element, Pause):
            audio += AudioSegment.silent(duration=element.duration_ms)
        else:
            audio += synthesizer.synthesize(element.text)
    return audio
