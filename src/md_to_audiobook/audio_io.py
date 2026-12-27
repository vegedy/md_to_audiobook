"""Read PCM WAV data without temporary files or a decoder subprocess."""

import io
import wave

from pydub import AudioSegment


def read_pcm_wav(data: bytes) -> AudioSegment:
    with wave.open(io.BytesIO(data), "rb") as wav:
        frames = wav.readframes(wav.getnframes())
        width = wav.getsampwidth()
        channels = wav.getnchannels()
        if width not in (1, 2, 3, 4) or channels not in (1, 2):
            raise ValueError("Nur Mono-/Stereo-PCM (8, 16, 24 oder 32 Bit) erlaubt.")
        if len(frames) != wav.getnframes() * width * channels:
            raise ValueError("Unvollständige WAV-Datei.")
        if width == 1:
            # PCM WAV stores 8-bit samples unsigned; AudioSegment uses signed PCM.
            frames = frames.translate(bytes((i + 128) % 256 for i in range(256)))
        return AudioSegment(
            data=frames,
            sample_width=width,
            frame_rate=wav.getframerate(),
            channels=channels,
        )
