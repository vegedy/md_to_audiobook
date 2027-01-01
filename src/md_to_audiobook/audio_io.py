"""Read PCM WAV data without temporary files or a decoder subprocess."""

import io
import math
import struct
import sys
import wave
from array import array

from pydub import AudioSegment

_PCM_GUID = bytes.fromhex("0100000000001000800000aa00389b71")
_FLOAT_GUID = bytes.fromhex("0300000000001000800000aa00389b71")


def _wav_parts(data: bytes) -> tuple[bytes, bytes]:
    """Validate the entire RIFF container, including chunks after the audio."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Ungültiges WAV.")
    end = 8 + struct.unpack_from("<I", data, 4)[0]
    if end != len(data):
        raise ValueError("Ungültige WAV-RIFF-Länge.")
    fmt = frames = None
    offset = 12
    while offset < end:
        if offset + 8 > end:
            raise ValueError("Unvollständiger WAV-Chunkheader.")
        kind, size = struct.unpack_from("<4sI", data, offset)
        start = offset + 8
        stop = start + size
        if stop > end:
            raise ValueError("Unvollständiger WAV-Chunk.")
        if kind == b"fmt ":
            if fmt is not None or size < 16:
                raise ValueError("Ungültiger WAV-Formatheader.")
            fmt = data[start:stop]
        elif kind == b"data":
            if fmt is None or frames is not None:
                raise ValueError("Ungültiger WAV-Datenchunk.")
            frames = data[start:stop]
        # RIFF chunks are word-aligned. Accept an unpadded final odd-sized
        # data chunk as written by Python's wave module (e.g. 8-bit mono),
        # but never missing declared sample bytes or padding between chunks.
        offset = stop if stop == end and kind == b"data" else stop + size % 2
        if offset > end:
            raise ValueError("Unvollständiges WAV-Padding.")
    if fmt is None or frames is None:
        raise ValueError("WAV-Format- oder Datenchunk fehlt.")
    return fmt, frames


def _wav_samples(data: bytes) -> tuple[int, int, int, int, bytes]:
    fmt, frames = _wav_parts(data)
    tag, channels, rate, byte_rate, alignment, bits = struct.unpack_from("<HHIIHH", fmt)
    if tag == 0xFFFE:  # WAVE_FORMAT_EXTENSIBLE
        if len(fmt) < 40:
            raise ValueError("Unvollständiger extensibler WAV-Formatheader.")
        extension_size, valid_bits = struct.unpack_from("<HH", fmt, 16)
        if extension_size < 22 or 18 + extension_size > len(fmt):
            raise ValueError("Ungültiger extensibler WAV-Formatheader.")
        subtype = fmt[24:40]
        if subtype == _PCM_GUID and 0 < valid_bits <= bits:
            tag = 1
        elif subtype == _FLOAT_GUID and valid_bits == bits == 32:
            tag = 3
        else:
            raise ValueError("Ungültiges extensibles WAV-Format.")
    if rate <= 0:
        raise ValueError("Ungültige WAV-Samplerate.")
    if channels not in (1, 2) or not (
        (tag == 1 and bits in (8, 16, 24, 32)) or (tag == 3 and bits == 32)
    ):
        raise ValueError("Nur Mono-/Stereo-Integer-PCM oder IEEE-Float32-WAV erlaubt.")
    width = bits // 8
    if (
        alignment != channels * width
        or byte_rate != rate * alignment
        or len(frames) % alignment
    ):
        raise ValueError("Ungültige WAV-Frameausrichtung oder Datenlänge.")
    return tag, rate, width, channels, frames


def read_pcm_wav(data: bytes) -> AudioSegment:
    tag, rate, width, channels, frames = _wav_samples(data)
    if tag != 1:
        raise ValueError("Nur Integer-PCM-WAV erlaubt.")
    if width == 1:
        # PCM WAV stores 8-bit samples unsigned; AudioSegment uses signed PCM.
        frames = frames.translate(bytes((i + 128) % 256 for i in range(256)))
    return AudioSegment(
        data=frames,
        sample_width=width,
        frame_rate=rate,
        channels=channels,
    )


def normalize_generated_wav(data: bytes) -> bytes:
    """Convert generated IEEE float32 WAV to PCM16; preserve valid integer PCM.

    Stable Audio's CLI saves float32 tensors through torchaudio. Depending on
    the installed audio backend, the WAV can use float rather than integer PCM.
    This adapter keeps the cache/renderer PCM-only without requiring FFmpeg.
    """
    tag, rate, _, channels, frames = _wav_samples(data)
    if tag == 1:
        return data
    samples = array("f")
    samples.frombytes(frames)
    if sys.byteorder != "little":
        samples.byteswap()
    if not all(map(math.isfinite, samples)):
        raise ValueError("Generiertes WAV enthält ungültige Samples.")
    converted = array(
        "h", (round(max(-1.0, min(1.0, sample)) * 32767) for sample in samples)
    )
    if sys.byteorder != "little":
        converted.byteswap()
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(converted.tobytes())
    return output.getvalue()
