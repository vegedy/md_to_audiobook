"""Read PCM WAV data without temporary files or a decoder subprocess."""

import io
import math
import struct
import sys
import wave
from array import array

from pydub import AudioSegment

_PCM_GUID = bytes.fromhex("0100000000001000800000aa00389b71")


def _pcm_stream(data: bytes) -> io.BytesIO:
    """Expose extensible integer PCM as classic PCM, also on Python 3.11."""
    stream = io.BytesIO(data)
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return stream  # Let wave report the invalid header.

    # A fmt chunk may be preceded by metadata; RIFF chunks are word-aligned.
    offset = 12
    while offset + 8 <= len(data):
        kind, size = struct.unpack_from("<4sI", data, offset)
        start = offset + 8
        if kind == b"fmt ":
            if size < 2 or start + size > len(data):
                raise ValueError("Unvollständiger WAV-Formatheader.")
            tag = struct.unpack_from("<H", data, start)[0]
            if tag == 0xFFFE:  # WAVE_FORMAT_EXTENSIBLE
                if size < 40:
                    raise ValueError("Unvollständiger extensibler WAV-Formatheader.")
                extension_size, valid_bits = struct.unpack_from("<HH", data, start + 16)
                bits = struct.unpack_from("<H", data, start + 14)[0]
                if (
                    extension_size < 22
                    or 18 + extension_size > size
                    or not 0 < valid_bits <= bits
                    or data[start + 24 : start + 40] != _PCM_GUID
                ):
                    raise ValueError("Ungültiges extensibles PCM-WAV-Format.")
                # The sample container, alignment and data are unchanged. Only
                # the format tag needs translating for the older wave reader.
                stream.seek(start)
                stream.write(b"\x01\x00")
                stream.seek(0)
            break
        offset = start + size + size % 2
    return stream


def read_pcm_wav(data: bytes) -> AudioSegment:
    with wave.open(_pcm_stream(data), "rb") as wav:
        rate = wav.getframerate()
        if rate <= 0:
            raise ValueError("Ungültige WAV-Samplerate.")
        width = wav.getsampwidth()
        channels = wav.getnchannels()
        if width not in (1, 2, 3, 4) or channels not in (1, 2):
            raise ValueError("Nur Mono-/Stereo-PCM (8, 16, 24 oder 32 Bit) erlaubt.")
        frames = wav.readframes(wav.getnframes())
        if len(frames) != wav.getnframes() * width * channels:
            raise ValueError("Unvollständige WAV-Datei.")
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
    try:
        read_pcm_wav(data)
        return data
    except (ValueError, EOFError, wave.Error):
        pass

    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Ungültiges generiertes WAV.")
    end = 8 + struct.unpack_from("<I", data, 4)[0]
    if end > len(data):
        raise ValueError("Unvollständiges generiertes WAV.")
    fmt = frames = None
    offset = 12
    while offset + 8 <= end:
        kind, size = struct.unpack_from("<4sI", data, offset)
        start = offset + 8
        if start + size > end:
            raise ValueError("Unvollständiges generiertes WAV.")
        if kind == b"fmt ":
            fmt = data[start : start + size]
        elif kind == b"data":
            frames = data[start : start + size]
        offset = start + size + size % 2

    if fmt is None or len(fmt) < 16 or frames is None:
        raise ValueError("Ungültiges generiertes WAV.")
    tag, channels, rate, byte_rate, alignment, bits = struct.unpack_from("<HHIIHH", fmt)
    # WAVE_FORMAT_EXTENSIBLE with KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.
    if tag == 0xFFFE and len(fmt) >= 40:
        extension_size, valid_bits = struct.unpack_from("<HH", fmt, 16)
        if (
            extension_size >= 22
            and 18 + extension_size <= len(fmt)
            and valid_bits == 32
            and fmt[24:40] == b"\x03" + _PCM_GUID[1:]
        ):
            tag = 3
    if (
        tag != 3
        or bits != 32
        or channels not in (1, 2)
        or rate <= 0
        or alignment != channels * 4
        or byte_rate != rate * alignment
        or len(frames) % alignment
    ):
        raise ValueError("Nur Integer-PCM oder IEEE-Float32-WAV werden unterstützt.")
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
