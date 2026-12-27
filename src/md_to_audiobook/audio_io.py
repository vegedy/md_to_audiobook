"""Read PCM WAV data without temporary files or a decoder subprocess."""

import io
import struct
import wave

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
