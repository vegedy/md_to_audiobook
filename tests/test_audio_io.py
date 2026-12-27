"""Portable integer PCM WAV decoding, including extensible headers."""

import struct
from io import BytesIO

import pytest
from pydub import AudioSegment
from pydub.generators import Sine

from md_to_audiobook.audio_io import read_pcm_wav
from md_to_audiobook.music import load_music

PCM_GUID = bytes.fromhex("0100000000001000800000aa00389b71")
FLOAT_GUID = bytes.fromhex("0300000000001000800000aa00389b71")


def _wav(width, channels, *, extensible, subtype=PCM_GUID):
    # A deterministic PCM signal in the requested container width.
    frames = b"".join(
        int(value * (1 << (8 * width - 2))).to_bytes(width, "little", signed=width != 1)
        for value in (0, 1, 0, 1) * 400 * channels
    )
    rate = 8000
    fmt = struct.pack(
        "<HHIIHH",
        0xFFFE if extensible else 1,
        channels,
        rate,
        rate * width * channels,
        width * channels,
        8 * width,
    )
    if extensible:
        fmt += struct.pack("<HHI", 22, 8 * width, 0) + subtype
    # Include odd-length metadata before fmt to exercise padding.
    body = (
        b"WAVEJUNK"
        + struct.pack("<I", 3)
        + b"abc\0"
        + b"fmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<I", len(frames))
        + frames
    )
    return b"RIFF" + struct.pack("<I", len(body)) + body


@pytest.mark.parametrize("width", [1, 2, 3, 4])
@pytest.mark.parametrize("channels", [1, 2])
def test_extensible_pcm_matches_classic_pcm(width, channels, tmp_path):
    classic = read_pcm_wav(_wav(width, channels, extensible=False))
    data = _wav(width, channels, extensible=True)
    path = tmp_path / "motif.wav"
    path.write_bytes(data)
    asset = load_music(path)
    assert asset.audio.raw_data == classic.raw_data
    assert asset.audio.channels == channels
    assert asset.audio.frame_rate == 8000
    assert asset.audio.sample_width == (4 if width == 3 else width)
    assert len(asset.audio) == 200
    assert path.read_bytes() == data


@pytest.mark.parametrize("kind", ["float", "truncated", "header"])
def test_invalid_extensible_pcm_is_rejected(kind, tmp_path):
    data = _wav(
        3, 2, extensible=True, subtype=FLOAT_GUID if kind == "float" else PCM_GUID
    )
    if kind == "truncated":
        data = data[:-3]
    elif kind == "header":
        data = data[: data.index(b"fmt ") + 8 + 30]
    path = tmp_path / "invalid.wav"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="Musikdatei"):
        load_music(path)


def test_unsigned_8bit_pcm_roundtrip():
    original = Sine(250).to_audio_segment(duration=200).set_sample_width(1)
    with BytesIO() as wav:
        original.export(wav, format="wav")
        decoded = read_pcm_wav(wav.getvalue())
    assert decoded.raw_data == original.raw_data
    assert isinstance(decoded, AudioSegment)
