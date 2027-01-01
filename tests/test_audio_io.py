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


def _float_wav(samples, extensible=False):
    import struct

    fmt = struct.pack("<HHIIHH", 0xFFFE if extensible else 3, 1, 8000, 32000, 4, 32)
    if extensible:
        fmt += struct.pack("<HHI", 22, 32, 0) + bytes.fromhex(
            "0300000000001000800000aa00389b71"
        )
    data = struct.pack("<" + "f" * len(samples), *samples)
    chunks = (
        b"fmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<I", len(data))
        + data
    )
    return b"RIFF" + struct.pack("<I", len(chunks) + 4) + b"WAVE" + chunks


@pytest.mark.parametrize("extensible", [False, True])
def test_generated_float_wav_conversion(extensible):
    from md_to_audiobook.audio_io import normalize_generated_wav

    data = _float_wav([0.0, 0.5, -0.5, 1.1, -1.1], extensible=extensible)
    result = normalize_generated_wav(data)
    wav = read_pcm_wav(result)
    assert wav.sample_width == 2 and wav.channels == 1 and wav.frame_rate == 8000
    assert list(wav.get_array_of_samples()) == [0, 16384, -16384, 32767, -32767]
    assert normalize_generated_wav(result) == result


@pytest.mark.parametrize(
    "data", [_float_wav([float("nan")]), _float_wav([0.5])[:-1], b"bad"]
)
def test_generated_float_wav_rejects_bad_data(data):
    from md_to_audiobook.audio_io import normalize_generated_wav

    with pytest.raises(ValueError):
        normalize_generated_wav(data)


@pytest.mark.parametrize("extensible", [False, True])
def test_invalid_sample_rate_in_integer_pcm(extensible):
    from md_to_audiobook.audio_io import normalize_generated_wav

    data = bytearray(_wav(2, 1, extensible=extensible))
    struct.pack_into("<II", data, data.index(b"fmt ") + 12, 0, 0)
    with pytest.raises(ValueError, match="Samplerate"):
        read_pcm_wav(bytes(data))
    with pytest.raises(ValueError):
        normalize_generated_wav(bytes(data))


@pytest.mark.parametrize(
    "kind",
    [
        "riff-long",
        "riff-short",
        "data-long",
        "partial-frame",
        "alignment",
        "byte-rate",
        "trailing-chunk",
        "duplicate-data",
        "missing-pad",
    ],
)
@pytest.mark.parametrize("extensible", [False, True])
def test_pcm_checks_all_declared_sizes_and_frame_alignment(kind, extensible):
    from md_to_audiobook.audio_io import normalize_generated_wav

    data = bytearray(_wav(2, 2, extensible=extensible))
    fmt = data.index(b"fmt ")
    pos = data.index(b"data")
    if kind == "riff-long":
        struct.pack_into("<I", data, 4, len(data) - 8 + 200)
    elif kind == "riff-short":
        struct.pack_into("<I", data, 4, len(data) - 9)
    elif kind == "data-long":
        # The old wave reader rounded away this missing declared byte.
        struct.pack_into("<I", data, pos + 4, len(data) - pos - 7)
        struct.pack_into("<I", data, 4, len(data) - 7)
    elif kind == "partial-frame":
        data += b"x"
        struct.pack_into("<I", data, pos + 4, len(data) - pos - 8)
        struct.pack_into("<I", data, 4, len(data) - 8)
    elif kind == "alignment":
        struct.pack_into("<H", data, fmt + 20, 2)
    elif kind == "byte-rate":
        struct.pack_into("<I", data, fmt + 16, 1)
    elif kind == "trailing-chunk":
        data += b"JUNK" + struct.pack("<I", 8) + b"abc"
        struct.pack_into("<I", data, 4, len(data) - 8)
    elif kind == "duplicate-data":
        data += b"data" + struct.pack("<I", 4) + b"abcd"
        struct.pack_into("<I", data, 4, len(data) - 8)
    else:
        # Missing padding between the odd-length JUNK chunk and fmt.
        del data[23:24]
        struct.pack_into("<I", data, 4, len(data) - 8)
    with pytest.raises(ValueError):
        read_pcm_wav(bytes(data))
    with pytest.raises(ValueError):
        normalize_generated_wav(bytes(data))


def test_valid_trailing_metadata_is_preserved():
    from md_to_audiobook.audio_io import normalize_generated_wav

    original = _wav(2, 2, extensible=True)
    data = bytearray(original + b"JUNK" + struct.pack("<I", 3) + b"abc\0")
    struct.pack_into("<I", data, 4, len(data) - 8)
    assert read_pcm_wav(bytes(data)).raw_data == read_pcm_wav(original).raw_data
    assert normalize_generated_wav(bytes(data)) == data


def test_odd_final_data_chunk_from_standard_library_wave():
    import wave

    from md_to_audiobook.audio_io import normalize_generated_wav

    with BytesIO() as file:
        with wave.open(file, "wb") as writer:
            writer.setparams((1, 1, 8000, 0, "NONE", "not compressed"))
            writer.writeframes(b"\x00\x80\xff")
        data = file.getvalue()
    assert read_pcm_wav(data).raw_data == b"\x80\x00\x7f"
    assert normalize_generated_wav(data) == data
