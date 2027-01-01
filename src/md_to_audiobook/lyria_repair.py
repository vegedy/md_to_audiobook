"""Explicit, offline repair of an independently verified Lyria PCM payload."""

import argparse
import struct
import tempfile
from pathlib import Path

from md_to_audiobook.audio_io import normalize_generated_wav


def has_doubled_pcm_lengths(clip: bytes) -> bool:
    """Recognize the observed pattern, not proof that the data is complete."""
    if (
        len(clip) < 44
        or clip[:4] != b"RIFF"
        or clip[8:20] != b"WAVEfmt \x10\x00\x00\x00"
        or clip[36:40] != b"data"
    ):
        return False
    data_size = len(clip) - 44
    return (
        struct.unpack_from("<HHIIHH", clip, 20) == (1, 2, 48000, 192000, 4, 16)
        and data_size % 4 == 0
        and 32 * 192000 <= data_size <= 33 * 192000
        and struct.unpack_from("<I", clip, 40)[0] == 2 * data_size
        and struct.unpack_from("<I", clip, 4)[0] == 2 * data_size + 36
    )


def repair_confirmed_lyria_wav(clip: bytes, *, confirm_complete: bool = False) -> bytes:
    """Change only the lengths, after the caller has independently checked completeness.

    A genuinely half-truncated WAV can have exactly the same bytes. This helper
    must never be called automatically, including in the generation/cache path.
    """
    if confirm_complete is not True:
        raise ValueError(
            "Vollständigkeit der PCM-Daten muss unabhängig bestätigt sein."
        )
    if not has_doubled_pcm_lengths(clip):
        raise ValueError("WAV entspricht nicht dem beobachteten Lyria-Längenmuster.")
    data_size = len(clip) - 44
    repaired = (
        clip[:4]
        + struct.pack("<I", data_size + 36)
        + clip[8:40]
        + struct.pack("<I", data_size)
        + clip[44:]
    )
    return normalize_generated_wav(repaired)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--confirm-complete",
        action="store_true",
        help="PCM-Vollständigkeit wurde unabhängig vom fehlerhaften Header geprüft.",
    )
    args = parser.parse_args()
    if not args.confirm_complete:
        parser.error(
            "--confirm-complete ist erforderlich; Header allein reichen nicht."
        )
    try:
        repaired = repair_confirmed_lyria_wav(
            args.source.read_bytes(), confirm_complete=args.confirm_complete
        )
        # Publish only a fully written file, and never replace an existing
        # destination (including one created concurrently). The temporary
        # file is on the destination filesystem, so the hard link is atomic.
        with tempfile.TemporaryDirectory(
            prefix=".lyria-repair-", dir=args.destination.parent
        ) as directory:
            temporary = Path(directory) / "repaired.wav"
            if temporary.write_bytes(repaired) != len(repaired):
                raise OSError("Unvollständige WAV-Ausgabe.")
            args.destination.hardlink_to(temporary)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
