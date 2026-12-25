"""Compatibility entry point; edit the settings below until issue #4."""

from pathlib import Path

from md_to_audiobook.pipeline import DEFAULT_AUTHOR, AudioFormat, generate_audiobook
from md_to_audiobook.synthesis import Device

INPUT_MD = Path("data/Shortcut Learning in Deep Neural Networks.md")
OUT_DIR = Path("audio_kapitel")
SPEAKER_WAV = Path("data/christian-brueckner.wav")
AUTHOR = DEFAULT_AUTHOR
DEVICE: Device = "auto"
OUTPUT_FORMAT: AudioFormat = "wav"


def synthesize_chapters(
    md_path: Path, out_dir: Path, *, output_format: AudioFormat = "wav"
) -> list[Path]:
    return generate_audiobook(
        md_path,
        out_dir,
        output_format=output_format,
        author=AUTHOR,
        speaker_wav=SPEAKER_WAV,
        device=DEVICE,
    )


def main(output_format: AudioFormat = OUTPUT_FORMAT) -> None:
    paths = synthesize_chapters(INPUT_MD, OUT_DIR, output_format=output_format)
    print("Fertig, Kapitel:", paths)


if __name__ == "__main__":
    main()
