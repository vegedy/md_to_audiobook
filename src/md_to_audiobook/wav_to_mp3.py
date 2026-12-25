"""Compatibility entry point for direct MP3 generation from Markdown."""

from md_to_audiobook import md_to_wav


def main() -> None:
    md_to_wav.main(output_format="mp3")


if __name__ == "__main__":
    main()
