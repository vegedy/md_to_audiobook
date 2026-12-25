import re
import tempfile
from functools import cache
from pathlib import Path

from pydub import AudioSegment, effects

from md_to_audiobook.markdown import parse_markdown
from md_to_audiobook.text import MAX_CHARS, text_to_chunks

INPUT_MD = Path("data/Shortcut Learning in Deep Neural Networks.md")
OUT_DIR = Path("audio_kapitel")

# MODEL_NAME = "tts_models/de/thorsten/tacotron2-DCA"
MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
# MODEL_NAME = "tts_models/de/thorsten/vits"

SILENCE_BETWEEN_CHUNKS = 200  # ms pause between chunks
SPEAKER_WAV = Path(
    "data/christian-brueckner.wav"
)  # Optional: Path to a speaker reference audio file
AUTHOR = "Perplexity AI"


@cache
def get_tts():
    """Load the speech model only when synthesis actually starts."""
    import torch

    # Preserve the legacy XTTS checkpoint loading behavior until issue #3.
    original_torch_load = torch.load

    def custom_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    torch.load = custom_torch_load

    from TTS.api import TTS

    tts = TTS(MODEL_NAME)
    tts.to("cuda")
    return tts


def synthesize_text(text: str) -> AudioSegment:
    chunks = text_to_chunks(text, MAX_CHARS)
    combined = AudioSegment.silent(duration=0)

    for i, chunk in enumerate(chunks, start=1):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
            tmp_path = tmp_wav.name

        get_tts().tts_to_file(
            text=chunk,
            file_path=tmp_path,
            speaker_wav=str(SPEAKER_WAV) if SPEAKER_WAV else None,
            language="de",
        )

        audio = AudioSegment.from_wav(tmp_path)
        if i > 1:
            combined += AudioSegment.silent(duration=SILENCE_BETWEEN_CHUNKS)
        combined += audio

    return combined


def synthesize_chapter(content: str, out_path, prepend=None, append=None):
    combined = synthesize_text(content)

    if prepend is not None:
        combined = (
            prepend + AudioSegment.silent(duration=SILENCE_BETWEEN_CHUNKS) + combined
        )
    if append is not None:
        combined = (
            combined + AudioSegment.silent(duration=SILENCE_BETWEEN_CHUNKS) + append
        )

    combined = effects.normalize(combined, headroom=3.0)

    combined.export(out_path, format="wav")


def load_markdown(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def slugify(title: str) -> str:
    t = title.lower()
    t = re.sub(r"[^a-z0-9äöüß]+", "_", t)
    t = re.sub(r"_+", "_", t).strip("_")
    return t or "kapitel"


def synthesize_chapters(md_path: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    book = parse_markdown(load_markdown(md_path))
    if not book.chapters:
        return []

    print(f"Haupttitel: {book.title}")

    intro = None
    outro = None
    if book.title:
        print("[*] Synthese Intro")
        title_audio = synthesize_text(book.title)
        intro = title_audio + AudioSegment.silent(duration=2000)
        outro_text = f"Sie hörten: {book.title}, geschrieben von {AUTHOR}"
        outro = AudioSegment.silent(duration=2000) + synthesize_text(outro_text)

    wav_paths = []
    total = len(book.chapters)

    for idx, chapter in enumerate(book.chapters, start=1):
        filename = f"{idx:02d}_{slugify(chapter.title)}.wav"
        out_path = out_dir / filename

        print(f"[*] Synthese Kapitel {idx}: {chapter.title}")
        prepend = intro if idx == 1 else None
        append = outro if idx == total else None
        synthesize_chapter(chapter.text, out_path, prepend=prepend, append=append)
        wav_paths.append(out_path)

    return wav_paths


def main():
    wav_files = synthesize_chapters(INPUT_MD, OUT_DIR)
    print("Fertig, Kapitel-WAVs:", wav_files)


if __name__ == "__main__":
    main()
