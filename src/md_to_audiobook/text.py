"""Normalize spoken text and split it into bounded TTS chunks."""

import re

from pysbd import Segmenter

MAX_CHARS = 250


ABBREVIATIONS = [
    (re.compile(r"\bz\.\s*B\."), "zum Beispiel"),
    (re.compile(r"\bbzw\."), "beziehungsweise"),
    (re.compile(r"\bDr\."), "Doktor"),
    (re.compile(r"\bProf\."), "Professor"),
    (re.compile(r"\bca\."), "circa"),
    (re.compile(r"\betc\."), "et cetera"),
    (re.compile(r"\bd\.\s*h\."), "das heißt"),
    (re.compile(r"\bu\.\s*a\."), "unter anderem"),
    (re.compile(r"\bvgl\."), "vergleiche"),
    (re.compile(r"\bggf\."), "gegebenenfalls"),
    (re.compile(r"\bz\.\s*Z\."), "zur Zeit"),
    (re.compile(r"\bs\."), "siehe"),
    (re.compile(r"\bNr\."), "Nummer"),
    (re.compile(r"\binkl\."), "inklusive"),
    (re.compile(r"\bexkl\."), "exklusive"),
    (re.compile(r"\bMio\."), "Millionen"),
    (re.compile(r"\bMrd\."), "Milliarden"),
    (re.compile(r"\bod\."), "oder"),
    (re.compile(r"\bsog\."), "sogenannt"),
    (re.compile(r"\busw\."), "und so weiter"),
    (re.compile(r"\bz\.\s*T\."), "zum Teil"),
]


def normalize_text(text: str) -> str:
    text = text.replace("\u2013", ",")
    text = text.replace("\u2014", ",")
    text = text.replace("\u2026", "...")
    for pattern, replacement in ABBREVIATIONS:
        text = pattern.sub(replacement, text)
    text = re.sub(r",\s*,", ",", text)
    text = re.sub(r"\s+,", ",", text)
    text = re.sub(r",\s+", ", ", text)
    return "\n".join(" ".join(line.split()) for line in text.splitlines()).strip()


def expand_abbreviations(text: str) -> str:
    text = re.sub(
        r"\b([A-ZÄÖÜ]{2,5})(s)?\b",
        lambda m: " ".join(m.group(1)) + (f" {m.group(2)}" if m.group(2) else ""),
        text,
    )
    return text


def split_long_sentence(sentence: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Prefer word boundaries; hard-split words longer than the limit."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive")

    sentence = " ".join(sentence.split())
    chunks = []
    start = 0
    while start < len(sentence):
        end = min(start + max_chars, len(sentence))
        if end < len(sentence) and sentence[end] != " ":
            boundary = sentence.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunks.append(sentence[start:end])
        start = end
        if sentence[start : start + 1] == " ":
            start += 1
    return chunks


def normalized_sentences(text: str, *, language: str = "de") -> list[str]:
    """Normalize before sentence segmentation."""
    normalized = (
        expand_abbreviations(normalize_text(text))
        if language == "de"
        else " ".join(text.split())
    )
    if not normalized:
        return []

    try:
        segmenter = Segmenter(language=language.split("-")[0], clean=False)
    except (ValueError, KeyError):
        # XTTS supports languages for which pySBD has no sentence model.
        sentences = [normalized]
    else:
        sentences = segmenter.segment(normalized)
    # Fall back to the original normalized text if sentence detection cannot
    # reproduce it exactly (e.g. unexpected special characters).
    if "".join(sentences) != normalized:
        sentences = [normalized]

    return sentences


def text_to_chunks(
    text: str, max_chars: int = MAX_CHARS, *, language: str = "de"
) -> list[str]:
    """Normalize before segmentation and retain every non-whitespace character."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    return [
        chunk
        for sentence in normalized_sentences(text, language=language)
        for chunk in split_long_sentence(sentence, max_chars)
    ]
