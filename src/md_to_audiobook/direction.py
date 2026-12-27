"""Deterministic, backend-independent direction for the studio mode."""

import re
from dataclasses import dataclass, fields
from typing import Literal

from md_to_audiobook.markdown import BlockKind, StructuredBook, TextBlock

Mode = Literal["plain", "studio"]
# Version the serialized plan independently of the legacy plain manifest.
PLAN_VERSION = 1
INTRO_OUTRO_PAUSE = 2200


@dataclass(frozen=True)
class StudioPauses:
    paragraph_ms: int = 600
    list_item_ms: int = 400
    subheading_ms: int = 1200
    chapter_heading_ms: int = 1500
    chapter_transition_ms: int = 2500

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field.name} muss eine nichtnegative Ganzzahl sein")


DEFAULT_STUDIO_PAUSES = StudioPauses()


@dataclass(frozen=True)
class Speech:
    text: str


@dataclass(frozen=True)
class Pause:
    duration_ms: int


@dataclass(frozen=True)
class TrackPlan:
    elements: tuple[Speech | Pause, ...]

    @property
    def speech_texts(self) -> tuple[str, ...]:
        return tuple(
            element.text for element in self.elements if isinstance(element, Speech)
        )


# Recognize common Arabic/Roman chapter numbering and written DE/EN numbers.
_NUMBER_PREFIX = re.compile(
    r"^(?:\d+(?:[.-]\d+)*(?:[.):\-–—]|\s|$)|[IVXLCDM]+[.):\-–—])"
)
_NAMED_NUMBER = re.compile(
    r"^(?:kapitel|chapter)\s+(?:(?:nr|no)\.?\s+)?(?:"
    r"\d+(?:[.-]\d+)*|[ivxlcdm]+|"
    r"eins|ein|zwei|drei|vier|fünf|sechs|sieben|acht|neun|zehn|elf|zwölf|"
    r"(?:drei|vier|fünf|sech|sieb|acht|neun)zehn|"
    r"(?:(?:ein|zwei|drei|vier|fünf|sechs|sieben|acht|neun)und)?"
    r"(?:zwanzig|dreißig|vierzig|fünfzig|sechzig|siebzig|achtzig|neunzig)|"
    r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
    r")\b",
    re.IGNORECASE,
)
_ORDINAL_CHAPTER = re.compile(
    r"^(?:\d+(?:\.|st|nd|rd|th)|[ivxlcdm]+\.|erstes|zweites|drittes|viertes|fünftes|sechstes|"
    r"siebtes|achtes|neuntes|zehntes|first|second|third|fourth|fifth|sixth|"
    r"seventh|eighth|ninth|tenth)\s+(?:kapitel|chapter)\b",
    re.IGNORECASE,
)


def _language_base(language: str) -> str:
    return language.split("-")[0]


def chapter_announcement(heading: str, number: int, language: str) -> str:
    """Preserve explicit numbering; otherwise number in the selected language."""
    base = _language_base(language)
    if base not in {"de", "en"}:
        return heading
    if (
        _NUMBER_PREFIX.match(heading)
        or _NAMED_NUMBER.match(heading)
        or _ORDINAL_CHAPTER.match(heading)
    ):
        return heading
    prefix = f"{'Kapitel' if base == 'de' else 'Chapter'} {number}"
    return f"{prefix}: {heading}" if heading else prefix


def outro_text(title: str, author: str, language: str) -> str:
    """Use the existing localized closing announcement (neutral fallback)."""
    base = _language_base(language)
    if base == "de":
        return f"Sie hörten: {title}, geschrieben von {author}"
    if base == "en":
        return f"You listened to: {title}, written by {author}"
    return f"{title}. {author}."


def _block_pause(before: TextBlock, after: TextBlock, pauses: StudioPauses) -> int:
    if BlockKind.SUBHEADING in (before.kind, after.kind):
        return pauses.subheading_ms
    if (
        before.kind == after.kind == BlockKind.LIST_ITEM
        and before.list_item_id != after.list_item_id
    ):
        return pauses.list_item_ms
    return pauses.paragraph_ms


def _append_speech(
    elements: list[Speech | Pause], text: str, pause_before: int = 0
) -> None:
    if text:
        if elements and pause_before:
            elements.append(Pause(pause_before))
        elements.append(Speech(text))


def build_studio_plans(
    book: StructuredBook,
    *,
    fallback_title: str,
    author: str,
    language: str,
    pauses: StudioPauses = DEFAULT_STUDIO_PAUSES,
) -> tuple[TrackPlan, ...]:
    """Plan speech and semantic pauses without touching audio, TTS or files."""
    title = book.title or fallback_title
    plans = []
    number = 0
    base = _language_base(language)
    for index, chapter in enumerate(book.chapters):
        elements: list[Speech | Pause] = []

        if index == 0:
            _append_speech(elements, title)

        heading = ""
        if chapter.heading is not None:
            number += 1
            heading = chapter_announcement(chapter.heading, number, language)
        elif book.has_chapters:
            heading = {"de": "Einleitung", "en": "Introduction"}.get(base, "")

        _append_speech(elements, heading, INTRO_OUTRO_PAUSE)
        for block_index, block in enumerate(chapter.blocks):
            if block_index:
                delay = _block_pause(chapter.blocks[block_index - 1], block, pauses)
            elif heading:
                delay = pauses.chapter_heading_ms
            else:
                delay = INTRO_OUTRO_PAUSE
            _append_speech(elements, block.text, delay)

        if index == len(book.chapters) - 1:
            _append_speech(
                elements, outro_text(title, author, language), INTRO_OUTRO_PAUSE
            )
        elif pauses.chapter_transition_ms:
            elements.append(Pause(pauses.chapter_transition_ms))
        plans.append(TrackPlan(tuple(elements)))
    return tuple(plans)
