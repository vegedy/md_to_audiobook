"""Parse Markdown into a book of readable, non-empty chapters."""

import re
from dataclasses import dataclass
from enum import StrEnum
from html.parser import HTMLParser

from markdown_it import MarkdownIt
from markdown_it.token import Token
from mdit_py_plugins.footnote import footnote_plugin


@dataclass(frozen=True)
class Chapter:
    title: str
    text: str


@dataclass(frozen=True)
class Book:
    title: str | None
    chapters: tuple[Chapter, ...]


class BlockKind(StrEnum):
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    SUBHEADING = "subheading"
    TABLE_CELL = "table_cell"
    TEXT = "text"


@dataclass(frozen=True)
class TextBlock:
    kind: BlockKind
    text: str
    # Paragraphs within one (possibly nested) list item share an identity.
    list_item_id: int | None = None


@dataclass(frozen=True)
class StructuredChapter:
    title: str
    # None denotes a preamble or a document without H2, not an actual heading.
    heading: str | None
    blocks: tuple[TextBlock, ...]

    @property
    def text(self) -> str:
        return "\n\n".join(block.text for block in self.blocks)


@dataclass(frozen=True)
class StructuredBook:
    title: str | None
    chapters: tuple[StructuredChapter, ...]
    has_chapters: bool


_REFERENCE_HEADINGS = {
    "references",
    "bibliography",
    "works cited",
    "sources",
    "quellen",
    "quellenangaben",
    "quellenverzeichnis",
    "literatur",
    "literaturverzeichnis",
}

# Numeric citations, including lists and ranges; literal inline code is exempt.
_CITATION_LABEL = r"\d+(?:\s*[,;–-]\s*\d+)*"
_CITATION = re.compile(rf"\[{_CITATION_LABEL}\]")
_CITATION_LINK = re.compile(rf"(?:{_CITATION_LABEL}|\^[^\s\[\]]+)")


class _HTMLText(HTMLParser):
    """Keep the text of raw HTML blocks, but not embedded code or scripts."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.hidden_tag: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.hidden_tag is None and tag in {"pre", "script", "style"}:
            self.hidden_tag = tag

    def handle_endtag(self, tag: str) -> None:
        if tag == self.hidden_tag:
            self.hidden_tag = None

    def handle_data(self, data: str) -> None:
        if self.hidden_tag is None:
            self.parts.append(data)


def _visible_text(tokens: list[Token]) -> str:
    """Collect visible text without markup, link destinations or citations."""
    parts = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.type == "link_open":
            end = i + 1
            while tokens[end].type != "link_close":
                end += 1
            label = _visible_text(tokens[i + 1 : end])
            if not _CITATION_LINK.fullmatch(label.strip()):
                parts.append(label)
            i = end
        elif token.type == "text":
            parts.append(_CITATION.sub("", token.content))
        elif token.type == "code_inline":
            parts.append(token.content)
        elif token.type in {"softbreak", "hardbreak"}:
            parts.append(" ")
        i += 1

    return "".join(parts)


def _inline_text(tokens: list[Token]) -> str:
    # Keep spacing across formatting tokens: e.g. **CNN**s means CNNs.
    text = " ".join(_visible_text(tokens).split())
    return re.sub(r" (?=[,.;:!?])", "", text)


def parse_markdown(markdown: str) -> Book:
    """Preserve the original public, plain-text representation."""
    book = parse_structured_markdown(markdown)
    return Book(
        book.title,
        tuple(Chapter(chapter.title, chapter.text) for chapter in book.chapters),
    )


def parse_structured_markdown(markdown: str) -> StructuredBook:
    """Use top-level H1/H2 headings as book/chapter boundaries.

    Introductory text becomes an "Einleitung" chapter when H2 chapters exist.
    Without H2, all readable content forms one chapter. The first H1 is the
    book title; further headings are kept as text unless they start a chapter.
    """
    parser = (
        MarkdownIt("commonmark")
        .enable("table")
        .use(footnote_plugin, always_match_refs=True)
    )
    tokens = parser.parse(markdown.lstrip("\ufeff"))

    title = None
    chapter_title = None
    sections: list[tuple[str | None, tuple[TextBlock, ...]]] = []
    blocks: list[TextBlock] = []
    has_chapters = False
    reference_level = None
    list_items: list[int] = []
    list_item_id = 0

    def flush() -> None:
        if blocks:
            sections.append((chapter_title, tuple(blocks)))
            blocks.clear()

    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.type == "footnote_block_open":
            # The footnote plugin appends all definition bodies at the end.
            break

        if token.type == "heading_open" and token.level == 0:
            level = int(token.tag[1:])
            if reference_level is not None and level <= reference_level:
                reference_level = None
            if reference_level is None:
                heading = _inline_text(tokens[i + 1].children or [])
                if level == 1 and title is None:
                    title = heading or None
                elif heading.casefold().rstrip(":") in _REFERENCE_HEADINGS:
                    reference_level = level
                elif level == 2:
                    flush()
                    chapter_title = heading
                    has_chapters = True
                elif heading:
                    blocks.append(TextBlock(BlockKind.SUBHEADING, heading))
            i += 3  # heading_open, inline, heading_close
            continue

        # Track nesting and item identity even inside omitted reference sections.
        if token.type == "list_item_open":
            list_item_id += 1
            list_items.append(list_item_id)
        elif token.type == "list_item_close":
            list_items.pop()

        if reference_level is None:
            text = ""
            kind = BlockKind.TEXT
            if token.type == "inline":
                text = _inline_text(token.children or [])
                parent = tokens[i - 1].type
                if parent == "heading_open":
                    kind = BlockKind.SUBHEADING
                elif parent in {"th_open", "td_open"}:
                    kind = BlockKind.TABLE_CELL
                elif parent == "paragraph_open":
                    kind = BlockKind.LIST_ITEM if list_items else BlockKind.PARAGRAPH
            elif token.type == "html_block":
                html = _HTMLText()
                html.feed(token.content)
                html.close()
                text = " ".join(" ".join(html.parts).split())
            # Fenced and indented code blocks, images and rules add no text.
            if text:
                item = list_items[-1] if kind == BlockKind.LIST_ITEM else None
                blocks.append(TextBlock(kind, text, item))
        i += 1

    flush()
    fallback_title = "Einleitung" if has_chapters else title or "Inhalt"
    return StructuredBook(
        title=title,
        chapters=tuple(
            StructuredChapter(
                title=fallback_title if heading is None else heading or "Kapitel",
                heading=heading,
                blocks=blocks,
            )
            for heading, blocks in sections
        ),
        has_chapters=has_chapters,
    )
