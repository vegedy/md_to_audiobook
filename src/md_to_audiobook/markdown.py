"""Parse Markdown into a book of readable, non-empty chapters."""

import re
from dataclasses import dataclass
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
    sections: list[tuple[str | None, str]] = []
    blocks: list[str] = []
    has_chapters = False
    reference_level = None

    def flush() -> None:
        if blocks:
            sections.append((chapter_title, "\n\n".join(blocks)))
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
                if heading.casefold().rstrip(":") in _REFERENCE_HEADINGS:
                    reference_level = level
                elif level == 1 and title is None:
                    title = heading or None
                elif level == 2:
                    flush()
                    chapter_title = heading or "Kapitel"
                    has_chapters = True
                elif heading:
                    blocks.append(heading)
            i += 3  # heading_open, inline, heading_close
            continue

        if reference_level is None:
            text = ""
            if token.type == "inline":
                text = _inline_text(token.children or [])
            elif token.type == "html_block":
                html = _HTMLText()
                html.feed(token.content)
                html.close()
                text = " ".join(" ".join(html.parts).split())
            # Fenced and indented code blocks, images and rules add no text.
            if text:
                blocks.append(text)
        i += 1

    flush()
    fallback_title = "Einleitung" if has_chapters else title or "Inhalt"
    return Book(
        title=title,
        chapters=tuple(
            Chapter(chapter_title or fallback_title, text)
            for chapter_title, text in sections
        ),
    )
