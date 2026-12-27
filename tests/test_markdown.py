import textwrap

import pytest

from md_to_audiobook.markdown import Book, Chapter, parse_markdown


def parse(markdown: str) -> Book:
    return parse_markdown(textwrap.dedent(markdown).strip())


def test_title_introduction_and_chapter_boundaries():
    book = parse("""
        # **Ein Buch**

        Hier beginnt die Einleitung.

        ## Erstes Kapitel

        Erster Absatz.

        ### Unterkapitel

        Zweiter Absatz.

        ## Zweites Kapitel

        Letzter Absatz.
        """)
    assert book == Book(
        "Ein Buch",
        (
            Chapter("Einleitung", "Hier beginnt die Einleitung."),
            Chapter(
                "Erstes Kapitel", "Erster Absatz.\n\nUnterkapitel\n\nZweiter Absatz."
            ),
            Chapter("Zweites Kapitel", "Letzter Absatz."),
        ),
    )


def test_code_and_quoted_headings_do_not_create_chapters():
    book = parse("""
        # Buch

        ## Kapitel

        Vor Code.

        ```markdown
        # Falscher Titel
        ## Falsches Kapitel
        ```

        ~~~python
        # Weiterer Code
        ~~~

            ## Eingerückter Code

        > ## Zitatüberschrift
        > Text im Zitat.

        Nach Code.
        """)
    assert book == Book(
        "Buch",
        (
            Chapter(
                "Kapitel",
                "Vor Code.\n\nZitatüberschrift\n\nText im Zitat.\n\nNach Code.",
            ),
        ),
    )


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        (
            "# Buch\n\nAbsatz.\n\n### Detail\n\nNoch etwas.",
            Book("Buch", (Chapter("Buch", "Absatz.\n\nDetail\n\nNoch etwas."),)),
        ),
        (
            "Text ohne Überschrift.",
            Book(None, (Chapter("Inhalt", "Text ohne Überschrift."),)),
        ),
        (
            "Text vor H1.\n\n# Buch\n\nText danach.",
            Book("Buch", (Chapter("Buch", "Text vor H1.\n\nText danach."),)),
        ),
        (
            "Buchtitel\n=========\n\nKapitel\n-------\n\nText.",
            Book("Buchtitel", (Chapter("Kapitel", "Text."),)),
        ),
        (
            "# Buch\n\n## Leer\n\n## Inhalt\n\nText.\n\n## Leer",
            Book("Buch", (Chapter("Inhalt", "Text."),)),
        ),
        (
            "# Literatur\n\nEin Text über Literatur.",
            Book("Literatur", (Chapter("Literatur", "Ein Text über Literatur."),)),
        ),
        (
            (
                "# Quellen\n\nEinleitung.\n\n## Geschichte\n\nText.\n\n"
                "# Literaturverzeichnis\n\nNicht lesen."
            ),
            Book(
                "Quellen",
                (Chapter("Einleitung", "Einleitung."), Chapter("Geschichte", "Text.")),
            ),
        ),
        ("# Buch", Book("Buch", ())),
        ("\n\n", Book(None, ())),
        ("# Buch\n\n## Leer\n\n```\ncode\n```\n\n[^1]\n\n---", Book("Buch", ())),
    ],
)
def test_book_variants(markdown, expected):
    assert parse_markdown(markdown) == expected


def test_references_are_omitted_but_link_labels_and_prose_remain():
    book = parse("""
        # Titel

        ## Kapitel

        Ein [**wichtiger** Link](https://example.org) und [ein Referenzlink][web].
        Das gilt[^1][^undefiniert] [2, 3] [4–6] [7](https://example.org)[^8](https://example.org).

        **CNN**s, `arr[1]`, [Notiz] und <em>HTML-Text</em> bleiben.

        ![Bildbeschreibung](bild.png)

        [web]: https://example.org/andere-seite

        [^1]: Dieser Quellentext wird nicht gelesen.
            Auch nicht seine Fortsetzung.

        ### Quellen

        1. [Quelle](https://example.org)

        #### Unterabschnitt

        Quellendetails.

        ## Fortsetzung

        Weiterer Fließtext.

        ## References

        1. [Literatur](https://example.org)
        """)
    assert book == Book(
        "Titel",
        (
            Chapter(
                "Kapitel",
                "Ein wichtiger Link und ein Referenzlink. Das gilt.\n\n"
                "CNNs, arr[1], [Notiz] und HTML-Text bleiben.",
            ),
            Chapter("Fortsetzung", "Weiterer Fließtext."),
        ),
    )


def test_lists_tables_and_html_preserve_readable_content():
    book = parse("""
        - Liste eins
        - Liste zwei

        | Spalte A | Spalte B |
        | --- | --- |
        | Erste Zelle | Zweite Zelle |

        <div>Text im HTML-Block.</div>
        """)
    assert book.chapters[0].text.split("\n\n") == [
        "Liste eins",
        "Liste zwei",
        "Spalte A",
        "Spalte B",
        "Erste Zelle",
        "Zweite Zelle",
        "Text im HTML-Block.",
    ]


def test_structured_blocks_preserve_plain_projection():
    from md_to_audiobook.markdown import BlockKind, TextBlock, parse_structured_markdown

    markdown = textwrap.dedent("""
        # Book

        Preamble.

        ## Empty

        ```python
        print("not spoken")
        ```

        ## Real chapter

        Paragraph [1] [link](https://example.org)[^note].

        ### Detail

        - First item
          - Nested item
        - Last item

        > ## Quoted heading
        > Quoted text.

        | A | B |
        | --- | --- |
        | One | Two |

        <div>HTML text.</div>

        ### Sources

        1. Omitted source.

        [^note]: Omitted footnote.
        """)
    plain = parse_markdown(markdown)
    book = parse_structured_markdown(markdown)

    assert book.title == plain.title == "Book"
    assert book.has_chapters
    assert [chapter.heading for chapter in book.chapters] == [None, "Real chapter"]
    assert (
        tuple(Chapter(chapter.title, chapter.text) for chapter in book.chapters)
        == plain.chapters
    )
    assert book.chapters[1].blocks == (
        TextBlock(BlockKind.PARAGRAPH, "Paragraph link."),
        TextBlock(BlockKind.SUBHEADING, "Detail"),
        TextBlock(BlockKind.LIST_ITEM, "First item", 1),
        TextBlock(BlockKind.LIST_ITEM, "Nested item", 2),
        TextBlock(BlockKind.LIST_ITEM, "Last item", 3),
        TextBlock(BlockKind.SUBHEADING, "Quoted heading"),
        TextBlock(BlockKind.PARAGRAPH, "Quoted text."),
        TextBlock(BlockKind.TABLE_CELL, "A"),
        TextBlock(BlockKind.TABLE_CELL, "B"),
        TextBlock(BlockKind.TABLE_CELL, "One"),
        TextBlock(BlockKind.TABLE_CELL, "Two"),
        TextBlock(BlockKind.TEXT, "HTML text."),
    )


def test_structured_book_distinguishes_unnamed_h2_from_no_h2():
    from md_to_audiobook.markdown import parse_structured_markdown

    book = parse_structured_markdown("# Book\n\n##\n\nA paragraph.")
    assert book.has_chapters
    assert book.chapters[0].heading == ""
    assert parse_markdown("# Book\n\n##\n\nA paragraph.").chapters[0].title == "Kapitel"
    book = parse_structured_markdown("# Book\n\nA paragraph.")
    assert not book.has_chapters
    assert book.chapters[0].heading is None


def test_structured_list_item_identity_for_html_and_paragraphs():
    from md_to_audiobook.markdown import BlockKind, TextBlock, parse_structured_markdown

    markdown = "- First.\n\n  <div>Continuation</div>\n\n- Second."
    book = parse_structured_markdown(markdown)
    assert book.chapters[0].blocks == (
        TextBlock(BlockKind.LIST_ITEM, "First.", 1),
        TextBlock(BlockKind.TEXT, "Continuation", 1),
        TextBlock(BlockKind.LIST_ITEM, "Second.", 2),
    )
    plain = parse_markdown(markdown)
    assert plain.chapters[0].text == "First.\n\nContinuation\n\nSecond."
