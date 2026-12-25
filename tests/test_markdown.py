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
