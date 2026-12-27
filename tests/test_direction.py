"""Pure direction tests: no model, cloud client or audio required."""

import pytest

from md_to_audiobook.direction import (
    DEFAULT_STUDIO_PAUSES,
    Pause,
    Speech,
    StudioPauses,
    TrackPlan,
    build_studio_plans,
    chapter_announcement,
)
from md_to_audiobook.markdown import parse_structured_markdown
from md_to_audiobook.text import text_to_chunks


def plan(markdown, *, language="de", pauses=DEFAULT_STUDIO_PAUSES):
    return build_studio_plans(
        parse_structured_markdown(markdown),
        fallback_title="Dateiname",
        author="Ada",
        language=language,
        pauses=pauses,
    )


def test_full_direction_with_unnumbered_preamble_and_empty_chapter():
    plans = plan(
        "# Buch\n\nEinführung.\n\n## Leer\n\n## Grundlagen\n\nErster Absatz.\n\n"
        "Zweiter Absatz.\n\n### Detail\n\n- Eins\n- Zwei\n\n"
        "## Kapitel 2: Anwendungen\n\nLetzter Absatz."
    )
    assert plans == (
        TrackPlan(
            (
                Speech("Buch"),
                Pause(2200),
                Speech("Einleitung"),
                Pause(1500),
                Speech("Einführung."),
                Pause(2500),
            )
        ),
        TrackPlan(
            (
                Speech("Kapitel 1: Grundlagen"),
                Pause(1500),
                Speech("Erster Absatz."),
                Pause(600),
                Speech("Zweiter Absatz."),
                Pause(1200),
                Speech("Detail"),
                Pause(1200),
                Speech("Eins"),
                Pause(400),
                Speech("Zwei"),
                Pause(2500),
            )
        ),
        TrackPlan(
            (
                Speech("Kapitel 2: Anwendungen"),
                Pause(1500),
                Speech("Letzter Absatz."),
                Pause(2200),
                Speech("Sie hörten: Buch, geschrieben von Ada"),
            )
        ),
    )


@pytest.mark.parametrize(
    ("language", "intro", "heading", "outro"),
    [
        (
            "de-DE",
            "Einleitung",
            "Kapitel 1: Thema",
            "Sie hörten: Dateiname, geschrieben von Ada",
        ),
        (
            "en-US",
            "Introduction",
            "Chapter 1: Thema",
            "You listened to: Dateiname, written by Ada",
        ),
        ("fr-FR", None, "Thema", "Dateiname. Ada."),
    ],
)
def test_language_and_filename_fallback(language, intro, heading, outro):
    first, last = plan("Text.\n\n## Thema\n\nAbsatz.", language=language)
    assert first.speech_texts == (
        ("Dateiname", intro, "Text.") if intro else ("Dateiname", "Text.")
    )
    assert last.speech_texts == (heading, "Absatz.", outro)


@pytest.mark.parametrize(
    "heading",
    [
        "1. Grundlagen",
        "1 Grundlagen",
        "2.1: Grundlagen",
        "Kapitel 1: Grundlagen",
        "Kapitel eins",
        "Kapitel dreiundzwanzig: Grundlagen",
        "Kapitel hundert",
        "Kapitel einhundertdreiundzwanzig",
        "Kapitel zweitausendvierhundertacht",
        "Erstes Kapitel: Grundlagen",
        "Chapter twenty-one",
        "Chapter No. 3",
        "Kapitel Nr. 3",
        "3rd Chapter",
        "First chapter: Basics",
    ],
)
def test_preserve_existing_numbering(heading):
    assert chapter_announcement(heading, 4, "de") == heading
    assert chapter_announcement(heading, 4, "en") == heading


@pytest.mark.parametrize(
    ("heading", "expected"),
    [
        ("III. Grundlagen", "3. Grundlagen"),
        ("IV Grundlagen", "4 Grundlagen"),
        ("II", "2"),
        ("iv. Grundlagen", "4. Grundlagen"),
        ("Chapter IV: Basics", "Chapter 4: Basics"),
        ("Kapitel Nr. XLII: Grundlagen", "Kapitel Nr. 42: Grundlagen"),
        ("IX. Kapitel", "9. Kapitel"),
    ],
)
def test_roman_chapter_number_is_decimal_in_speech(heading, expected):
    for language in ("de", "en"):
        assert chapter_announcement(heading, 1, language) == expected
    assert chapter_announcement(heading, 1, "fr-FR") == heading
    (single,) = plan(f"# Buch\n\n## {heading}\n\nAbsatz.")
    assert single.speech_texts[1] == expected


@pytest.mark.parametrize(
    "heading", ["C Programming", "Kapitel ein Überblick", "IIII Text"]
)
def test_non_numbered_heading_is_numbered(heading):
    assert chapter_announcement(heading, 1, "de") == f"Kapitel 1: {heading}"


def test_roman_chapter_number_survives_german_normalization():
    (single,) = plan("# Buch\n\n## Kapitel IV: Grundlagen\n\nAbsatz.")
    assert text_to_chunks(single.speech_texts[1], language="de") == [
        "Kapitel 4: Grundlagen"
    ]


def test_numbered_heading_without_title_and_without_h2():
    (single,) = plan("##\n\nAbsatz.")
    assert single.speech_texts == (
        "Dateiname",
        "Kapitel 1",
        "Absatz.",
        "Sie hörten: Dateiname, geschrieben von Ada",
    )
    (single,) = plan("# Buch\n\nAbsatz.")
    assert single.elements == (
        Speech("Buch"),
        Pause(2200),
        Speech("Absatz."),
        Pause(2200),
        Speech("Sie hörten: Buch, geschrieben von Ada"),
    )


def test_custom_pauses_and_zero_durations():
    custom = StudioPauses(
        paragraph_ms=0,
        list_item_ms=11,
        subheading_ms=22,
        chapter_heading_ms=33,
        chapter_transition_ms=44,
    )
    first, last = plan(
        "# Buch\n\n## A\n\nErster.\n\nZweiter.\n\n### Detail\n\n"
        "- Eins\n- Zwei\n\n## B\n\nText.",
        pauses=custom,
    )
    assert [e.duration_ms for e in first.elements if isinstance(e, Pause)] == [
        2200,
        33,
        22,
        22,
        11,
        44,
    ]
    assert [e.duration_ms for e in last.elements if isinstance(e, Pause)] == [33, 2200]


@pytest.mark.parametrize("value", [-1, True, 0.1, "100"])
def test_invalid_pause_duration(value):
    with pytest.raises(ValueError, match="paragraph_ms"):
        StudioPauses(paragraph_ms=value)


def test_empty_book_has_no_plan():
    assert plan("# Buch\n\n## Leer\n\n[^1]") == ()


def test_multiple_paragraphs_in_same_list_item_use_paragraph_pause():
    (single,) = plan(
        "# Book\n\n- First paragraph.\n\n  Continuation.\n\n- Second item.",
        language="en",
    )
    assert single.elements == (
        Speech("Book"),
        Pause(2200),
        Speech("First paragraph."),
        Pause(600),
        Speech("Continuation."),
        Pause(400),
        Speech("Second item."),
        Pause(2200),
        Speech("You listened to: Book, written by Ada"),
    )


@pytest.mark.parametrize(
    ("markdown", "expected_pauses"),
    [
        ("- <div>First</div>\n- Second.", [2200, 400, 2200]),
        ("- First.\n- <div>Second</div>", [2200, 400, 2200]),
        (
            "- First.\n\n  <div>Continuation</div>\n\n- Second.",
            [2200, 600, 400, 2200],
        ),
        (
            "- ### Heading\n\n  <div>First</div>\n\n- Second.",
            [2200, 1200, 400, 2200],
        ),
    ],
)
def test_list_pauses_follow_item_identity_across_block_kinds(markdown, expected_pauses):
    (single,) = plan(f"# Book\n\n{markdown}", language="en")
    pauses = [e.duration_ms for e in single.elements if isinstance(e, Pause)]
    assert pauses == expected_pauses
