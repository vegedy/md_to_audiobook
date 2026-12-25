import pytest

from md_to_audiobook.text import split_long_sentence, text_to_chunks


def test_normalization_before_sentence_segmentation():
    assert text_to_chunks(
        "Dr. Müller nutzt z. B. CNNs bzw. GPU-Training – das klappt. Noch ein Satz."
    ) == [
        "Doktor Müller nutzt zum Beispiel C N N s beziehungsweise G P U-Training, das klappt.",
        "Noch ein Satz.",
    ]


def test_paragraph_boundaries_are_respected():
    assert text_to_chunks("Untertitel\n\nFließtext.") == ["Untertitel", "Fließtext."]


def test_sentence_splitting_prefers_words():
    assert split_long_sentence("eins zwei drei", 9) == ["eins zwei", "drei"]
    assert split_long_sentence("eins zwei drei", 4) == ["eins", "zwei", "drei"]
    assert text_to_chunks("Erster Satz. Zweiter Satz.", 30) == [
        "Erster Satz.",
        "Zweiter Satz.",
    ]


@pytest.mark.parametrize("limit", [1, 2, 17, 250])
@pytest.mark.parametrize(
    "text",
    [
        "ä" * 1001,
        "Anfang " + "x" * 1200 + " Ende.",
        "  Ein\tSatz.\n\nEin Satz.  Noch ein Satz!  ",
        "Übung mit Unicode: αβγ😊 und weitere Wörter.",
    ],
)
def test_chunks_are_nonempty_bounded_and_lossless(text, limit):
    chunks = text_to_chunks(text, limit)
    assert chunks
    assert all(0 < len(chunk) <= limit and chunk.strip() == chunk for chunk in chunks)
    assert "".join("".join(chunks).split()) == "".join(text.split())


@pytest.mark.parametrize("text", ["", " ", "\t\n"])
def test_empty_input(text):
    assert text_to_chunks(text) == []
    assert split_long_sentence(text) == []


@pytest.mark.parametrize("limit", [0, -1])
@pytest.mark.parametrize("split", [split_long_sentence, text_to_chunks])
def test_invalid_limit_raises(split, limit):
    with pytest.raises(ValueError, match="positive"):
        split("Text", limit)


def test_english_does_not_apply_german_abbreviations():
    assert text_to_chunks("Dr. Smith speaks.", language="en") == ["Dr. Smith speaks."]


def test_unsupported_segmenter_language_still_chunks_text():
    assert text_to_chunks("abcdefgh", 4, language="cs") == ["abcd", "efgh"]
