import pytest
from app.rag.chunker import chunk_text


def test_empty_string_returns_empty_list():
    assert chunk_text("", 100, 20) == []


def test_whitespace_only_returns_empty_list():
    assert chunk_text("   \n\t  ", 100, 20) == []


def test_short_text_fits_in_single_chunk():
    result = chunk_text("Hello world", 100, 20)
    assert result == ["Hello world"]


def test_chunk_size_is_respected():
    # Five-letter words + spaces; chunk_size=12 fits at most 2 words (5+1+5=11).
    text = "alpha beta gamma delta epsilon zeta eta"
    chunks = chunk_text(text, 12, 0)
    for chunk in chunks:
        assert len(chunk) <= 12


def test_overlap_creates_shared_words_between_consecutive_chunks():
    text = "one two three four five six seven eight nine ten"
    chunks = chunk_text(text, 20, 10)
    assert len(chunks) >= 2
    for i in range(len(chunks) - 1):
        words_a = set(chunks[i].split())
        words_b = set(chunks[i + 1].split())
        assert words_a & words_b, "Consecutive chunks must share at least one word"


def test_all_words_covered_with_overlap():
    text = "one two three four five six seven eight nine ten"
    chunks = chunk_text(text, 20, 8)
    all_words = set(text.split())
    covered = {w for chunk in chunks for w in chunk.split()}
    assert all_words == covered


def test_no_overlap_produces_no_repeated_words():
    text = "apple banana cherry date elderberry fig grape honeydew"
    chunks = chunk_text(text, 15, 0)
    seen: list[str] = []
    for chunk in chunks:
        for word in chunk.split():
            assert word not in seen, f"'{word}' repeated — overlap=0 should produce no duplicates"
            seen.append(word)


def test_single_word_text():
    result = chunk_text("hello", 100, 20)
    assert result == ["hello"]


def test_chunk_size_larger_than_text():
    text = "short text"
    result = chunk_text(text, 1000, 100)
    assert result == ["short text"]
