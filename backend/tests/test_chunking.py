import pytest

from app.chunking import chunk_text


@pytest.mark.parametrize("n", [0, 1, 50, 119, 120, 121, 899, 900, 901, 2000, 10_000])
def test_terminates_and_covers_text(n):
    text = "".join(chr(ord("a") + i % 26) for i in range(n))
    chunks = chunk_text(text, 900, 120)
    assert len(chunks) <= n // 780 + 2
    assert "".join(c[: 780] for c in chunks[:-1]) + (chunks[-1] if chunks else "") == text


def test_overlap_between_neighbours():
    text = "x" * 500 + "y" * 500 + "z" * 500
    a, b = chunk_text(text, 900, 120)[:2]
    assert a[-120:] == b[:120]


def test_short_text_is_one_chunk():
    assert chunk_text("hello world", 900, 120) == ["hello world"]


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, 150), (100, -1)])
def test_rejects_settings_that_cannot_advance(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("abc", size, overlap)
