"""Text cleaning and overlapping fixed-size chunking."""
import re
from typing import List


def clean_text(s: str) -> str:
    s = s.replace(" ", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Split text into windows of `chunk_size` characters that overlap by `overlap`.

    The window start always moves forward by `chunk_size - overlap`, and the loop
    stops once a window reaches the end of the text, so it always terminates.
    """
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("need chunk_size > 0 and 0 <= overlap < chunk_size")
    text = clean_text(text)
    chunks: List[str] = []
    step = chunk_size - overlap
    start, n = 0, len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        start += step
    return chunks
