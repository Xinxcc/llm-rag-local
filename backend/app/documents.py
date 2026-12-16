"""Load PDF / DOCX / Markdown / text files and turn them into chunk records."""
import hashlib
import os
from dataclasses import dataclass
from typing import Iterator, List, Optional

from .chunking import chunk_text, clean_text

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}


@dataclass
class Chunk:
    chunk_id: str  # sha1, stable across runs -> idempotent upserts
    source: str  # path relative to the knowledge dir
    page: Optional[int]
    text: str
    access_group: str


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def list_files(base_dir: str) -> List[str]:
    files = []
    for root, _, filenames in os.walk(base_dir):
        for fn in filenames:
            if fn.startswith("~$"):
                continue
            if os.path.splitext(fn)[1].lower() in SUPPORTED_EXTENSIONS:
                files.append(os.path.join(root, fn))
    return sorted(files)


def _read_pages(path: str) -> List[tuple]:
    """Return [(page_number or None, text)]."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        pages = []
        for idx, page in enumerate(PdfReader(path).pages):
            try:
                t = clean_text(page.extract_text() or "")
            except Exception:
                t = ""
            if t:
                pages.append((idx + 1, t))
        return pages
    if ext == ".docx":
        import docx

        parts = [p.text.strip() for p in docx.Document(path).paragraphs if p.text and p.text.strip()]
        return [(None, clean_text("\n".join(parts)))]
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return [(None, clean_text(f.read()))]


def iter_chunks(base_dir: str, root_dir: str, access_group: str, chunk_size: int, overlap: int) -> Iterator[Chunk]:
    for path in list_files(base_dir):
        rel = os.path.relpath(path, root_dir).replace(os.sep, "/")
        for page, text in _read_pages(path):
            for idx, ch in enumerate(chunk_text(text, chunk_size, overlap)):
                key = f"{access_group}|{rel}|p{page}|{idx}|{_sha1(ch)}"
                yield Chunk(chunk_id=_sha1(key), source=rel, page=page, text=ch, access_group=access_group)
