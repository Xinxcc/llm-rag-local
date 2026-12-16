"""The three seams of the RAG pipeline. Local and Azure backends implement them."""
from dataclasses import dataclass
from typing import List, Optional, Protocol, Sequence

from ..documents import Chunk


@dataclass
class Hit:
    chunk_id: str
    source: str
    page: Optional[int]
    text: str
    score: float


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> List[List[float]]: ...


class Generator(Protocol):
    def generate(self, system: str, user: str) -> str: ...


class VectorStore(Protocol):
    def ensure(self, dimensions: int) -> None: ...

    def delete_group(self, access_group: str) -> None: ...

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[List[float]]) -> None: ...

    def search(self, query: str, vector: List[float], access_group: str, top_k: int) -> List[Hit]: ...

    def ping(self) -> bool: ...


@dataclass
class Providers:
    embedder: Embedder
    generator: Generator
    store: VectorStore
