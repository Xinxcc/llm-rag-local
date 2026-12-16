"""In-memory providers so the pipeline can be tested without Ollama, Qdrant or Azure."""
import math
import re
from typing import Dict, List, Sequence

from app.documents import Chunk
from app.providers.base import Hit, Providers

VOCAB = ["refund", "days", "vacation", "salary", "laptop", "password", "policy", "travel"]


class BagOfWordsEmbedder:
    def __init__(self):
        self.calls = 0

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        self.calls += 1
        out = []
        for t in texts:
            words = re.findall(r"[a-z]+", t.lower())
            out.append([float(words.count(w)) for w in VOCAB] + [1e-3])
        return out


class EchoGenerator:
    def __init__(self):
        self.prompts: List[str] = []

    def generate(self, system: str, user: str) -> str:
        self.prompts.append(user)
        return "answer based on [1]"


class MemoryStore:
    def __init__(self):
        self.rows: Dict[str, tuple] = {}

    def ensure(self, dimensions: int) -> None:
        pass

    def delete_group(self, access_group: str) -> None:
        self.rows = {k: v for k, v in self.rows.items() if v[0].access_group != access_group}

    def upsert(self, chunks: Sequence[Chunk], vectors) -> None:
        for c, v in zip(chunks, vectors):
            self.rows[c.chunk_id] = (c, v)

    def search(self, query, vector, access_group, top_k) -> List[Hit]:
        def cos(a, b):
            return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))

        scored = [(cos(vector, v), c) for c, v in self.rows.values() if c.access_group == access_group]
        scored = [s for s in scored if s[0] > 0.1]
        scored.sort(key=lambda s: -s[0])
        return [Hit(c.chunk_id, c.source, c.page, c.text, s) for s, c in scored[:top_k]]

    def ping(self) -> bool:
        return True


def fake_providers() -> Providers:
    return Providers(embedder=BagOfWordsEmbedder(), generator=EchoGenerator(), store=MemoryStore())
