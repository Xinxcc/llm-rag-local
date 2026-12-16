"""On-prem backend: Ollama for embeddings + generation, Qdrant for vector search."""
import uuid
from typing import List, Sequence

import requests
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from ..config import Settings
from ..documents import Chunk
from .base import Hit, Providers


class OllamaEmbedder:
    def __init__(self, base_url: str, model: str):
        self.base_url, self.model = base_url, model

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        # /api/embed takes a batch in one call (the old /api/embeddings took one prompt)
        resp = requests.post(f"{self.base_url}/api/embed", json={"model": self.model, "input": list(texts)}, timeout=300)
        resp.raise_for_status()
        return resp.json()["embeddings"]


class OllamaGenerator:
    def __init__(self, base_url: str, model: str):
        self.base_url, self.model = base_url, model

    def generate(self, system: str, user: str) -> str:
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            },
            timeout=300,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()


def _group_filter(access_group: str) -> Filter:
    return Filter(must=[FieldCondition(key="access_group", match=MatchValue(value=access_group))])


class QdrantStore:
    def __init__(self, url: str, collection: str):
        self.client = QdrantClient(url=url, timeout=60)
        self.collection = collection

    def ensure(self, dimensions: int) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(self.collection, vectors_config=VectorParams(size=dimensions, distance=Distance.COSINE))
            self.client.create_payload_index(self.collection, "access_group", PayloadSchemaType.KEYWORD)

    def delete_group(self, access_group: str) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete(self.collection, points_selector=FilterSelector(filter=_group_filter(access_group)))

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[List[float]]) -> None:
        points = [
            PointStruct(
                id=str(uuid.UUID(c.chunk_id[:32])),
                vector=v,
                payload={"chunk_id": c.chunk_id, "source": c.source, "page": c.page, "text": c.text, "access_group": c.access_group},
            )
            for c, v in zip(chunks, vectors)
        ]
        self.client.upsert(self.collection, points=points)

    def search(self, query: str, vector: List[float], access_group: str, top_k: int) -> List[Hit]:
        res = self.client.query_points(
            self.collection, query=vector, query_filter=_group_filter(access_group), limit=top_k, with_payload=True
        )
        return [
            Hit(chunk_id=p.payload["chunk_id"], source=p.payload["source"], page=p.payload.get("page"), text=p.payload["text"], score=p.score)
            for p in res.points
        ]

    def ping(self) -> bool:
        self.client.get_collections()
        return True


def build(s: Settings) -> Providers:
    return Providers(
        embedder=OllamaEmbedder(s.ollama_base_url, s.embed_model),
        generator=OllamaGenerator(s.ollama_base_url, s.llm_model),
        store=QdrantStore(s.qdrant_url, s.qdrant_collection),
    )
