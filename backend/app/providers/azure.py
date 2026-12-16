"""Azure backend: Azure OpenAI (v1 API) for embeddings + chat, Azure AI Search for hybrid retrieval.

Auth: with no API keys set, everything uses Microsoft Entra ID via DefaultAzureCredential
(managed identity in Container Apps, `az login` on a laptop), so no secrets live in code or config.
"""
from typing import List, Sequence

from azure.core.credentials import AzureKeyCredential
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SimpleField,
    VectorSearch,
    VectorSearchProfile,
)
from azure.search.documents.models import VectorizedQuery
from openai import OpenAI

from ..config import Settings
from ..documents import Chunk
from .base import Hit, Providers

_credential = None


def _aad():
    global _credential
    if _credential is None:
        _credential = DefaultAzureCredential()
    return _credential


def _openai_client(s: Settings) -> OpenAI:
    base_url = s.azure_openai_endpoint.rstrip("/") + "/openai/v1/"
    api_key = s.azure_openai_api_key or get_bearer_token_provider(_aad(), "https://ai.azure.com/.default")
    return OpenAI(base_url=base_url, api_key=api_key)


class AzureOpenAIEmbedder:
    def __init__(self, client: OpenAI, deployment: str, dimensions: int):
        self.client, self.deployment, self.dimensions = client, deployment, dimensions

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        resp = self.client.embeddings.create(model=self.deployment, input=list(texts), dimensions=self.dimensions)
        return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]


class AzureOpenAIGenerator:
    def __init__(self, client: OpenAI, deployment: str):
        self.client, self.deployment = client, deployment

    def generate(self, system: str, user: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.deployment,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return (resp.choices[0].message.content or "").strip()


def _odata_str(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


class AzureSearchStore:
    VECTOR_FIELD = "content_vector"

    def __init__(self, endpoint: str, index: str, api_key: str = ""):
        cred = AzureKeyCredential(api_key) if api_key else _aad()
        self.index_name = index
        self.index_client = SearchIndexClient(endpoint, cred)
        self.client = SearchClient(endpoint, index, cred)

    def ensure(self, dimensions: int) -> None:
        if self.index_name in set(self.index_client.list_index_names()):
            return
        fields = [
            SimpleField(name="id", type=SearchFieldDataType.String, key=True),
            SearchableField(name="content", type=SearchFieldDataType.String),
            SimpleField(name="source", type=SearchFieldDataType.String, filterable=True),
            SimpleField(name="page", type=SearchFieldDataType.Int32),
            SimpleField(name="access_group", type=SearchFieldDataType.String, filterable=True),
            SearchField(
                name=self.VECTOR_FIELD,
                type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                searchable=True,
                vector_search_dimensions=dimensions,
                vector_search_profile_name="default",
            ),
        ]
        vector_search = VectorSearch(
            algorithms=[HnswAlgorithmConfiguration(name="hnsw")],
            profiles=[VectorSearchProfile(name="default", algorithm_configuration_name="hnsw")],
        )
        self.index_client.create_index(SearchIndex(name=self.index_name, fields=fields, vector_search=vector_search))

    def delete_group(self, access_group: str) -> None:
        if self.index_name not in set(self.index_client.list_index_names()):
            return
        while True:
            ids = [d["id"] for d in self.client.search("*", filter=f"access_group eq {_odata_str(access_group)}", select=["id"], top=1000)]
            if not ids:
                return
            self.client.delete_documents([{"id": i} for i in ids])

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[List[float]]) -> None:
        docs = [
            {"id": c.chunk_id, "content": c.text, "source": c.source, "page": c.page, "access_group": c.access_group, self.VECTOR_FIELD: v}
            for c, v in zip(chunks, vectors)
        ]
        for i in range(0, len(docs), 500):
            self.client.merge_or_upload_documents(docs[i : i + 500])

    def search(self, query: str, vector: List[float], access_group: str, top_k: int) -> List[Hit]:
        # Hybrid: BM25 keyword ranking + vector similarity, fused by Reciprocal Rank Fusion in the service.
        results = self.client.search(
            search_text=query,
            vector_queries=[VectorizedQuery(vector=vector, k_nearest_neighbors=top_k, fields=self.VECTOR_FIELD)],
            filter=f"access_group eq {_odata_str(access_group)}",
            select=["id", "content", "source", "page"],
            top=top_k,
        )
        return [
            Hit(chunk_id=r["id"], source=r["source"], page=r.get("page"), text=r["content"], score=r["@search.score"])
            for r in results
        ]

    def ping(self) -> bool:
        self.client.get_document_count()
        return True


def build(s: Settings) -> Providers:
    if not s.azure_openai_endpoint or not s.azure_search_endpoint:
        raise ValueError("RAG_BACKEND=azure needs AZURE_OPENAI_ENDPOINT and AZURE_SEARCH_ENDPOINT")
    client = _openai_client(s)
    return Providers(
        embedder=AzureOpenAIEmbedder(client, s.azure_embed_deployment, s.azure_embed_dimensions),
        generator=AzureOpenAIGenerator(client, s.azure_chat_deployment),
        store=AzureSearchStore(s.azure_search_endpoint, s.azure_search_index, s.azure_search_api_key),
    )
