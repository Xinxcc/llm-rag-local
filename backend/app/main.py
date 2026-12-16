import hmac
import logging
import os
from functools import lru_cache
from typing import List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from .config import Settings
from .providers import build_providers
from .rag import RagService

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

if os.getenv("APPLICATIONINSIGHTS_CONNECTION_STRING"):
    # Azure Monitor: request traces, dependency calls (OpenAI, Search) and logs go to Application Insights
    from azure.monitor.opentelemetry import configure_azure_monitor

    configure_azure_monitor()

app = FastAPI(title="RAG API", version="2.0.0")


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.validate()
    return s


@lru_cache
def get_service() -> RagService:
    s = get_settings()
    return RagService(s, build_providers(s))


def require_api_key(x_api_key: Optional[str] = Header(default=None), settings: Settings = Depends(get_settings)) -> None:
    if not settings.api_key:
        raise HTTPException(status_code=503, detail="Server API key not configured (API_KEY).")
    if not x_api_key or not hmac.compare_digest(x_api_key, settings.api_key):
        raise HTTPException(status_code=401, detail="Invalid API key")


class IngestRequest(BaseModel):
    subdir: Optional[str] = None
    access_group: str = "internal"
    replace_group: bool = Field(False, description="Delete this access group's existing chunks first")


class IngestResponse(BaseModel):
    files_processed: int
    chunks_upserted: int


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    access_group: str = "internal"
    top_k: Optional[int] = Field(None, ge=1, le=20)


class Citation(BaseModel):
    number: int
    source: str
    page: Optional[int] = None
    chunk_id: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    citations: List[Citation]
    retrieval_ms: float
    generation_ms: float


@app.get("/health")
def health(settings: Settings = Depends(get_settings)):
    return {"status": "ok", "backend": settings.backend}


@app.get("/ready")
def ready(service: RagService = Depends(get_service)):
    try:
        service.p.store.ping()
    except Exception as e:  # dependency down -> not ready
        raise HTTPException(status_code=503, detail=f"vector store unreachable: {type(e).__name__}")
    return {"status": "ready"}


@app.post("/ingest", response_model=IngestResponse, dependencies=[Depends(require_api_key)])
def ingest(req: IngestRequest, service: RagService = Depends(get_service)):
    root = os.path.realpath(service.s.knowledge_dir)
    base = os.path.realpath(os.path.join(root, req.subdir)) if req.subdir else root
    if os.path.commonpath([root, base]) != root or not os.path.isdir(base):
        raise HTTPException(status_code=400, detail="subdir not found")
    r = service.ingest(base, req.access_group, req.replace_group)
    return IngestResponse(files_processed=r.files_processed, chunks_upserted=r.chunks_upserted)


@app.post("/query", response_model=QueryResponse, dependencies=[Depends(require_api_key)])
def query(req: QueryRequest, service: RagService = Depends(get_service)):
    a = service.answer(req.query, req.access_group, req.top_k)
    return QueryResponse(
        answer=a.answer,
        citations=[
            Citation(number=i, source=h.source, page=h.page, chunk_id=h.chunk_id, score=h.score) for i, h in enumerate(a.hits, start=1)
        ],
        retrieval_ms=round(a.retrieval_ms, 1),
        generation_ms=round(a.generation_ms, 1),
    )
