"""Ingestion and question answering, written only against the provider interfaces."""
import logging
import time
from dataclasses import dataclass
from typing import List, Optional

from .config import Settings
from .documents import iter_chunks
from .prompts import SYSTEM_PROMPT, build_user_prompt
from .providers.base import Hit, Providers

log = logging.getLogger("rag")


@dataclass
class IngestResult:
    files_processed: int
    chunks_upserted: int


@dataclass
class Answer:
    answer: str
    hits: List[Hit]
    retrieval_ms: float
    generation_ms: float


class RagService:
    def __init__(self, settings: Settings, providers: Providers):
        self.s = settings
        self.p = providers

    def ingest(self, base_dir: str, access_group: str, replace_group: bool = False) -> IngestResult:
        chunks = list(iter_chunks(base_dir, self.s.knowledge_dir, access_group, self.s.chunk_size, self.s.chunk_overlap))
        files = {c.source for c in chunks}
        if not chunks:
            return IngestResult(files_processed=0, chunks_upserted=0)

        bs = self.s.embed_batch_size
        first = self.p.embedder.embed([c.text for c in chunks[:bs]])
        self.p.store.ensure(dimensions=len(first[0]))
        if replace_group:
            # only this access group's documents are removed, never the whole index
            self.p.store.delete_group(access_group)
        self.p.store.upsert(chunks[:bs], first)
        for i in range(bs, len(chunks), bs):
            batch = chunks[i : i + bs]
            self.p.store.upsert(batch, self.p.embedder.embed([c.text for c in batch]))
        log.info("ingested %d chunks from %d files into group %s", len(chunks), len(files), access_group)
        return IngestResult(files_processed=len(files), chunks_upserted=len(chunks))

    def retrieve(self, question: str, access_group: str, top_k: Optional[int] = None) -> List[Hit]:
        vector = self.p.embedder.embed([question])[0]
        return self.p.store.search(question, vector, access_group, top_k or self.s.top_k)

    def answer(self, question: str, access_group: str, top_k: Optional[int] = None) -> Answer:
        t0 = time.perf_counter()
        hits = self.retrieve(question, access_group, top_k)
        t1 = time.perf_counter()
        if hits:
            text = self.p.generator.generate(SYSTEM_PROMPT, build_user_prompt(question, hits))
        else:
            # nothing the caller may see matched: do not call the model at all
            text = "I cannot confirm this from the indexed material: no matching documents were found."
        t2 = time.perf_counter()
        return Answer(answer=text, hits=hits, retrieval_ms=(t1 - t0) * 1000, generation_ms=(t2 - t1) * 1000)
