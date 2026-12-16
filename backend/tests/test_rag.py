from app.config import Settings
from app.rag import RagService
from tests.fakes import fake_providers


def make(kb, **kw):
    s = Settings(knowledge_dir=str(kb), embed_batch_size=1, **kw)
    return RagService(s, fake_providers())


def test_ingest_counts_supported_files_only(kb):
    svc = make(kb)
    r = svc.ingest(str(kb), "internal")
    assert (r.files_processed, r.chunks_upserted) == (2, 2)


def test_reingest_is_idempotent(kb):
    svc = make(kb)
    svc.ingest(str(kb), "internal")
    svc.ingest(str(kb), "internal")
    assert len(svc.p.store.rows) == 2


def test_access_groups_are_isolated(kb):
    svc = make(kb)
    svc.ingest(str(kb / "hr"), "hr")
    assert svc.retrieve("vacation days", "internal") == []
    assert [h.source for h in svc.retrieve("vacation days", "hr")] == ["hr/leave.md"]


def test_replace_group_keeps_other_groups(kb):
    svc = make(kb)
    svc.ingest(str(kb / "hr"), "hr")
    svc.ingest(str(kb), "internal")
    svc.ingest(str(kb), "internal", replace_group=True)
    groups = sorted(c.access_group for c, _ in svc.p.store.rows.values())
    assert groups == ["hr", "internal", "internal"]


def test_answer_cites_retrieved_evidence(kb):
    svc = make(kb)
    svc.ingest(str(kb), "internal")
    a = svc.answer("How many vacation days?", "internal", top_k=1)
    assert a.hits[0].source == "hr/leave.md"
    assert "[1] hr/leave.md" in svc.p.generator.prompts[-1]


def test_no_evidence_skips_the_model(kb):
    svc = make(kb)
    a = svc.answer("travel refund", "internal")
    assert a.hits == [] and svc.p.generator.prompts == []
    assert "cannot confirm" in a.answer
