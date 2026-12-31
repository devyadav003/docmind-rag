from fastapi.testclient import TestClient

from app.embeddings import embed_text
from app.ingestion import chunk_text
from app.main import app
from app.retrieval import build_grounded_answer


def test_chunk_text_respects_boundaries_and_overlap():
    text = " ".join(f"word{i}" for i in range(250))
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 2
    assert all(len(c) <= 200 for c in chunks)
    assert chunk_text("   ") == []


def test_embed_text_is_normalized_and_deterministic():
    v1 = embed_text("PostgreSQL pgvector hybrid retrieval")
    v2 = embed_text("PostgreSQL pgvector hybrid retrieval")
    assert len(v1) == 384
    assert v1 == v2
    norm_sq = sum(x * x for x in v1)
    assert 0.99 <= norm_sq <= 1.01


def test_build_grounded_answer_empty():
    msg = build_grounded_answer("test query", [])
    assert "No relevant passages" in msg


def test_health_endpoint():
    with TestClient(app) as client:
        res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["database"] == "connected"
    assert body["pgvector"] == "enabled"


def test_upload_rejects_non_pdf():
    with TestClient(app) as client:
        res = client.post(
            "/documents/upload",
            files={"file": ("notes.txt", b"hello world", "text/plain")},
        )
    assert res.status_code == 400


def test_end_to_end_upload_hybrid_query_and_delete(monkeypatch):
    def fake_extract(_: bytes) -> list[tuple[int, str]]:
        return [
            (1, "Alan Turing proposed the Imitation Game in 1950 to evaluate machine intelligence."),
            (2, "PostgreSQL with pgvector enables cosine similarity search alongside full-text ranking."),
        ]

    monkeypatch.setattr("app.main.extract_pages_from_pdf", fake_extract)

    with TestClient(app) as client:
        upload = client.post(
            "/documents/upload",
            files={"file": ("ci_sample.pdf", b"%PDF-1.4 fake", "application/pdf")},
        )
        assert upload.status_code == 201
        doc_id = upload.json()["document_id"]
        assert upload.json()["chunks_created"] == 2

        query_res = client.post(
            "/query",
            json={"query": "Turing Imitation Game", "top_k": 2, "document_id": doc_id},
        )
        assert query_res.status_code == 200
        data = query_res.json()
        assert data["retrieval_mode"] == "hybrid_rrf"
        assert data["citations"][0]["page_number"] == 1
        assert "ci_sample.pdf, Page 1" in data["answer"]

        deleted = client.delete(f"/documents/{doc_id}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True