from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import Document, DocumentChunk
from app.embeddings import embed_text


def hybrid_search(
    db: Session,
    query: str,
    top_k: int = 5,
    document_id: int | None = None,
    rrf_k: int = 60,
) -> list[dict[str, object]]:
    """Combine pgvector cosine similarity and PostgreSQL full-text search via RRF."""
    query_vec = embed_text(query)
    candidate_limit = max(top_k * 4, 20)

    # 1. Vector similarity search (pgvector cosine distance)
    distance_expr = DocumentChunk.embedding.cosine_distance(query_vec)
    vec_stmt = (
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            Document.filename,
            DocumentChunk.page_number,
            DocumentChunk.chunk_index,
            DocumentChunk.content,
            (1.0 - distance_expr).label("vector_similarity"),
        )
        .join(Document, Document.id == DocumentChunk.document_id)
        .order_by(distance_expr.asc())
        .limit(candidate_limit)
    )
    if document_id is not None:
        vec_stmt = vec_stmt.where(DocumentChunk.document_id == document_id)
    vec_rows = db.execute(vec_stmt).all()

    # 2. PostgreSQL full-text keyword search
    ts_vector = func.to_tsvector("english", DocumentChunk.content)
    ts_query = func.websearch_to_tsquery("english", query)
    kw_score_expr = func.ts_rank_cd(ts_vector, ts_query)

    kw_stmt = (
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            Document.filename,
            DocumentChunk.page_number,
            DocumentChunk.chunk_index,
            DocumentChunk.content,
            kw_score_expr.label("keyword_score"),
        )
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(ts_vector.op("@@")(ts_query))
        .order_by(kw_score_expr.desc())
        .limit(candidate_limit)
    )
    if document_id is not None:
        kw_stmt = kw_stmt.where(DocumentChunk.document_id == document_id)
    kw_rows = db.execute(kw_stmt).all()

    # 3. Reciprocal Rank Fusion (RRF)
    fused: dict[int, dict[str, object]] = {}

    for rank, row in enumerate(vec_rows, start=1):
        entry = fused.setdefault(
            row.id,
            {
                "chunk_id": row.id,
                "document_id": row.document_id,
                "filename": row.filename,
                "page_number": row.page_number,
                "chunk_index": row.chunk_index,
                "content": row.content,
                "vector_similarity": 0.0,
                "keyword_score": 0.0,
                "rrf_score": 0.0,
            },
        )
        entry["vector_similarity"] = round(float(row.vector_similarity), 4)
        entry["rrf_score"] = float(entry["rrf_score"]) + (1.0 / (rrf_k + rank))

    for rank, row in enumerate(kw_rows, start=1):
        entry = fused.setdefault(
            row.id,
            {
                "chunk_id": row.id,
                "document_id": row.document_id,
                "filename": row.filename,
                "page_number": row.page_number,
                "chunk_index": row.chunk_index,
                "content": row.content,
                "vector_similarity": 0.0,
                "keyword_score": 0.0,
                "rrf_score": 0.0,
            },
        )
        entry["keyword_score"] = round(float(row.keyword_score), 4)
        entry["rrf_score"] = float(entry["rrf_score"]) + (1.0 / (rrf_k + rank))

    ranked = sorted(fused.values(), key=lambda x: float(x["rrf_score"]), reverse=True)
    for item in ranked[:top_k]:
        item["rrf_score"] = round(float(item["rrf_score"]), 6)
    return ranked[:top_k]


def build_grounded_answer(query: str, results: list[dict[str, object]]) -> str:
    """Synthesize a citation-backed answer strictly from retrieved chunks."""
    if not results:
        return "No relevant passages were found in the indexed documents."

    lines = [f"Top grounded evidence for: '{query}'"]
    for item in results[:3]:
        snippet = str(item["content"])[:280].rstrip()
        if len(str(item["content"])) > 280:
            snippet += "..."
        lines.append(
            f"- [{item['filename']}, Page {item['page_number']}] {snippet}"
        )
    return "\n".join(lines)