from collections.abc import Generator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import Document, DocumentChunk, SessionLocal, check_db_health, init_db
from app.embeddings import embed_text
from app.ingestion import chunk_text, extract_pages_from_pdf
from app.retrieval import build_grounded_answer, hybrid_search


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="DocMind RAG API",
    version="0.3.0",
    description="Production RAG & Document Intelligence Engine",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)
    document_id: int | None = None


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@app.get("/health")
def health_check() -> dict[str, str]:
    try:
        db_status = check_db_health()
    except Exception as exc:
        raise HTTPException(
            status_code=503, detail=f"Database unavailable: {exc}"
        ) from exc
    return {"status": "ok", "service": "docmind-rag", **db_status}


@app.post("/documents/upload", status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        pages = extract_pages_from_pdf(file_bytes)
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Failed to parse PDF: {exc}"
        ) from exc

    doc = Document(filename=file.filename, page_count=len(pages))
    db.add(doc)
    db.flush()

    chunk_rows: list[DocumentChunk] = []
    chunk_index = 0
    for page_num, page_text in pages:
        for piece in chunk_text(page_text):
            chunk_rows.append(
                DocumentChunk(
                    document_id=doc.id,
                    page_number=page_num,
                    chunk_index=chunk_index,
                    content=piece,
                    embedding=embed_text(piece),
                )
            )
            chunk_index += 1

    if not chunk_rows:
        db.rollback()
        raise HTTPException(
            status_code=400, detail="No extractable text found in PDF."
        )

    db.add_all(chunk_rows)
    db.commit()
    db.refresh(doc)

    return {
        "document_id": doc.id,
        "filename": doc.filename,
        "page_count": doc.page_count,
        "chunks_created": len(chunk_rows),
    }


@app.get("/documents")
def list_documents(db: Session = Depends(get_db)) -> list[dict[str, object]]:
    stmt = (
        select(
            Document.id,
            Document.filename,
            Document.page_count,
            Document.created_at,
            func.count(DocumentChunk.id).label("chunk_count"),
        )
        .outerjoin(DocumentChunk, Document.id == DocumentChunk.document_id)
        .group_by(Document.id)
        .order_by(Document.created_at.desc())
    )
    rows = db.execute(stmt).all()
    return [
        {
            "document_id": r.id,
            "filename": r.filename,
            "page_count": r.page_count,
            "chunk_count": r.chunk_count,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


@app.delete("/documents/{document_id}")
def delete_document(
    document_id: int, db: Session = Depends(get_db)
) -> dict[str, object]:
    doc = db.get(Document, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    db.delete(doc)
    db.commit()
    return {"deleted": True, "document_id": document_id}


@app.post("/query")
def query_documents(
    payload: QueryRequest,
    db: Session = Depends(get_db),
) -> dict[str, object]:
    results = hybrid_search(
        db=db,
        query=payload.query,
        top_k=payload.top_k,
        document_id=payload.document_id,
    )
    answer = build_grounded_answer(payload.query, results)
    return {
        "query": payload.query,
        "retrieval_mode": "hybrid_rrf",
        "answer": answer,
        "citations": results,
    }