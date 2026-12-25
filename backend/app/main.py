from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.db import check_db_health, init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="DocMind RAG API",
    version="0.1.0",
    description="Production RAG & Document Intelligence Engine",
    lifespan=lifespan,
)


@app.get("/health")
def health_check() -> dict[str, str]:
    try:
        db_status = check_db_health()
    except Exception as exc:
        raise HTTPException(
            status_code=503, detail=f"Database unavailable: {exc}"
        ) from exc
    return {"status": "ok", "service": "docmind-rag", **db_status}