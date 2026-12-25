from fastapi import FastAPI

app = FastAPI(
    title="DocMind RAG API",
    version="0.1.0",
    description="Production RAG & Document Intelligence Engine",
)


@app.get("/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "docmind-rag"}