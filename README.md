# DocMind RAG — Document Intelligence Engine

![CI](https://github.com/devyadav003/docmind-rag/actions/workflows/ci.yml/badge.svg)

A full-stack **Retrieval-Augmented Generation (RAG)** and document intelligence platform built with **Python (FastAPI)**, **PostgreSQL 17 (`pgvector`)**, **React (Vite)**, and **Docker**. Ingests multi-page technical PDFs, indexes 384-dimensional chunk embeddings, and retrieves grounded answers with verifiable **`[Page X]`** citations using **Hybrid Search (Vector + Full-Text RRF)**.

![DocMind RAG UI](docs/demo.png)

## Architecture & Engineering Highlights
- **Page-Aware Ingestion Pipeline:** Extracts PDF text page-by-page (`pypdf`) and splits content into overlapping 800-character chunks (150-char overlap) on clean word boundaries, preserving `page_number` metadata for every chunk.
- **Unified Vector + Relational Storage:** Runs containerized PostgreSQL 17 with `pgvector` and SQLAlchemy 2.0, storing document metadata and 384-dimensional L2-normalized vectors in a single ACID-compliant database.
- **Hybrid Retrieval with Reciprocal Rank Fusion (RRF):** Combines `pgvector` cosine similarity with PostgreSQL full-text search (`to_tsvector` / `ts_rank_cd`) using scale-invariant RRF (`1 / (60 + rank)`), balancing semantic relevance with exact technical keyword matches.
- **Full-Stack Demo UI:** Dark-mode React + Vite interface for uploading PDFs, managing indexed documents, filtering queries by document, and inspecting RRF / vector / keyword citation scores.
- **Automated CI Quality Gates:** `pytest` integration suite verified in GitHub Actions against a live `pgvector:pg17` service container alongside automated React/Vite production builds.

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Verifies API status, PostgreSQL connectivity, and `pgvector` extension readiness |
| `POST` | `/documents/upload` | Parses a PDF, chunks text with page tracking, generates embeddings, and indexes chunks |
| `GET` | `/documents` | Lists all indexed documents with page counts and chunk counts |
| `DELETE` | `/documents/{document_id}` | Deletes a document and cascades deletion to all associated vector chunks |
| `POST` | `/query` | Executes hybrid RRF search and returns a grounded answer with ranked page citations |

## Quick Start (Local Development)

### 1. Start PostgreSQL + `pgvector`
```bash
docker compose up -d
```

### 2. Run the FastAPI Backend
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r backend/requirements.txt
python -m uvicorn app.main:app --reload --app-dir backend
```
Interactive Swagger docs: `http://127.0.0.1:8000/docs`

### 3. Run the React Frontend
```bash
cd frontend
npm install
npm run dev
```
Web UI: `http://localhost:5173`

### 4. Run Automated Tests
```bash
pytest -v
```

## Roadmap
- [x] **Phase 1:** FastAPI backend scaffold & `/health` endpoint
- [x] **Phase 1b:** Dockerized PostgreSQL 17 + `pgvector` & SQLAlchemy vector schema
- [x] **Phase 2:** PDF upload, page-aware overlapping chunker, and vector indexing
- [x] **Phase 3:** Hybrid search (`pgvector` + PostgreSQL full-text RRF) & grounded page citations
- [x] **Phase 4:** React upload & citation query UI
- [x] **Phase 5:** Automated `pytest` integration suite & GitHub Actions CI






## end of document