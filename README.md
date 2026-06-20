# RAG Document Intelligence

Retrieval-augmented Q&A over a private PDF/web corpus. Hybrid retrieval (dense vector + BM25) with cross-encoder re-ranking, grounded answer generation with source citations, Ragas evaluation, and Langfuse tracing.

## Architecture
- **Ingestion (offline):** `data/*.pdf` → PyMuPDF loader → recursive chunking (512/64) → bge-large-en-v1.5 embeddings → ChromaDB (persisted).
- **Query (online):** question → dense top-15 + BM25 top-15 → merge/dedup → cross-encoder rerank → grounded answer (Groq llama-3.1-8b-instant, temp 0) with citations.

## Stack
Python, LangChain (LCEL), ChromaDB, BAAI/bge-large-en-v1.5 (sentence-transformers), rank-bm25, cross-encoder/ms-marco-MiniLM-L-6-v2, Groq, Ragas, Langfuse, FastAPI + Uvicorn.

## Structure
```
src/ingestion/   PDF/web loaders + chunker
src/vectorstore/ embeddings + ChromaDB build/load
src/retrieval/   dense, sparse (BM25), hybrid (+ rerank)
src/chain/       LCEL RAG chain
src/evaluation/  Ragas harness
src/api/         FastAPI app
tests/           pytest
```

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then fill in your keys
```

## Run
```bash
# 1) put PDFs in ./data, then build the index
python ingest.py
# 2) start the API
uvicorn src.api.app:app --reload
```

## Query
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic of the documents?", "top_k": 5}'
```
Interactive docs at `/docs`; health at `/health`.

## Tests
```bash
pytest -m "not integration"   # unit tests
pytest -m integration         # needs a built index + model downloads
```
