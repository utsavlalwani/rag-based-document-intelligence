import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.documents import Document
from langfuse.langchain import CallbackHandler

from src.vectorstore.chroma_store import load_vectorstore
from src.retrieval.hybrid import HybridRetriever
from src.chain.rag_chain import build_rag_chain
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="RAG Document Intelligence API",
    description="Hybrid Retrieval RAG Pipeline with BGE Embeddings and Groq LLM",
    version="1.0.0"
)

# Module-level singletons -- loaded once at startup, then reused per request
vectorstore = None
rag_chain = None
all_chunks_cache = None


def get_langfuse_handler():
    """Return a Langfuse callback handler if Langfuse env vars are set, else None.
    Auth and host are read from env by the Langfuse SDK
    (LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST)."""
    if not os.getenv("LANGFUSE_PUBLIC_KEY") or not os.getenv("LANGFUSE_SECRET_KEY"):
        return None
    try:
        return CallbackHandler()
    except Exception:
        return None


@app.on_event("startup")
async def startup():
    global vectorstore, rag_chain, all_chunks_cache

    print("Loading Vectorstore from disk...")
    vectorstore = load_vectorstore()

    print("Loading all chunks for BM25 index...")
    raw = vectorstore.get()  # returns dict with 'documents' and 'metadatas'
    all_chunks_cache = [
        Document(page_content=text, metadata=meta)
        for text, meta in zip(raw['documents'], raw['metadatas'])
    ]

    print(f"BM25 index will cover {len(all_chunks_cache)} chunks")

    retriever = HybridRetriever(vectorstore, all_chunks_cache)
    rag_chain = build_rag_chain(retriever)

    print("RAG service ready.")
    print(f"Total Chunks Indexed: {vectorstore._collection.count()}")


# --- Request / Response Schemas ---------------------------------

class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = 5

    class Config:
        json_schema_extra = {
            "example": {
                "question": "What is the main topic discussed in the documents?",
                "top_k": 5
            }
        }


class SourceChunk(BaseModel):
    content_preview: str  # first 200 characters of the chunk
    source_file: str  # original PDF filename
    page: int  # page number in the original document
    chunk_id: int  # chunk index for traceability


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceChunk]
    num_chunks_retrieved: int


class HealthResponse(BaseModel):
    status: str
    chunks_indexed: int
    embedding_model: str
    llm_provider: str


# --- Endpoints -----------------------------------------

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    The Main RAG Query Endpoint -- Accepts a question, retrieves relevant document chunks, generates a grounded answer with source citations.
    """
    if rag_chain is None:
        raise HTTPException(
            status_code=503,
            detail="Service Not Initialized yet. Please wait."
        )

    try:
        # Attach Langfuse handler if configured
        callbacks = []
        lf_handler = get_langfuse_handler()
        if lf_handler:
            callbacks.append(lf_handler)

        config = {"callbacks": callbacks} if callbacks else {}

        result = rag_chain.invoke({"question": request.question, "top_k": request.top_k}, config=config)

        # Building the source chunks for the response
        sources = []
        for doc in result.get("source_docs", []):
            sources.append(SourceChunk(
                content_preview=doc.page_content[:200],
                source_file=os.path.basename(
                    doc.metadata.get("source", "unknown")
                ),
                page=int(doc.metadata.get("page", 0)),
                chunk_id=int(doc.metadata.get("chunk_id", -1))
            ))

        return QueryResponse(
            question=request.question,
            answer=result.get("answer", "No answer generated."),
            sources=sources,
            num_chunks_retrieved=len(sources)
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health", response_model=HealthResponse)
async def health():
    """
    Health Check Endpoint. Returns service status and configuration.
    """
    chunks = 0
    if vectorstore is not None:
        try:
            chunks = vectorstore._collection.count()
        except Exception:
            pass

    return HealthResponse(
        status="ok" if rag_chain is not None else "initializing",
        chunks_indexed=chunks,
        embedding_model="BAAI/bge-large-en-v1.5",
        llm_provider="Groq (llama-3.1-8b-instant)"
    )


@app.get("/")
async def root():
    return {
        "message": "RAG Document Intelligence API",
        "docs": "/docs",
        "health": "/health"
    }

