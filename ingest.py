"""
This is the top-level script to run ingestion. Run this script once to ingest all PDFs present in the ./data/ folder into ChromaDB.
"""

from src.ingestion.loader import load_pdfs
from src.ingestion.chunker import chunk_documents
from src.vectorstore.chroma_store import build_vectorstore

if __name__ == '__main__':
    print("\n=== Loading PDFs ===")
    documents = load_pdfs("./data")

    print("\n=== Chunking ===")
    chunks = chunk_documents(documents, chunk_size=512, chunk_overlap=64)

    print("\n=== Building Vectorstore ===")
    vs = build_vectorstore(chunks)

    print("\n Ingestion Complete. Run: uvicorn src.api.app:app --reload")

