import pytest
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from langchain_core.documents import Document
from src.ingestion.chunker import chunk_documents
from src.retrieval.sparse import BM25Retriever
from src.retrieval.dense import DenseRetriever


# ---- Fixtures ----------------------------

@pytest.fixture
def sample_documents():
    """Creates Sample Documents for testing without needing real PDFs."""
    return [
        Document(
            page_content="The Reserve Bank of India sets monetary policy and controls interest rates.",
            metadata={"source": "rbi_policy.pdf", "page": 1, "chunk_id": 0}
        ),
        Document(
            page_content="Inflation targeting is a central bank policy of maintaining price stability.",
            metadata={"source": "economics.pdf", "page": 3, "chunk_id": 1}
        ),
        Document(
            page_content="Python is a programming language widely used for data science and AI.",
            metadata={"source": "programming.pdf", "page": 1, "chunk_id": 2}
        ),
        Document(
            page_content="Machine learning models require large datasets for training.",
            metadata={"source": "ml_guide.pdf", "page": 5, "chunk_id": 3}
        ),
        Document(
            page_content="The repo rate is the rate at which RBI lends money to commercial banks.",
            metadata={"source": "rbi_policy.pdf", "page": 2, "chunk_id": 4}
        ),
    ]

@pytest.fixture
def bm25_retriever(sample_documents):
    return BM25Retriever(sample_documents)


# --- Chunker Tests ----------------------------------------------

def test_chunker_produces_chunks():
    """Chunker ideally should split a long document into multiple chunks."""
    long_doc = Document(
        page_content="Word " * 300,  # so total 1500 characters
        metadata={"source": "test.pdf", "page": 1}
    )
    chunks = chunk_documents([long_doc], chunk_size=512, chunk_overlap=64)
    assert len(chunks) > 1, "Long document should produce multiple chunks"


def test_chunker_preserves_metadata():
    """Chunker must carry the metadata from the parent document to all the chunks."""
    doc = Document(
        page_content="Word" * 300,
        metadata={"source": "test.pdf", "page": 5}
    )
    chunks = chunk_documents([doc], chunk_size=512, chunk_overlap=64)
    for chunk in chunks:
        assert chunk.metadata.get("source") == "test.pdf"
        assert chunk.metadata.get("page") == 5


def test_chunker_add_chunk_id():
    """Chunker should add the given chunk_id to every chunk's metadata."""
    doc = Document(
        page_content="Word" * 200,
        metadata={"source": "test.pdf", "page": 1}
    )
    chunks = chunk_documents([doc], chunk_size=256, chunk_overlap=32)  # I think here when the method 'chunk_documents' will be called, then after that the metadata dict will also contain 'chunk_id' as a key, and corresponding value of chunk_id as that key's value
    for chunk in chunks:
        assert "chunk_id" in chunk.metadata
        assert isinstance(chunk.metadata["chunk_id"], int)


def test_chunker_overlap():
    """
    With some Overlap being there, the end of chunk N should appear at the start of chunk N+1, and this verifies that the boundary sentences aren't lost.
    """

    # Creating some text where we can identify overlap
    text = "Alpha Beta Gamma " * 100   # it's a predictable content
    doc = Document(page_content=text, metadata={"source": "test.pdf", "page": 1})
    chunks = chunk_documents([doc], chunk_size=200, chunk_overlap=50)

    if len(chunks) >= 2:
        # Last 50 characters of chunk 0 should appear somewhere in chunk 1
        end_of_chunk_0 = chunks[0].page_content[-15:]
        assert end_of_chunk_0 in chunks[1].page_content, "Overlapping Content should appear in the next chunk"


def test_chunker_handling_empty_documents():
    """Chunker should handle empty input gracefully."""
    chunks = chunk_documents([], chunk_size=512, chunk_overlap=64)
    assert chunks == []


# --- BM25 Retriever Tests ---------------------------------------------

def test_bm25_returns_results(bm25_retriever):
    """BM25 should return results for a valid query."""
    results = bm25_retriever.retrieve("interest rates RBI", top_k=3)
    assert len(results) > 0


def test_bm25_relevance(bm25_retriever):
    """BM25 should rank domain-relevant chunks higher than unrelated ones."""
    results = bm25_retriever.retrieve("RBI repo rate", top_k=3)
    # So the RBI-related chunks should appear in the top 3
    sources = [doc.metadata.get("source") for doc in results]
    assert "rbi_policy.pdf" in sources, "RBI query should retrieve RBI documents"


def test_bm25_top_k_respected(bm25_retriever, sample_documents):
    """BM25 should return at most top_k results."""
    results = bm25_retriever.retrieve("the", top_k=2)
    assert len(results) == 2


def test_bm25_different_queries_give_different_results(bm25_retriever):
    """Different queries should produce different top results."""
    rbi_results = bm25_retriever.retrieve("RBI Monetary Policy", top_k=1)
    ml_results = bm25_retriever.retrieve("machine learning datasets", top_k=1)
    assert rbi_results[0].page_content != ml_results[0].page_content



# --- Dense Retriever Tests --------------------------------------------------------

# Note: that Dense Retriever Tests require real ChromaDB instance. These tests are marked as integration tests -- to be skipped during unit test runs.
# Run these with: pytest tests/ -m integration

@pytest.mark.integration
def test_dense_retriever_requires_vectorstore():
    """
    Dense retriever integration test -- should require vectorstore to be built first.
    Run: python ingest.py then pytest tests/ -m integration
    """
    from src.vectorstore.chroma_store import load_vectorstore

    try:
        vs = load_vectorstore()
        retriever = DenseRetriever(vs)
        results = retriever.retrieve("what is the document about", top_k=3)
        assert len(results) > 0
        assert all(hasattr(doc, "page_content") for doc in results)

    except Exception as e:
        pytest.skip(f"Vectorstore Not Available: {e}")



# --- Hybrid Retriever Tests ---------------------------

@pytest.mark.integration
def test_hybrid_deduplication(sample_documents):
    """
    Hybrid Retriever should deduplicate chunks that appear in both dense and sparse results.
    """
    from src.retrieval.hybrid import HybridRetriever
    from unittest.mock import MagicMock

    # Mocking the Vectorstore to return the known documents
    mock_vs = MagicMock()
    mock_vs.similarity_search.return_value = sample_documents[:3]

    retriever = HybridRetriever(mock_vs, sample_documents)

    # Forcing BM25 to also return the first document (overlap)
    # Result should deduplicate it
    results = retriever.retrieve("RBI interest rates", final_k=3)

    # Checking of no duplicates being there by content fingerprint
    seen = set()
    for doc in results:
        key = doc.page_content[:100]
        assert key not in seen, "Duplicate chunk found in hybrid results"
        seen.add(key)





