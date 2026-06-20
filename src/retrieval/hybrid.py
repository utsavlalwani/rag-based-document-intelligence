import asyncio
from typing import List, Tuple
from langchain_core.documents import Document
from langchain_chroma import Chroma
from sentence_transformers import CrossEncoder
from .sparse import BM25Retriever


class HybridRetriever:
    """
    Combines Dense (Vector) + Sparse (BM25) retrieval, then re-ranks the merged results with a cross-encoder.

    WHY 3 STAGES?:
    1. Dense Retrieval: fast, captures semantics, top-20 candidates
    2. BM25: fast, captures exact terms (words/phrases/etc.), top-20 candidates
    3. Cross-encoder re-ranker: SLOW but highly accurate.
    It looks at (query, chunk) together as a pair -- much richer signal than independent embeddings.
    We only run it on the ~30 merged candidates, not all chunks.
    This is the 'precision-recall tradeoff' in practice.
    """

    def __init__(self, vectorstore: Chroma, all_chunks: List[Document]):
        self.vectorstore = vectorstore
        self.bm25 = BM25Retriever(all_chunks)
        # The below Cross-encoder is trained on MS MARCO passage ranking -- it scores (query, passage) pairs for relevance.
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def retrieve(self, query: str, dense_k: int = 15, sparse_k: int = 15, final_k: int = 15) -> List[Document]:
        # Stage 1: Dense retrieval
        dense_results = self.vectorstore.similarity_search(query, k=dense_k)

        # Stage 2: Sparse Retrieval
        sparse_results = self.bm25.retrieve(query, top_k=sparse_k)

        # Stage 3: Merging + Deduplication by Content
        seen = set()
        merged = []
        for doc in dense_results + sparse_results:
            key = doc.page_content[:100]  # Taking first 100 characters as fingerprint
            if key not in seen:
                seen.add(key)
                merged.append(doc)

        # Stage 4: Re-ranking with Cross Encoder
        pairs = [(query, doc.page_content) for doc in merged]
        scores = self.reranker.predict(pairs)

        # Sorting by re-ranker score in descending order
        ranked = sorted(zip(scores, merged), key=lambda x: x[0], reverse=True)

        top_docs = [doc for _, doc in ranked[:final_k]]
        print(f" Retrieved: dense={len(dense_results)}, sparse={len(sparse_results)}, merged={len(merged)}, after re-ranking={len(top_docs)}")

        return top_docs


    # -- Adding the Async method for retrieval ----
    async def retrieve_async(self, query: str, final_k: int = 5):
        """
        Async version of retrieve() -- it runs the dense and sparse retrieval in parallel using asyncio.to_thread.
        Will use this in the FastAPI endpoint instead of (synchronous) retrieve() for better concurrency under simultaneous requests.
        """
        dense_task = asyncio.to_thread(
            self.vectorstore.similarity_search, query, k=15
        )
        sparse_task = asyncio.to_thread(
            self.bm25.retrieve, query, top_k=15
        )
        dense_results, sparse_results = await asyncio.gather(
            dense_task, sparse_task
        )

        # Merging + Deduplication (same logic as the synchronous version)
        seen = set()
        merged = []
        for doc in dense_results + sparse_results:
            key = doc.page_content[:100]
            if key not in seen:
                seen.add(key)
                merged.append(doc)

        # Re-ranking with Cross-Encoder
        pairs = [(query, doc.page_content) for doc in merged]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(scores, merged), key=lambda x: x[0], reverse=True)
        return [doc for _, doc in ranked[:final_k]]


