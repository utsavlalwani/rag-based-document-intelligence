import os
from typing import List
from langchain_core.documents import Document
from langchain_chroma import Chroma


class DenseRetriever:
    """
    For Dense Retrieval using vector similarity search against ChromaDB.

    This is a standalone wrapper around ChromaDB's similarity_search so that dense retrieval can be used independently or as part of the hybrid retriever. Separating dense retrieval into its own file means we can unit test it in isolation.
    """

    def __init__(self, vectorstore: Chroma):
        self.vectorstore = vectorstore

    def retrieve(self, query: str, top_k: int = 15) -> List[Document]:
        """
        Retrieves top_k 'most semantically similar' chunks to the query (it means having most similar meaning as that of the query even if different words/phrases/sentences/etc. are used).

        similarity_search embeds the query using the same embedding model that's used during ingestion, then runs HNSW approximate nearest-neighbour search against stored vectors.

        Returns Document Objects with page_content and metadata intact.
        """

        results = self.vectorstore.similarity_search(query, k=top_k)
        print(f"Dense Retrieval: {len(results)} chunks retrieved")
        return results

    def retrieve_with_scores(self, query: str, top_k: int = 15) -> List[tuple]:
        """
        Same as retrieve() but also returns 'similarity scores'.
        Useful for debugging - lets you see how similar each chunk is to the query.
        Score range is -- 0.0 (unrelated) to 1.0 (identical).
        """

        results = self.vectorstore.similarity_search_with_relevance_scores(query, k=top_k)

        for doc, score in results:
            print(f"  Score: {score:.3f} | {doc.page_content[:80]}...")

        return results


