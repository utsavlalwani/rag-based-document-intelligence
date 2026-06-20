from typing import List
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi


class BM25Retriever:
    """
    BM25 is a keyword-based Ranking Algorithm. It scores each chunk by how often the query's terms appear in it, weighted by how rare those terms are across all chunks (IDF -- Inverse Document Frequency).

    Dense Retrieval (embeddings) captures the MEANING.
    BM25 captures the EXACT TERMS.
    Together they cover each other's blind spots.
    -- Dense misses the rare technical terms (model names, IDS)
    -- BM25 misses paraphrases and synonyms
    """

    def __init__(self, documents: List[Document]):
        self.documents = documents
        tokenized = [doc.page_content.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized)

    def retrieve(self, query: str, top_k: int = 10) -> List[Document]:
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        # Getting the Indices for top-k scores
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        return [self.documents[i] for i in top_indices]

