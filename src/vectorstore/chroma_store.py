import os
from typing import List
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from dotenv import load_dotenv

load_dotenv()


def get_embedding_model():
    """
    BAAI/bge-large-en-v1.5 -- Best free local embedding model for English RAG. Runs entirely on our CPU/GPU via sentence-transformers. No API key, no cost, no internet required after the first download (~1.3 GB).

    The query_instruction is REQUIRED for bge models -- without it, the retrieval quality drops significantly. bge was trained with this prefix on queries to distinguish query embeddings from document embeddings. Document embeddings do NOT get this prefix (encode_kwargs handles this).

    Always use the SAME model for ingestion AND query -- mixing models breaks similarity search.
    """

    return HuggingFaceBgeEmbeddings(
        model_name="BAAI/bge-large-en-v1.5",
        model_kwargs={"device": "cpu"},  # will change this to cuda once I have GPU in my system
        encode_kwargs={"normalize_embeddings": True},
        query_instruction="Represent this sentence for searching relevant passages: "
    )


def build_vectorstore(chunks: List[Document]) -> Chroma:
    """
    Embeds all chunks and persists them to disk.
    ChromaDB stores: the raw text, the vector, and the metadata.
    persist_directory means the DB survives process restarts -- you don't need re-embed on every run.
    """

    embeddings = get_embedding_model()
    persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name="documents",
    )

    print(f"Vectorstore built. {vectorstore._collection.count()} chunks indexed.")
    return vectorstore


def load_vectorstore() -> Chroma:
    """
    Loads an already-built vectorstore from disk.
    Call this at query time -- so not calling build_vectorstore() at that time.
    """

    embeddings = get_embedding_model()
    persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")

    vectorstore = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings,
        collection_name="documents",
    )

    print(f"Vectorstores loaded. {vectorstore._collection.count()} chunks available.")

    return vectorstore


