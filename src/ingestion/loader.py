import os
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import PyMuPDFLoader, WebBaseLoader


def load_pdfs(data_dir: str) -> List[Document]:
    """
    Walks through a directory, finds all PDFs, and loads them.
    Each page becomes a separate Document object with MetaData (source filename, page number) attached.
    """
    documents = []
    for filename in os.listdir(data_dir):
        if filename.endswith(".pdf"):
            filepath = os.path.join(data_dir, filename)
            loader = PyMuPDFLoader(filepath)
            docs = loader.load()  # returns List[Document], one per page
            print(f"Loaded {len(docs)} pages from {filename}")
            documents.extend(docs)
    return documents


def load_urls(urls: List[str]) -> List[Document]:
    """
    Loads Webpages. Useful when your knowledge base includes documentation sites or articles, not just PDFs.
    """
    loader = WebBaseLoader(urls)
    documents = loader.load()
    print(f"Loaded {len(documents)} web documents")
    return documents