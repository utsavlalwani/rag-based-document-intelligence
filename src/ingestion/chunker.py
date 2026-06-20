from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(documents: List[Document], chunk_size: int = 512, chunk_overlap: int = 64) -> List[Document]:
    """
    Splits each document into small overlapping chunks.

    Why RecursiveCharacterTextSplitter? - Because it tries to split paragraph-breaks first (\n\n), then sentence breaks (\n), then words, then characters.
    This means that the chunks respect natural language boundaries instead of cutting mid-sentence.

    :param chunk_size = 512:  ~512 characters per chunk. At ~4 chars/token, that's ~128 tokens -- which is small enough for precise retrieval, large enough to hold a full paragraph of context.

    :param chunk_overlap = 64: The last 64 characters of chunk N are repeated at the start of chunk N+1. This ensures a sentence that straddles a boundary isn't lost.

    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],  # priority order of separators
        length_function=len,
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        print("No chunks produced (empty or non-text input).")
        return []

    # Adding chunk index to metadata so that we can trace it back later
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
        chunk.metadata["chunk_size"] = len(chunk.page_content)

    print(f"Created {len(chunks)} chunks from {len(documents)} documents")
    print(f"Avg chunk size: {sum(len(c.page_content) for c in chunks) // len(chunks)} chars")
    return chunks

