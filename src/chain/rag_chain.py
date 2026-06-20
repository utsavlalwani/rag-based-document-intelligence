import os
from typing import List, Dict, Any
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()


def format_context(docs: List[Document]) -> str:
    """
    Formats retrieved chunks into a single context string.
    Each chunk is clearly separated and labelled with its source.
    This is what gets 'injected' into the prompt.
    """

    parts = []

    for i, doc in enumerate(docs):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        parts.append(
            f"[Source {i + 1}: {os.path.basename(source)}, page {page}]\n"
            f"{doc.page_content}"
        )

    return "\n\n---\n\n".join(parts)


SYSTEM_PROMPT = """You are a precise document assistant.
Answer the user's questions using only the context provided below.
If the answer is not in the context, say I don't have enough information in the provided documents to answer this.
Always cite which sources you used in your answer.

Context:
{context}"""

USER_PROMPT = "{question}"


def build_rag_chain(retriever):
    """
    Builds a LangChain LCEL chain.
    Chain flow: {question, top_k} -> retrieve -> format_context -> prompt -> LLM -> parse
    Rate limit: 30 req/min on Groq free tier.
    """
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY"),
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", USER_PROMPT),
    ])

    def retrieve_and_format(inputs: Dict[str, Any]) -> Dict[str, Any]:
        question = inputs["question"]
        top_k = inputs.get("top_k") or 5
        docs = retriever.retrieve(question, final_k=top_k)
        return {
            "context": format_context(docs),
            "question": question,
            "source_docs": docs,
        }

    chain = (
        retrieve_and_format
        | {
            "answer": prompt | llm | StrOutputParser(),
            "source_docs": lambda x: x["source_docs"],
            "context": lambda x: x["context"],
        }
    )
    return chain

