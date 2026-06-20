from typing import List, Dict
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,    # are the claims in the answer supported by the context?
    answer_relevancy,  # does the answer address the question asked?
    context_precision,  # are the retrieved chunks actually useful?
)
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
import os
from dotenv import load_dotenv

load_dotenv()


def run_ragas_evaluation(test_cases: List[Dict]) -> Dict:
    """
    test_cases is a list of dicts, each with:
    {
        "question": "What is X?",
        "answer": "X is ...",  <- LLM's answer
        "contexts": ["chunk1", ...], <- retrieved chunks (as strings)
        "ground_truth": "X is ..."  <- our reference answer
    }
    """
    dataset = Dataset.from_list(test_cases)

    judge_llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0,
        groq_api_key=os.getenv("GROQ_API_KEY")
    )

    embeddings = HuggingFaceBgeEmbeddings(
        model_name="BAAI/bge-large-en-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
        query_instruction="Represent this sentence for searching relevant passages: "
    )

    results = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=judge_llm,
        embeddings=embeddings
    )

    print("\n=== Ragas Evaluation Results ===")
    print(f"Faithfulness:          {results['faithfulness']:.3f}   (1.0 = perfect)")
    print(f"Answer Relevancy:      {results['answer_relevancy']:.3f}    (1.0 = perfect)")
    print(f"Context Precision:     {results['context_precision']:.3f}   (1.0 = perfect)")

    return results







