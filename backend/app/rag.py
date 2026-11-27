import time
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage

from .llm import get_chat_model
from .schemas import AskResponse, TraceStep
from .vector_store import format_context, retrieve_with_scores, to_sources

ANSWER_SYSTEM_PROMPT = """You are an academic RAG assistant providing reliable, grounded answers.
Answer the user question strictly using only the provided context.
Rules:
1. Ground every statement in the context.
2. If the context does not contain sufficient facts to answer the question, clearly state:
   "The provided documents do not contain enough information to answer this question."
3. Cite the source document at the end of key facts, e.g., (Microsoft.txt) or (Tesla.txt).
4. Be clear, accurate, and concise."""


def _fallback_answer(question: str, context: str) -> str:
    return (
        "LLM generation is offline or unconfigured. Showing top retrieved evidence chunks:\n\n"
        f"Query: {question}\n\n"
        f"{context[:1500]}"
    )


def ordinary_rag(
    question: str,
    top_k: int | None = None,
    search_type: Literal["dense", "hybrid"] = "hybrid",
) -> AskResponse:
    """Conventional baseline RAG: Single retrieval pass + immediate generation."""
    started = time.perf_counter()
    docs = retrieve_with_scores(question, k=top_k, search_type=search_type)
    context = format_context(docs)
    llm = get_chat_model()

    if llm:
        messages = [
            SystemMessage(content=ANSWER_SYSTEM_PROMPT),
            HumanMessage(content=f"Question:\n{question}\n\nRetrieved Context:\n{context}"),
        ]
        try:
            response = llm.invoke(messages)
            answer = response.content
            if isinstance(answer, list):
                answer = "".join(str(part) for part in answer)
        except Exception as exc:
            answer = f"Error calling LLM: {exc}\n\n{_fallback_answer(question, context)}"
    else:
        answer = _fallback_answer(question, context)

    best_score = max((score or 0 for _, score in docs), default=0.0)
    latency_ms = round((time.perf_counter() - started) * 1000)

    return AskResponse(
        mode="ordinary",
        search_type=search_type,
        question=question,
        answer=answer.strip(),
        sources=to_sources(docs, search_type=search_type),
        trace=[
            TraceStep(
                step="single_retrieval",
                detail=f"Retrieved {len(docs)} chunks using {search_type.upper()} search without evidence evaluation.",
            ),
            TraceStep(
                step="direct_generation",
                detail="Synthesized final answer immediately from the initial retrieval context.",
            ),
        ],
        latency_ms=latency_ms,
        retrieval_rounds=1,
        evidence_score=round(float(best_score), 3),
        verified=None,
        verification_reason="Ordinary RAG does not perform post-generation verification.",
        cost_usd=0.0,
    )
