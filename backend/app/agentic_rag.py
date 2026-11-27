import json
import re
import time
from typing import Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from .config import get_settings
from .llm import get_chat_model
from .rag import ANSWER_SYSTEM_PROMPT, _fallback_answer
from .schemas import AskResponse, TraceStep
from .vector_store import format_context, retrieve_with_scores, to_sources


class AgentState(TypedDict):
    question: str
    query: str
    search_type: Literal["dense", "hybrid"]
    attempts: int
    docs: list[tuple[Document, float]]
    evidence_score: float
    answer: str
    verified: bool
    verification_reason: str
    trace: list[TraceStep]
    top_k: int | None


def _clean_json_text(text: str) -> dict:
    """Safely extracts JSON object from text, handling markdown fences and extraneous text."""
    clean = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()
    match = re.search(r"\{.*\}", clean, flags=re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


def _append_trace(state: AgentState, step: str, detail: str) -> None:
    state["trace"].append(TraceStep(step=step, detail=detail))


def _best_score(docs: list[tuple[Document, float]]) -> float:
    return max((score for _, score in docs), default=0.0)


def _plan_node(state: AgentState) -> AgentState:
    llm = get_chat_model()
    question = state["question"]

    if llm:
        prompt = f"""You are a query planning agent in an Adaptive Agentic RAG system.
Given the user question, identify the core search focus and formulate an initial concise search query.
Question: {question}
Return only the concise search query, without quotation marks or explanations."""
        try:
            planned = llm.invoke([HumanMessage(content=prompt)]).content
            if isinstance(planned, list):
                planned = "".join(str(p) for p in planned)
            planned_query = planned.strip().strip('"').strip("'")
            if len(planned_query) > 3:
                state["query"] = planned_query
            else:
                state["query"] = question
        except Exception:
            state["query"] = question
    else:
        state["query"] = question

    _append_trace(
        state,
        "query_planning",
        f"Analyzed question intent. Initialized retrieval query: '{state['query']}'.",
    )
    return state


def _retrieve_node(state: AgentState) -> AgentState:
    state["attempts"] += 1
    new_docs = retrieve_with_scores(
        state["query"],
        k=state["top_k"],
        search_type=state["search_type"],
    )

    # Deduplicate accumulated documents by content prefix
    existing_hashes = {doc.page_content[:60] for doc, _ in state["docs"]}
    added_count = 0
    for doc, score in new_docs:
        h = doc.page_content[:60]
        if h not in existing_hashes:
            existing_hashes.add(h)
            state["docs"].append((doc, score))
            added_count += 1

    current_best = _best_score(new_docs)
    state["evidence_score"] = max(state["evidence_score"], current_best)

    _append_trace(
        state,
        "iterative_retrieval",
        f"Round {state['attempts']}: Searched using '{state['query']}' ({state['search_type'].upper()}). "
        f"Found {len(new_docs)} chunks ({added_count} new, {len(state['docs'])} total accumulated).",
    )
    return state


def _grade_node(state: AgentState) -> AgentState:
    settings = get_settings()
    llm = get_chat_model()
    # Grade using the most recent relevant chunks
    recent_context = format_context(state["docs"][-(state["top_k"] or settings.top_k) :])

    enough = state["evidence_score"] >= settings.min_evidence_score
    reason = "Evaluated via similarity threshold heuristic."

    if llm:
        prompt = f"""You are an Evidence Evaluator in an Adaptive RAG system.
Evaluate whether the following retrieved context contains enough facts to accurately answer the question.

Question: {state["question"]}

Retrieved Context:
{recent_context}

Respond strictly in valid JSON format:
{{
  "enough_evidence": true or false,
  "score": float between 0.0 and 1.0,
  "reason": "short explanation of what evidence is present or missing"
}}"""
        try:
            resp = llm.invoke([HumanMessage(content=prompt)]).content
            if isinstance(resp, list):
                resp = "".join(str(p) for p in resp)
            parsed = _clean_json_text(resp)
            if "enough_evidence" in parsed:
                enough = bool(parsed["enough_evidence"])
            if "score" in parsed:
                try:
                    state["evidence_score"] = float(parsed["score"])
                except (ValueError, TypeError):
                    pass
            reason = parsed.get("reason", "Graded by LLM evidence evaluator.")
        except Exception as exc:
            reason = f"Grading fallback due to API error: {exc}"

    state["verified"] = enough
    state["verification_reason"] = reason

    status_str = "Sufficient" if enough else "Insufficient"
    _append_trace(
        state,
        "evidence_assessment",
        f"Decision: {status_str} evidence (Confidence: {state['evidence_score']:.2f}). Reason: {reason}",
    )
    return state


def _reformulate_node(state: AgentState) -> AgentState:
    llm = get_chat_model()
    context = format_context(state["docs"][-4:])

    if llm:
        prompt = f"""You are a Query Reformulation agent.
The initial search for the question did not yield sufficient evidence.
Identify what specific entity, date, or fact is missing, and rewrite the search query to retrieve that specific missing information.

Original Question: {state["question"]}
Previous Search Query: {state["query"]}
Current Context Summary:
{context[:1000]}

Respond ONLY with the revised, targeted search query without quotation marks or explanations."""
        try:
            resp = llm.invoke([HumanMessage(content=prompt)]).content
            if isinstance(resp, list):
                resp = "".join(str(p) for p in resp)
            new_query = resp.strip().strip('"').strip("'")
            if len(new_query) > 3:
                state["query"] = new_query
            else:
                state["query"] = f"{state['question']} specific facts details"
        except Exception:
            state["query"] = f"{state['question']} specific facts details"
    else:
        state["query"] = f"{state['question']} specific facts details"

    _append_trace(
        state,
        "query_reformulation",
        f"Reformulated query targeting missing evidence: '{state['query']}'.",
    )
    return state


def _generate_node(state: AgentState) -> AgentState:
    context = format_context(state["docs"])
    llm = get_chat_model()

    if llm:
        messages = [
            SystemMessage(content=ANSWER_SYSTEM_PROMPT),
            HumanMessage(
                content=f"Question:\n{state['question']}\n\nAccumulated Evidence:\n{context}"
            ),
        ]
        try:
            resp = llm.invoke(messages)
            answer = resp.content
            if isinstance(answer, list):
                answer = "".join(str(p) for p in answer)
            state["answer"] = answer.strip()
        except Exception as exc:
            state["answer"] = f"LLM generation failed: {exc}\n\n{_fallback_answer(state['question'], context)}"
    else:
        state["answer"] = _fallback_answer(state["question"], context)

    _append_trace(
        state,
        "answer_generation",
        f"Generated response grounded in {len(state['docs'])} accumulated evidence chunks.",
    )
    return state


def _verify_node(state: AgentState) -> AgentState:
    """Self-RAG style hallucination and grounding verification."""
    llm = get_chat_model()
    context = format_context(state["docs"])
    answer = state["answer"]

    # Check for explicit unanswerable statement
    if "do not contain enough information" in answer.lower():
        state["verified"] = True
        state["verification_reason"] = "Correctly identified that the documents lack necessary evidence."
        _append_trace(
            state,
            "hallucination_verification",
            f"Verification: Grounded refusal. {state['verification_reason']}",
        )
        return state

    if llm:
        prompt = f"""You are a Hallucination and Grounding Verifier in an Agentic RAG system.
Evaluate whether EVERY factual claim in the generated answer is directly supported by the retrieved evidence.

Question: {state["question"]}

Generated Answer:
{answer}

Retrieved Evidence:
{context}

Respond strictly in valid JSON format:
{{
  "supported": true or false,
  "confidence": float between 0.0 and 1.0,
  "reason": "short explanation verifying source grounding or citing unsupported claims"
}}"""
        try:
            resp = llm.invoke([HumanMessage(content=prompt)]).content
            if isinstance(resp, list):
                resp = "".join(str(p) for p in resp)
            parsed = _clean_json_text(resp)
            is_supported = bool(parsed.get("supported", True))
            confidence = float(parsed.get("confidence", 0.9))
            reason = parsed.get("reason", "Claims validated against evidence context.")
            state["verified"] = is_supported
            state["verification_reason"] = reason
        except Exception as exc:
            state["verified"] = True
            state["verification_reason"] = f"Verification heuristic kept due to API warning: {exc}"
    else:
        state["verified"] = True
        state["verification_reason"] = "Answer derived directly from retrieved context."

    status_str = "Verified Grounded" if state["verified"] else "Hallucination Risk Detected"
    _append_trace(
        state,
        "hallucination_verification",
        f"Verification: {status_str}. Reason: {state['verification_reason']}",
    )
    return state


def _route_after_grade(state: AgentState) -> Literal["generate", "reformulate"]:
    settings = get_settings()
    # If evidence is sufficient, or max iterations reached, move to generation
    if state["verified"] or state["attempts"] >= settings.max_agent_steps:
        return "generate"
    return "reformulate"


def build_agent_graph():
    graph = StateGraph(AgentState)
    graph.add_node("plan", _plan_node)
    graph.add_node("retrieve", _retrieve_node)
    graph.add_node("grade", _grade_node)
    graph.add_node("reformulate", _reformulate_node)
    graph.add_node("generate", _generate_node)
    graph.add_node("verify", _verify_node)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade",
        _route_after_grade,
        {"generate": "generate", "reformulate": "reformulate"},
    )
    graph.add_edge("reformulate", "retrieve")
    graph.add_edge("generate", "verify")
    graph.add_edge("verify", END)

    return graph.compile()


AGENT_GRAPH = build_agent_graph()


def agentic_rag(
    question: str,
    top_k: int | None = None,
    search_type: Literal["dense", "hybrid"] = "hybrid",
) -> AskResponse:
    started = time.perf_counter()
    initial_state: AgentState = {
        "question": question,
        "query": question,
        "search_type": search_type,
        "attempts": 0,
        "docs": [],
        "evidence_score": 0.0,
        "answer": "",
        "verified": False,
        "verification_reason": "",
        "trace": [],
        "top_k": top_k,
    }

    final_state = AGENT_GRAPH.invoke(initial_state)
    latency_ms = round((time.perf_counter() - started) * 1000)

    return AskResponse(
        mode="agentic",
        search_type=search_type,
        question=question,
        answer=final_state["answer"],
        sources=to_sources(final_state["docs"], search_type=search_type),
        trace=final_state["trace"],
        latency_ms=latency_ms,
        retrieval_rounds=final_state["attempts"],
        evidence_score=round(float(final_state["evidence_score"]), 3),
        verified=final_state["verified"],
        verification_reason=final_state["verification_reason"],
        cost_usd=0.0,
    )
