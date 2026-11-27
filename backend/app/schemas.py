from typing import Any, Literal
from pydantic import BaseModel, Field


class Source(BaseModel):
    source: str
    score: float | None = None
    search_type: str | None = "dense"
    excerpt: str


class TraceStep(BaseModel):
    step: str
    detail: str
    timestamp_ms: int | None = None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)
    mode: Literal["ordinary", "agentic"] = "agentic"
    search_type: Literal["dense", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=10)


class AskResponse(BaseModel):
    mode: str
    search_type: str = "hybrid"
    question: str
    answer: str
    sources: list[Source]
    trace: list[TraceStep]
    latency_ms: int
    retrieval_rounds: int
    evidence_score: float | None = None
    verified: bool | None = None
    verification_reason: str | None = None
    cost_usd: float = 0.0  # 100% Zero-cost architecture


class CompareRequest(BaseModel):
    question: str = Field(..., min_length=3)
    search_type: Literal["dense", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=10)


class CompareResponse(BaseModel):
    question: str
    search_type: str
    ordinary: AskResponse
    agentic: AskResponse
    latency_difference_ms: int
    extra_rounds: int
    summary: str


class DocumentInfo(BaseModel):
    filename: str
    size_kb: float
    chunks_count: int
    extension: str


class HealthResponse(BaseModel):
    status: str
    documents_indexed: int
    llm_provider: str
    llm_model: str
    embedding_model: str
    available_documents: list[str] = []


class BenchmarkQuestion(BaseModel):
    id: int
    category: str
    question: str
    expected: str


class BenchmarkQuestionResult(BaseModel):
    id: int
    category: str
    question: str
    expected: str
    ordinary_answer: str
    agentic_answer: str
    ordinary_correct: bool
    agentic_correct: bool
    ordinary_latency_ms: int
    agentic_latency_ms: int
    ordinary_rounds: int
    agentic_rounds: int
    agentic_verified: bool | None


class BenchmarkSummary(BaseModel):
    total_questions: int
    ordinary_accuracy: float
    agentic_accuracy: float
    ordinary_avg_latency_ms: float
    agentic_avg_latency_ms: float
    ordinary_avg_rounds: float
    agentic_avg_rounds: float
    results: list[BenchmarkQuestionResult]
