import json
import os
import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .agentic_rag import agentic_rag
from .config import ROOT_DIR, get_settings
from .rag import ordinary_rag
from .schemas import (
    AskRequest,
    AskResponse,
    BenchmarkQuestion,
    BenchmarkSummary,
    CompareRequest,
    CompareResponse,
    DocumentInfo,
    HealthResponse,
)
from .vector_store import (
    add_document_file,
    get_indexed_documents_summary,
    indexed_document_count,
    reindex_all_documents,
)

app = FastAPI(
    title="Adaptive Agentic RAG API",
    description="Adaptive Agentic Retrieval-Augmented Generation for Multi-Step QA with LangGraph, ChromaDB, and Hybrid Search.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

EVAL_DIR = ROOT_DIR / "backend" / "evaluation"
QUESTIONS_FILE = EVAL_DIR / "questions.json"
RESULTS_JSON_FILE = EVAL_DIR / "results.json"


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    docs = get_indexed_documents_summary()
    return HealthResponse(
        status="ok",
        documents_indexed=indexed_document_count(),
        llm_provider=settings.llm_provider,
        llm_model=settings.google_model if settings.llm_provider == "google" else settings.openai_model,
        embedding_model=settings.embedding_model,
        available_documents=[d.filename for d in docs],
    )


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    if payload.mode == "ordinary":
        return ordinary_rag(payload.question, top_k=payload.top_k, search_type=payload.search_type)
    return agentic_rag(payload.question, top_k=payload.top_k, search_type=payload.search_type)


@app.post("/compare", response_model=CompareResponse)
def compare(payload: CompareRequest) -> CompareResponse:
    ordinary_res = ordinary_rag(payload.question, top_k=payload.top_k, search_type=payload.search_type)
    agentic_res = agentic_rag(payload.question, top_k=payload.top_k, search_type=payload.search_type)

    latency_diff = agentic_res.latency_ms - ordinary_res.latency_ms
    extra_rounds = agentic_res.retrieval_rounds - ordinary_res.retrieval_rounds

    summary = (
        f"Agentic RAG completed in {agentic_res.retrieval_rounds} rounds ({agentic_res.latency_ms} ms), "
        f"whereas Ordinary RAG performed a single retrieval in {ordinary_res.latency_ms} ms. "
        f"Agentic verification: {'Grounded' if agentic_res.verified else 'Flagged'}."
    )

    return CompareResponse(
        question=payload.question,
        search_type=payload.search_type,
        ordinary=ordinary_res,
        agentic=agentic_res,
        latency_difference_ms=latency_diff,
        extra_rounds=extra_rounds,
        summary=summary,
    )


@app.get("/documents", response_model=list[DocumentInfo])
def list_documents() -> list[DocumentInfo]:
    return get_indexed_documents_summary()


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    settings = get_settings()
    allowed_exts = {".txt", ".md", ".json"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Only .txt, .md, .json are supported.",
        )

    save_path = settings.docs_path / file.filename
    with save_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    chunks_added = add_document_file(save_path)
    return {
        "message": f"Successfully uploaded and indexed '{file.filename}'.",
        "chunks_indexed": chunks_added,
        "total_documents": indexed_document_count(),
    }


@app.post("/reindex")
def reindex_knowledge_base():
    try:
        total_chunks = reindex_all_documents()
        return {
            "message": "Knowledge base reindexed successfully.",
            "total_chunks": total_chunks,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Reindexing failed: {exc}")


@app.get("/evaluation/questions", response_model=list[BenchmarkQuestion])
def get_evaluation_questions():
    if not QUESTIONS_FILE.exists():
        return []
    try:
        data = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
        return data
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read questions: {exc}")


@app.post("/evaluation/run", response_model=BenchmarkSummary)
def run_evaluation():
    from backend.evaluation.evaluate import run_full_benchmark

    try:
        summary = run_full_benchmark()
        return summary
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Evaluation execution failed: {exc}")


@app.get("/evaluation/results", response_model=BenchmarkSummary | dict)
def get_evaluation_results():
    if not RESULTS_JSON_FILE.exists():
        return {"message": "No evaluation has been run yet. Click 'Run Evaluation' to start."}
    try:
        return json.loads(RESULTS_JSON_FILE.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read results: {exc}")
