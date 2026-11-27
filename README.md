# Adaptive Agentic RAG for Reliable Multi-Step Question Answering

**Domain:** Agentic Artificial Intelligence (Agentic AI)  
**Academic Context:** Major Project — VII Semester (Group No. 44) | GLA University, Mathura  
**Team Members:** Swapnaneel Bhadra, Aakarsh Saxena, Ankur Kumar Singh, Mohit Kumar Singh, Sagar Paul  
**Proposed Supervisor:** Pranshu Singh  
**Architecture:** 100% Zero-Cost Local & Free Tier Stack (Python + FastAPI + LangGraph + ChromaDB + BM25 + React 19 + Google Gemini 2.5 Flash Free Tier)

---

## 🚀 Key Features

1. **Adaptive LangGraph State Machine:**
   - **Query Planning:** Analyzes input intent, extracts key entities, and formats targeted retrieval queries.
   - **Hybrid Retrieval (RRF):** Fuses dense vector similarity (`all-MiniLM-L6-v2`) with sparse BM25 keyword matching using Reciprocal Rank Fusion ($k=60$) for superior precision on names, dates, and acronyms.
   - **Evidence Assessment (Grading):** Evaluates retrieved chunk relevance and sufficiency, calculating a numeric confidence score.
   - **Iterative Query Reformulation:** Autonomously rewrites queries targeting missing premises if evidence is insufficient (up to 3 controlled iterations).
   - **Answer Synthesis:** Generates responses strictly grounded in accumulated evidence with document-level citations (e.g. `(Microsoft.txt)`).
   - **Self-RAG Hallucination Verification:** Critiques generated claims against source evidence chunks, detecting hallucinations or validating complete factual support.

2. **100% Zero-Cost Guarantee:**
   - **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` runs locally on CPU (0 API cost, completely offline).
   - **Vector Database:** ChromaDB runs embedded on disk in `db/chroma_db` (0 subscription fees).
   - **Keyword Search:** `rank-bm25` runs in-memory (0 cost).
   - **LLM Reasoning:** Google Gemini 2.5 Flash Free Tier (15 RPM / 1M TPM free allowance) with offline heuristic fallback.

3. **Modern Interactive Research UI (React 19 + Vite):**
   - **Side-by-Side Comparison:** Concurrently runs Conventional RAG vs Adaptive Agentic RAG on the same question, displaying latency delta, retrieval rounds, confidence gauges, and answers side by side.
   - **LangGraph Workflow Visualizer:** Interactive state-machine diagram explaining node transition decisions.
   - **Knowledge Base Hub:** Inspect indexed corpus (`Google.txt`, `Microsoft.txt`, `Nvidia.txt`, `SpaceX.txt`, `Tesla.txt`), upload custom `.txt`/`.md` documents, and trigger 1-click re-indexing.
   - **Live Empirical Benchmark Dashboard:** Run the 12-question evaluation suite directly in the browser and visualize comparative metrics.
   - **Project Synopsis Tab:** Full academic project synopsis formatted for GLA University viva presentations.

---

## 🛠️ Technology Stack

| Layer | Component | Notes |
|---|---|---|
| **Backend Framework** | FastAPI + Uvicorn | Async REST API with OpenAPI documentation |
| **Agent Orchestration** | LangGraph + LangChain Core | Stateful cyclic graph workflow |
| **Vector Database** | ChromaDB | Local persistent vector storage (`hnsw:space: cosine`) |
| **Embedding Model** | SentenceTransformers (`all-MiniLM-L6-v2`) | Local CPU embedding generation (Zero cost) |
| **Sparse Keyword Search** | `rank-bm25` (BM25Okapi) | In-memory token-level keyword retrieval |
| **Retrieval Fusion** | Reciprocal Rank Fusion (RRF) | Rank-based fusion: $\sum \frac{1}{60 + \text{Rank}(d)}$ |
| **LLM Inference** | Google Gemini 2.5 Flash | Free tier API ($0.00) with local heuristic fallback |
| **Frontend Framework** | React 19 + Vite | Fast dev server, modern build |
| **UI Styling** | Custom Glassmorphic Dark CSS | Plus Jakarta Sans, JetBrains Mono, Lucide React icons |

---

## ⚡ Quick Start Guide

### 1. Prerequisites & Environment Setup

Ensure Python 3.11+ and Node.js 18+ are installed.

```powershell
# In project root:
.\venv\Scripts\Activate.ps1
```

Set your free Google Gemini API key in `.env` (obtainable at [aistudio.google.com](https://aistudio.google.com) at 0 cost):

```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

### 2. Start the FastAPI Backend

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.app.api:app --reload --port 8000
```

Verify backend health:
- Browser / Swagger UI: `http://127.0.0.1:8000/docs`
- Health Endpoint: `http://127.0.0.1:8000/health`

### 3. Start the React Frontend

Open a new terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open your browser to: **`http://localhost:5173`**

---

## 📊 Running Empirical Evaluation

To run the automated benchmark comparing Conventional RAG vs Adaptive Agentic RAG across factual, multi-step, and unanswerable questions:

```powershell
.\venv\Scripts\python.exe backend\evaluation\evaluate.py
```

Results are saved to:
- `backend/evaluation/results.csv`
- `backend/evaluation/results.json`

You can also run this directly from the **Evaluation Benchmark** tab in the web interface!

---

## 🎓 Academic Viva Voce Highlights

- **Trade-off Analysis:** Agentic RAG incurs higher latency (~2–4×) due to iterative reasoning loops, but substantially outperforms conventional RAG on complex multi-hop queries and eliminates hallucinations on unanswerable questions.
- **Why Hybrid RRF?** Dense embeddings understand semantic synonyms, while BM25 captures precise technical acronyms (e.g. "NV1") and exact figures. Fusing them with RRF balances precision and recall without manual weight tuning.
- **Self-RAG Grounding:** The verification node flags any claim not explicitly present in retrieved context, preventing subtle confabulations.
