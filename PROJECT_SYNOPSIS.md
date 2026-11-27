# PROJECT SYNOPSIS
## Adaptive Agentic Retrieval-Augmented Generation (RAG) for Reliable Multi-Step Question Answering

**Academic Session:** 2026–2027  
**Programme:** B.Tech. — Computer Science and Engineering  
**Department:** Department of Computer Science & Engineering  
**Institution:** GLA University, Mathura, Uttar Pradesh  
**Course & Semester:** Major Project — VII Semester  
**Group Number:** 44  
**Proposed Supervisor:** Pranshu Singh  

---

### GROUP MEMBERS

| S. No. | Name | University Roll Number |
|---|---|---|
| 1 | Swapnaneel Bhadra | 2315002266 |
| 2 | Aakarsh Saxena | 2315000003 |
| 3 | Ankur Kumar Singh | 2315000318 |
| 4 | Mohit Kumar Singh | 2315001385 |
| 5 | Sagar Paul | 2315001917 |

---

### PROPOSED TECHNOLOGY STACK (100% Zero-Cost Architecture)

- **Programming Language:** Python 3.13, JavaScript (ES6+ / React 19)
- **Backend API:** FastAPI, Uvicorn
- **Agent Orchestration Framework:** LangGraph (StateGraph)
- **Vector Database:** ChromaDB (Local persistent embedded vector store)
- **Local Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (Local CPU, zero API fees)
- **Sparse Keyword Search:** BM25Okapi (`rank-bm25`)
- **Retrieval Fusion:** Reciprocal Rank Fusion (RRF: Dense + BM25)
- **Language Model Inference:** Google Gemini 2.5 Flash API (Google AI Studio Free Tier / $0.00 cost) with local offline heuristic fallback
- **Frontend User Interface:** React 19, Vite, Lucide React, Modern Glassmorphic CSS System

---

## 1. Abstract

Retrieval-Augmented Generation (RAG) bridges external domain knowledge with the natural-language reasoning of Large Language Models (LLMs). While traditional RAG significantly reduces factual hallucinations compared to pure parametric LLMs, conventional pipelines suffer from a fundamental architectural limitation: they execute a **single, unconditional retrieval step**. When user queries require multi-step reasoning, compare disparate entities, or contain ambiguities, the retrieved documents are frequently incomplete or irrelevant. Under conventional RAG, the LLM is forced to synthesize an answer regardless of evidence sufficiency, resulting in silent hallucinations, incomplete answers, or ungrounded claims.

This project designs and implements an **Adaptive Agentic Retrieval-Augmented Generation (Adaptive Agentic RAG)** system built upon **LangGraph**, **ChromaDB**, and a **FastAPI/React** architecture. The agentic system autonomously evaluates retrieved evidence sufficiency. If evidence is deemed insufficient, the agent formulates targeted reformulations, executes multi-round iterative retrieval across hybrid (Dense + BM25) indices, synthesizes grounded answers, and performs Self-RAG-inspired hallucination verification before presenting the final response to the user.

An empirical benchmark directly contrasts Conventional RAG against Adaptive Agentic RAG on identical question sets, measuring accuracy gain, latency overhead, retrieval round distributions, and cost trade-offs at 100% zero expenditure.

---

## 2. Introduction

Large language models possess impressive semantic understanding, yet suffer from catastrophic knowledge cutoffs and hallucinations when queried on private, rapidly changing, or specialized corpora. Standard RAG pipelines decompose question answering into three sequential stages:
1. Ingest & vectorize external knowledge documents into high-dimensional vector spaces.
2. Given a user prompt, retrieve the top-$k$ nearest chunks using cosine similarity.
3. Feed the retrieved context alongside the question into the LLM context window.

However, standard RAG assumes that the initial semantic search query will magically retrieve all necessary premises in a single shot. In real-world enterprise applications, queries frequently require:
- **Multi-hop reasoning:** (e.g., *"Compare the founding years of Microsoft and NVIDIA: which is older and by how much?"*).
- **Domain entity disambiguation:** Queries phrased with colloquial language or missing explicit corporate names.
- **Handling out-of-domain / unanswerable queries:** Recognizing when a knowledge base simply does *not* contain the requested information.

Agentic AI introduces autonomous decision-making cycles where the model acts as an orchestrator: inspecting its intermediate retrieval state, self-reflecting, formulating new sub-queries, and critiquing its own generated statements. This project realizes this paradigm into an extensible, production-ready system.

---

## 3. Problem Statement

Conventional RAG architectures rely on a brittle, feed-forward pipeline where retrieval failure cascades into ungrounded generation. Specifically:
1. **Single-Pass Brittleness:** If the top-$k$ similarity search returns irrelevant chunks, the generator has no mechanism to recover.
2. **Missing Multi-Step Premise Retrieval:** Multi-premise queries that require cross-referencing information from different documents (or distinct sections of large documents) fail to retrieve all necessary evidence in a single top-$k$ window.
3. **Lack of Hallucination Verification:** Conventional pipelines lack an automated mechanism to check whether synthesized claims are faithfully grounded in retrieved context versus parametric hallucination.
4. **Vulnerability to Out-of-Domain Queries:** When queried about facts not in the knowledge base, conventional RAG frequently produces fabricated explanations instead of grounded refusals.

Therefore, this project aims to formulate, implement, and empirically validate an adaptive question-answering agent that dynamically analyzes evidence sufficiency, executes iterative query reformulations, and enforces rigorous post-generation grounding verification.

---

## 4. Objectives

1. **Baseline Implementation:** Implement a standard Conventional RAG pipeline using ChromaDB semantic search and LLM generation.
2. **LangGraph Agentic Orchestrator:** Develop a stateful directed cyclic graph workflow coordinating:
   - Dynamic query planning and intent decomposition.
   - Evidence sufficiency evaluation (Grading Node).
   - Autonomous query reformulation for missing premises (Reformulation Node).
   - Controlled iteration loops bounded by safety step limits.
   - Grounding and hallucination critique (Verification Node).
3. **Hybrid Retrieval with Reciprocal Rank Fusion (RRF):** Combine semantic embeddings (`sentence-transformers/all-MiniLM-L6-v2`) with sparse keyword retrieval (`BM25Okapi`) to maximize recall for precise entities, codes, and numerical values.
4. **Interactive Research Console & Document Hub:** Build an intuitive, high-performance React web application supporting real-time side-by-side comparison, interactive reasoning trace visualization, document upload, and one-click re-indexing.
5. **Empirical Evaluation Benchmark:** Evaluate both systems on factual, multi-step, and unanswerable question categories, quantitatively reporting accuracy gains, latency deltas, retrieval rounds, and cost efficiency.
6. **Zero-Cost Deployment:** Ensure the entire pipeline operates without any financial expenditure, utilizing local CPU embeddings, local vector databases, and generous zero-cost cloud LLM tiers.

---

## 5. System Architecture & Methodology

### 5.1 Architecture Overview

```mermaid
graph TD
    User([User Prompt]) --> API[FastAPI Gateway]
    API --> ModeChoice{Evaluation Mode}
    
    %% Conventional Path
    ModeChoice -->|Ordinary Mode| OrdRetrieve[Single Pass Hybrid Retrieval]
    OrdRetrieve --> OrdGen[Direct LLM Synthesis]
    OrdGen --> OrdOut([Ordinary Output])
    
    %% Agentic Path
    ModeChoice -->|Agentic Mode| AG_Plan[Node: Query Planning]
    AG_Plan --> AG_Retrieve[Node: Hybrid Retrieval<br/>Dense + BM25 RRF]
    AG_Retrieve --> AG_Grade{Node: Evidence Grading<br/>Is Evidence Sufficient?}
    
    AG_Grade -->|Insufficient & attempts < max| AG_Reform[Node: Query Reformulation<br/>Target Missing Facts]
    AG_Reform --> AG_Retrieve
    
    AG_Grade -->|Sufficient OR max attempts| AG_Gen[Node: Answer Generation<br/>Strict Grounding]
    AG_Gen --> AG_Verify{Node: Self-RAG Critique<br/>Are Claims Supported?}
    AG_Verify --> AG_Out([Verified Output with Citations])
```

### 5.2 Mathematical Formulation of Hybrid RRF Retrieval

Standard vector similarity maps a query $q$ and document chunk $d$ via embedding function $E(\cdot)$ with cosine similarity:
$$\text{Sim}_{\text{dense}}(q, d) = \frac{E(q) \cdot E(d)}{\|E(q)\| \|E(d)\|}$$

Sparse keyword search computes BM25 relevance based on inverse document frequency (IDF) and term frequencies:
$$\text{Score}_{\text{BM25}}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t, d) \cdot (k_1 + 1)}{f(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$

To combine both search modalities without requiring manual weight fine-tuning across different queries, the system uses **Reciprocal Rank Fusion (RRF)** with smoothing constant $k = 60$:
$$\text{RRF\_Score}(d) = \sum_{m \in \{\text{dense}, \text{BM25}\}} \frac{1}{60 + \text{Rank}_m(d)}$$

This ensures both exact keyword matches (e.g. acronyms like "NV1", dates like "2008") and broad semantic topics are ranked near the top.

### 5.3 LangGraph State Machine Specification

The agentic pipeline maintains a strongly-typed `AgentState`:
```python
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
    top_k: int
```

- **Entry Point:** `plan` $\rightarrow$ Analyzes the user question and initializes query focus.
- **Node `retrieve`:** Fetches top chunks via Hybrid RRF and deduplicates context with previously gathered chunks.
- **Node `grade`:** Prompts the model to evaluate context completeness, returning `enough_evidence: bool` and a continuous evidence confidence score $\in [0.0, 1.0]$.
- **Conditional Edge `_route_after_grade`:**
  - If `enough_evidence == True` OR `attempts >= 3` $\rightarrow$ Transition to `generate`.
  - Else $\rightarrow$ Transition to `reformulate`.
- **Node `reformulate`:** Analyzes what specific entity or premise is missing, re-synthesizes a targeted retrieval query, and loops back to `retrieve`.
- **Node `generate`:** Synthesizes an answer grounded strictly in accumulated evidence chunks with source citations (e.g. `(Microsoft.txt)`).
- **Node `verify`:** Executes a Self-RAG critique assessing whether each factual proposition in the generated answer is directly substantiated by the retrieved evidence. Flags hallucinations or validates complete grounding.

---

## 6. Experimental Evaluation & Metrics

The research experiment systematically compares Conventional Baseline RAG against Adaptive Agentic RAG across a curated benchmark representing three distinct query modalities:
1. **Factual Single-Step Queries:** Direct factual lookups (e.g., *"What was NVIDIA's first graphics accelerator called?"*).
2. **Multi-Step & Multi-Document Queries:** Questions requiring connecting facts across multiple documents or temporally separated events (e.g., *"Compare the founding years of Microsoft and NVIDIA"*).
3. **Out-of-Domain / Insufficient Evidence Queries:** Questions regarding entities not present in the indexed corpus (e.g., *"What was Apple's total annual net profit from iPhone sales in 2024?"*).

### Evaluation Metrics:
- **Answer Correctness / Accuracy (%):** Evaluated against reference answers using token normalization and semantic key-term coverage.
- **Evidence Coverage / Grounded Refusal Rate (%):** Accuracy on unanswerable questions (confirming whether the system safely refuses rather than hallucinating).
- **End-to-End Latency (ms):** Wall-clock duration to deliver the final response.
- **Retrieval Rounds Distribution:** Number of retrieval-reflection cycles performed per query.
- **Economic Cost ($):** Computed API and token inference costs ($0.00 across all tests).

---

## 7. Project Timeline (One-Month Schedule)

| Phase / Week | Activities | Milestone / Deliverable |
|---|---|---|
| **Week 1** | Literature review, domain scope finalization, gathering enterprise document corpus (`Google.txt`, `Microsoft.txt`, `Nvidia.txt`, `SpaceX.txt`, `Tesla.txt`), design evaluation questions. | Comprehensive Project Synopsis, curated document dataset. |
| **Week 2** | Build document ingestion, chunking strategy, SentenceTransformers embeddings, ChromaDB vector indexing, and conventional baseline RAG pipeline. | Functional Conventional RAG baseline with ChromaDB. |
| **Week 3** | Implement LangGraph cyclic state machine: Query Planning, BM25 Hybrid Search (RRF), Evidence Grading Node, Query Reformulation, Answer Generation, and Self-RAG Hallucination Verification Node. | Complete Adaptive Agentic RAG workflow. |
| **Week 4** | Build modern React 19 / Vite web application, connect FastAPI backend, run empirical benchmark comparison across the test set, export CSV/JSON metrics, and finalize technical presentation. | Final software application, benchmark results, and viva presentation suite. |

---

## 8. Expected Outcomes

1. A production-ready, fully responsive web application allowing users to compare Ordinary RAG and Adaptive Agentic RAG in real time.
2. Demonstrable accuracy improvement on complex multi-hop queries where ordinary RAG fails.
3. Near 0% hallucination rate on unanswerable queries due to the evidence grading and verification nodes.
4. Comprehensive empirical research results capturing the exact trade-off: **improved factual reliability versus increased latency overhead**.
5. 100% reproducible, zero-cost architecture runnable locally on standard student laptops.

---

## 9. Viva Voce & Presentation Guide (Key Questions & Answers)

**Q1: What is the primary difference between Conventional RAG and Agentic RAG?**  
*Answer:* Conventional RAG is a rigid feed-forward pipeline (Retrieve $\rightarrow$ Generate). If retrieval fails or returns incomplete context, the model fails silently. Agentic RAG introduces stateful autonomous loops (Plan $\rightarrow$ Retrieve $\rightarrow$ Grade $\rightarrow$ Reformulate $\rightarrow$ Generate $\rightarrow$ Verify), allowing the system to self-assess its retrieved evidence and iteratively gather missing information before answering.

**Q2: Why do you combine Dense Vector Search and BM25 using Reciprocal Rank Fusion (RRF)?**  
*Answer:* Dense embeddings excel at semantic similarity (synonyms, paraphrase), but struggle with exact token matches, specialized abbreviations, or numerical model names (e.g., "NV1", "Roadster", "$7.5 billion"). BM25 excels at sparse keyword matching. RRF merges their ranked outputs without requiring arbitrary manual weights, maximizing overall retrieval recall.

**Q3: How does your system achieve 100% Zero Cost?**  
*Answer:* Embeddings are computed locally on CPU using `all-MiniLM-L6-v2` (SentenceTransformers); vector storage uses local persistent ChromaDB; sparse search runs in-memory via BM25; and LLM reasoning uses Google Gemini 2.5 Flash under the zero-cost free tier (with local fallback heuristics). No cloud GPUs or paid API credits are required.

**Q4: Does Agentic RAG always outperform Ordinary RAG?**  
*Answer:* Not necessarily in terms of speed. For simple, direct factual lookups where the exact chunk appears in the top 3 vector matches, Ordinary RAG is substantially faster (1 retrieval call vs 3 LLM calls). However, for complex multi-hop, ambiguous, or out-of-domain questions, Agentic RAG achieves dramatically higher accuracy and reliability, fully justifying the additional reasoning latency.

---

## 10. References

1. Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. Advances in Neural Information Processing Systems (NeurIPS).
2. Yao, S., et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models*. International Conference on Learning Representations (ICLR).
3. Asai, A., et al. (2024). *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*. International Conference on Learning Representations (ICLR).
4. LangChain & LangGraph Documentation. *Stateful Multi-Agent Workflows*. https://docs.langchain.com/oss/python/langgraph/
5. ChromaDB Documentation. *The AI-native open-source embedding database*. https://docs.trychroma.com/
6. Cormack, G. V., Clarke, C. L., & Buettcher, S. (2009). *Reciprocal rank fusion outperforms Condorcet and individual machine learning methods*. ACM SIGIR.
