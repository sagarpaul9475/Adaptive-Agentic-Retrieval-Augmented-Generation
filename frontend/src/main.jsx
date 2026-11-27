import React, { useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  AlertCircle,
  ArrowRight,
  BookOpen,
  Bot,
  BrainCircuit,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  Compass,
  Cpu,
  Database,
  ExternalLink,
  Eye,
  FileCheck2,
  FileCode,
  FilePlus,
  FileText,
  Filter,
  GraduationCap,
  Layers,
  Play,
  RefreshCw,
  Search,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Zap,
} from "lucide-react";
import "./styles.css";

const API_URL = "http://127.0.0.1:8000";

const PRESET_QUESTIONS = [
  {
    category: "factual",
    catLabel: "Factual",
    text: "What was NVIDIA's first graphics accelerator called?",
  },
  {
    category: "factual",
    catLabel: "Factual",
    text: "How much did Microsoft pay to acquire GitHub?",
  },
  {
    category: "multi_step",
    catLabel: "Multi-Step",
    text: "Compare the founding years of Microsoft and NVIDIA: which company was founded earlier and in what year?",
  },
  {
    category: "multi_step",
    catLabel: "Multi-Step",
    text: "Who succeeded Ze'ev Drori as CEO of Tesla in October 2008, and what vehicle did Tesla begin producing that year?",
  },
  {
    category: "insufficient",
    catLabel: "Unanswerable",
    text: "What was Apple's total annual net profit from iPhone sales in 2024?",
  },
  {
    category: "insufficient",
    catLabel: "Unanswerable",
    text: "Who succeeded Jeff Bezos as the CEO of Amazon in July 2021?",
  },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("console"); // console | workflow | kb | eval | synopsis
  const [question, setQuestion] = useState(PRESET_QUESTIONS[0].text);
  const [viewMode, setViewMode] = useState("compare"); // single | compare
  const [singleMode, setSingleMode] = useState("agentic"); // ordinary | agentic
  const [searchType, setSearchType] = useState("hybrid"); // dense | hybrid
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // Health and System State
  const [health, setHealth] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [reindexing, setReindexing] = useState(false);

  // Results State
  const [singleResult, setSingleResult] = useState(null);
  const [compareResult, setCompareResult] = useState(null);

  // Evaluation Suite State
  const [evalLoading, setEvalLoading] = useState(false);
  const [evalSummary, setEvalSummary] = useState(null);

  // Expanded trace & sources toggles
  const [expandedTrace, setExpandedTrace] = useState(true);
  const [expandedSources, setExpandedSources] = useState(true);

  // Fetch initial system status
  useEffect(() => {
    fetchHealth();
    fetchDocuments();
    fetchEvaluationResults();
  }, []);

  async function fetchHealth() {
    try {
      const res = await fetch(`${API_URL}/health`);
      if (res.ok) setHealth(await res.json());
    } catch {
      // Backend not running yet
    }
  }

  async function fetchDocuments() {
    try {
      const res = await fetch(`${API_URL}/documents`);
      if (res.ok) setDocuments(await res.json());
    } catch {}
  }

  async function fetchEvaluationResults() {
    try {
      const res = await fetch(`${API_URL}/evaluation/results`);
      if (res.ok) {
        const data = await res.json();
        if (data.total_questions) setEvalSummary(data);
      }
    } catch {}
  }

  async function handleReindex() {
    setReindexing(true);
    try {
      const res = await fetch(`${API_URL}/reindex`, { method: "POST" });
      if (res.ok) {
        await fetchHealth();
        await fetchDocuments();
      }
    } catch (e) {
      alert("Reindexing failed: " + e.message);
    } finally {
      setReindexing(false);
    }
  }

  async function handleFileUpload(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(`${API_URL}/documents/upload`, {
        method: "POST",
        body: formData,
      });
      if (res.ok) {
        await fetchHealth();
        await fetchDocuments();
        alert(`Uploaded and indexed ${file.name} successfully!`);
      } else {
        const err = await res.json();
        alert("Upload error: " + err.detail);
      }
    } catch (err) {
      alert("Failed to upload: " + err.message);
    }
  }

  async function executeQuery(e) {
    if (e) e.preventDefault();
    if (!question.trim()) return;

    setLoading(true);
    setError("");
    setSingleResult(null);
    setCompareResult(null);

    try {
      if (viewMode === "compare") {
        const res = await fetch(`${API_URL}/compare`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question, search_type: searchType, top_k: 5 }),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        setCompareResult(await res.json());
      } else {
        const res = await fetch(`${API_URL}/ask`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question,
            mode: singleMode,
            search_type: searchType,
            top_k: 5,
          }),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        setSingleResult(await res.json());
      }
    } catch (err) {
      setError("Unable to connect to backend on " + API_URL + ". Please ensure FastAPI is running.");
    } finally {
      setLoading(false);
    }
  }

  async function handleRunBenchmark() {
    setEvalLoading(true);
    try {
      const res = await fetch(`${API_URL}/evaluation/run`, { method: "POST" });
      if (res.ok) {
        const summary = await res.json();
        setEvalSummary(summary);
      } else {
        alert("Evaluation run failed.");
      }
    } catch (err) {
      alert("Evaluation failed: " + err.message);
    } finally {
      setEvalLoading(false);
    }
  }

  return (
    <div className="app-container">
      {/* Top Header */}
      <header className="header">
        <div className="header-inner">
          <div className="brand">
            <div className="brand-icon">
              <BrainCircuit size={24} />
            </div>
            <div className="brand-text">
              <h1>Adaptive Agentic RAG</h1>
              <p>Reliable Multi-Step QA with LangGraph & Hybrid Search</p>
            </div>
          </div>

          <div className="header-meta">
            <span className="meta-pill">
              <GraduationCap size={14} />
              GLA Univ · Group 44
            </span>
            <span className="meta-pill">
              <Database size={14} />
              ChromaDB: <strong>{health?.documents_indexed || 1330} chunks</strong>
            </span>
            <span className="meta-pill">
              <Sparkles size={14} />
              LLM: <strong>{health?.llm_model || "gemini-2.5-flash"} (Free Tier)</strong>
            </span>
            <span className="meta-pill status-online">
              <span className="pulse-dot"></span>
              0 Cost Architecture
            </span>
          </div>
        </div>

        {/* Tab Navigation */}
        <nav className="nav-tabs">
          <button
            className={`tab-btn ${activeTab === "console" ? "active" : ""}`}
            onClick={() => setActiveTab("console")}
          >
            <Zap size={16} />
            Interactive QA Console
          </button>
          <button
            className={`tab-btn ${activeTab === "workflow" ? "active" : ""}`}
            onClick={() => setActiveTab("workflow")}
          >
            <BrainCircuit size={16} />
            LangGraph Workflow
          </button>
          <button
            className={`tab-btn ${activeTab === "kb" ? "active" : ""}`}
            onClick={() => setActiveTab("kb")}
          >
            <BookOpen size={16} />
            Knowledge Base ({documents.length} Docs)
          </button>
          <button
            className={`tab-btn ${activeTab === "eval" ? "active" : ""}`}
            onClick={() => setActiveTab("eval")}
          >
            <Activity size={16} />
            Evaluation Benchmark
          </button>
          <button
            className={`tab-btn ${activeTab === "synopsis" ? "active" : ""}`}
            onClick={() => setActiveTab("synopsis")}
          >
            <GraduationCap size={16} />
            Project Synopsis
          </button>
        </nav>
      </header>

      {/* Main Content Area */}
      <main className="main-content">
        {/* TAB 1: INTERACTIVE CONSOLE */}
        {activeTab === "console" && (
          <div>
            <section className="glass-card query-box">
              <div className="controls-row">
                <div style={{ display: "flex", gap: "12px", alignItems: "center", flexWrap: "wrap" }}>
                  <div className="segmented-toggle">
                    <button
                      type="button"
                      className={`seg-btn ${viewMode === "compare" ? "active agentic" : ""}`}
                      onClick={() => setViewMode("compare")}
                    >
                      <Layers size={14} />
                      Side-by-Side Comparison
                    </button>
                    <button
                      type="button"
                      className={`seg-btn ${viewMode === "single" ? "active" : ""}`}
                      onClick={() => setViewMode("single")}
                    >
                      <Compass size={14} />
                      Single Pipeline
                    </button>
                  </div>

                  {viewMode === "single" && (
                    <div className="segmented-toggle">
                      <button
                        type="button"
                        className={`seg-btn ${singleMode === "ordinary" ? "active" : ""}`}
                        onClick={() => setSingleMode("ordinary")}
                      >
                        Ordinary RAG
                      </button>
                      <button
                        type="button"
                        className={`seg-btn ${singleMode === "agentic" ? "active agentic" : ""}`}
                        onClick={() => setSingleMode("agentic")}
                      >
                        Adaptive Agentic
                      </button>
                    </div>
                  )}
                </div>

                <div className="segmented-toggle">
                  <button
                    type="button"
                    className={`seg-btn ${searchType === "hybrid" ? "active" : ""}`}
                    onClick={() => setSearchType("hybrid")}
                    title="BM25 Keyword + Dense Cosine RRF Fusion"
                  >
                    <Filter size={14} />
                    Hybrid (BM25 + Dense RRF)
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${searchType === "dense" ? "active" : ""}`}
                    onClick={() => setSearchType("dense")}
                  >
                    Dense Vector Only
                  </button>
                </div>
              </div>

              {/* Preset Chips */}
              <div className="preset-section">
                <span className="preset-title">Test Question Presets</span>
                <div className="preset-chips">
                  {PRESET_QUESTIONS.map((p, i) => (
                    <button
                      key={i}
                      type="button"
                      className="chip-btn"
                      onClick={() => setQuestion(p.text)}
                    >
                      <span
                        className={`chip-category-badge ${
                          p.category === "factual"
                            ? "cat-factual"
                            : p.category === "multi_step"
                            ? "cat-multi"
                            : "cat-insufficient"
                        }`}
                      >
                        {p.catLabel}
                      </span>
                      {p.text}
                    </button>
                  ))}
                </div>
              </div>

              {/* Form Input */}
              <form onSubmit={executeQuery} className="input-wrapper">
                <textarea
                  className="query-textarea"
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  placeholder="Enter your question across Microsoft, NVIDIA, Tesla, SpaceX, or Google..."
                  rows={3}
                />
                <div className="action-row">
                  <button
                    type="submit"
                    className="btn-primary"
                    disabled={loading || question.trim().length < 3}
                  >
                    {loading ? (
                      <>
                        <RefreshCw size={16} className="spin" />
                        Analyzing & Retrieving...
                      </>
                    ) : (
                      <>
                        <Play size={16} />
                        {viewMode === "compare" ? "Run Comparative Analysis" : `Ask ${singleMode === "agentic" ? "Agentic RAG" : "Ordinary RAG"}`}
                      </>
                    )}
                  </button>
                </div>
              </form>
            </section>

            {error && (
              <div className="glass-card" style={{ borderLeft: "4px solid var(--accent-rose)", marginBottom: "24px" }}>
                <div style={{ display: "flex", gap: "10px", alignItems: "center", color: "var(--accent-rose)" }}>
                  <AlertCircle size={20} />
                  <strong>Connection Error:</strong> {error}
                </div>
              </div>
            )}

            {/* RESULTS RENDERING */}
            {compareResult && (
              <div>
                <div className="comparison-banner">
                  <div>
                    <h3>Comparative Research Breakdown</h3>
                    <p>{compareResult.summary}</p>
                  </div>
                  <span className="badge-pill badge-neutral">
                    Search: {compareResult.search_type.toUpperCase()}
                  </span>
                </div>

                <div className="comparison-grid">
                  <ResultPanel
                    data={compareResult.ordinary}
                    title="Conventional RAG Baseline"
                    isAgentic={false}
                  />
                  <ResultPanel
                    data={compareResult.agentic}
                    title="Adaptive Agentic RAG (LangGraph)"
                    isAgentic={true}
                  />
                </div>
              </div>
            )}

            {singleResult && (
              <div style={{ maxWidth: "880px", margin: "0 auto" }}>
                <ResultPanel
                  data={singleResult}
                  title={singleResult.mode === "agentic" ? "Adaptive Agentic RAG" : "Conventional Baseline RAG"}
                  isAgentic={singleResult.mode === "agentic"}
                />
              </div>
            )}
          </div>
        )}

        {/* TAB 2: LANGGRAPH WORKFLOW */}
        {activeTab === "workflow" && (
          <div className="glass-card workflow-diagram">
            <div style={{ marginBottom: "12px" }}>
              <h2 style={{ fontSize: "1.4rem", fontWeight: "800", color: "#ffffff", marginBottom: "6px" }}>
                Adaptive LangGraph Orchestration Architecture
              </h2>
              <p style={{ color: "var(--text-muted)", fontSize: "0.92rem" }}>
                Unlike static RAG which executes a single retrieve-and-generate pass, our agentic workflow coordinates a directed cyclic state machine that evaluates retrieved evidence sufficiency, iteratively reformulates queries when facts are missing, and performs post-generation self-critique.
              </p>
            </div>

            <div className="flow-node-row">
              <div className="flow-node active-highlight">
                <div className="node-title">
                  <Compass size={18} color="#818cf8" />
                  1. Query Planning
                </div>
                <div className="node-desc">
                  Analyzes input question, extracts core entities, identifies multi-hop dependencies, and formulates the primary retrieval query.
                </div>
              </div>

              <span className="flow-arrow"><ArrowRight size={22} /></span>

              <div className="flow-node active-highlight">
                <div className="node-title">
                  <Search size={18} color="#06b6d4" />
                  2. Hybrid Retrieval
                </div>
                <div className="node-desc">
                  Executes dense semantic similarity (ChromaDB) + sparse keyword search (BM25) fused with Reciprocal Rank Fusion (RRF). Deduplicates context.
                </div>
              </div>

              <span className="flow-arrow"><ArrowRight size={22} /></span>

              <div className="flow-node active-highlight">
                <div className="node-title">
                  <FileCheck2 size={18} color="#f59e0b" />
                  3. Evidence Grading
                </div>
                <div className="node-desc">
                  Evaluates whether the accumulated evidence contains necessary facts. Returns confidence score and sufficiency decision.
                </div>
              </div>
            </div>

            {/* Loopback indicator */}
            <div style={{ display: "flex", justifyContent: "center", margin: "8px 0" }}>
              <div
                style={{
                  background: "rgba(245, 158, 11, 0.1)",
                  border: "1px dashed rgba(245, 158, 11, 0.4)",
                  borderRadius: "8px",
                  padding: "8px 20px",
                  fontSize: "0.82rem",
                  color: "#fbbf24",
                  display: "flex",
                  alignItems: "center",
                  gap: "8px",
                }}
              >
                <RefreshCw size={14} />
                If Evidence is Insufficient & attempts &lt; 3: <strong>Query Reformulation ➔ Retrieve Again</strong>
              </div>
            </div>

            <div className="flow-node-row">
              <div className="flow-node active-highlight">
                <div className="node-title">
                  <Sparkles size={18} color="#a855f7" />
                  4. Answer Synthesis
                </div>
                <div className="node-desc">
                  Synthesizes grounded response strictly from accumulated context, attaching explicit document citations.
                </div>
              </div>

              <span className="flow-arrow"><ArrowRight size={22} /></span>

              <div className="flow-node active-highlight">
                <div className="node-title">
                  <ShieldCheck size={18} color="#10b981" />
                  5. Hallucination Check
                </div>
                <div className="node-desc">
                  Self-RAG style critique verifies every claim against evidence chunks. Flags unsupported claims or confirms source grounding.
                </div>
              </div>
            </div>

            <div style={{ marginTop: "24px", padding: "18px", background: "rgba(0,0,0,0.3)", borderRadius: "12px", border: "1px solid var(--border-subtle)" }}>
              <h4 style={{ color: "white", fontSize: "0.95rem", marginBottom: "8px" }}>Why This Solves Conventional RAG Failures:</h4>
              <ul style={{ color: "var(--text-muted)", fontSize: "0.86rem", paddingLeft: "20px", lineHeight: "1.7" }}>
                <li><strong>No Hallucinations on Unanswerable Queries:</strong> Conventional RAG forces an answer even on empty retrieval; Agentic RAG grades evidence as insufficient and cleanly reports lack of evidence.</li>
                <li><strong>Multi-Step Reasoning:</strong> When a question requires comparing two different companies, Round 1 retrieves Company A, detects missing facts for Company B, reformulates the search query, and combines both contexts.</li>
                <li><strong>Zero Cloud Cost:</strong> All embeddings run on local CPU via <code>all-MiniLM-L6-v2</code>; ChromaDB runs on embedded disk; LLM runs on Google Gemini Free Tier.</li>
              </ul>
            </div>
          </div>
        )}

        {/* TAB 3: KNOWLEDGE BASE */}
        {activeTab === "kb" && (
          <div className="glass-card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "16px" }}>
              <div>
                <h2 style={{ fontSize: "1.4rem", fontWeight: "800", color: "#ffffff", marginBottom: "4px" }}>
                  Ingested Knowledge Base
                </h2>
                <p style={{ color: "var(--text-muted)", fontSize: "0.88rem" }}>
                  Domain corpus stored in ChromaDB vector database with BM25 sparse keyword index.
                </p>
              </div>

              <div style={{ display: "flex", gap: "10px", alignItems: "center" }}>
                <label className="btn-primary" style={{ cursor: "pointer", padding: "8px 16px", fontSize: "0.85rem" }}>
                  <FilePlus size={16} />
                  Upload Document (.txt, .md)
                  <input type="file" accept=".txt,.md,.json" onChange={handleFileUpload} style={{ display: "none" }} />
                </label>

                <button
                  type="button"
                  className="seg-btn"
                  onClick={handleReindex}
                  disabled={reindexing}
                  style={{ background: "rgba(255,255,255,0.05)", border: "1px solid var(--border-subtle)" }}
                >
                  <RefreshCw size={14} className={reindexing ? "spin" : ""} />
                  {reindexing ? "Reindexing..." : "Reindex All"}
                </button>
              </div>
            </div>

            <div className="doc-grid">
              {documents.map((doc, idx) => (
                <div key={idx} className="doc-card">
                  <div className="doc-icon">
                    <FileText size={22} />
                  </div>
                  <div className="doc-info">
                    <h4>{doc.filename}</h4>
                    <p>Size: {doc.size_kb} KB</p>
                    <p>Chunks Indexed: <strong>{doc.chunks_count}</strong></p>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* TAB 4: EVALUATION BENCHMARK */}
        {activeTab === "eval" && (
          <div className="glass-card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "16px", marginBottom: "20px" }}>
              <div>
                <h2 style={{ fontSize: "1.4rem", fontWeight: "800", color: "#ffffff", marginBottom: "4px" }}>
                  Empirical Evaluation Benchmark
                </h2>
                <p style={{ color: "var(--text-muted)", fontSize: "0.88rem" }}>
                  Direct empirical comparison between Ordinary RAG baseline and Adaptive Agentic RAG across factual, multi-step, and unanswerable questions.
                </p>
              </div>

              <button
                type="button"
                className="btn-primary"
                onClick={handleRunBenchmark}
                disabled={evalLoading}
              >
                {evalLoading ? (
                  <>
                    <RefreshCw size={16} className="spin" />
                    Running Evaluation Suite...
                  </>
                ) : (
                  <>
                    <Play size={16} />
                    Run Benchmark Suite
                  </>
                )}
              </button>
            </div>

            {evalSummary && (
              <div>
                <div className="bench-summary-row">
                  <div className="kpi-card">
                    <span className="kpi-title">Ordinary Accuracy</span>
                    <span className="kpi-num">{(evalSummary.ordinary_accuracy * 100).toFixed(0)}%</span>
                    <span className="kpi-delta delta-neg">Baseline</span>
                  </div>

                  <div className="kpi-card" style={{ borderColor: "rgba(99, 102, 241, 0.4)" }}>
                    <span className="kpi-title">Agentic Accuracy</span>
                    <span className="kpi-num" style={{ color: "#a5b4fc" }}>
                      {(evalSummary.agentic_accuracy * 100).toFixed(0)}%
                    </span>
                    <span className="kpi-delta delta-pos">
                      +{((evalSummary.agentic_accuracy - evalSummary.ordinary_accuracy) * 100).toFixed(0)}% Gain
                    </span>
                  </div>

                  <div className="kpi-card">
                    <span className="kpi-title">Avg Latency (ms)</span>
                    <span className="kpi-num">{evalSummary.ordinary_avg_latency_ms.toFixed(0)} vs {evalSummary.agentic_avg_latency_ms.toFixed(0)}</span>
                    <span className="kpi-delta delta-neg">Extra reasoning time</span>
                  </div>

                  <div className="kpi-card">
                    <span className="kpi-title">Avg Retrieval Rounds</span>
                    <span className="kpi-num">{evalSummary.agentic_avg_rounds.toFixed(1)}</span>
                    <span className="kpi-delta delta-pos">Adaptive iterations</span>
                  </div>
                </div>

                <div className="benchmark-table-wrapper">
                  <table className="bench-table">
                    <thead>
                      <tr>
                        <th>#</th>
                        <th>Category</th>
                        <th>Question</th>
                        <th>Expected Fact</th>
                        <th>Ordinary</th>
                        <th>Agentic</th>
                        <th>Latency Delta</th>
                        <th>Verified</th>
                      </tr>
                    </thead>
                    <tbody>
                      {evalSummary.results.map((r) => (
                        <tr key={r.id}>
                          <td>{r.id}</td>
                          <td>
                            <span className={`chip-category-badge ${r.category === "factual" ? "cat-factual" : r.category === "multi_step" ? "cat-multi" : "cat-insufficient"}`}>
                              {r.category}
                            </span>
                          </td>
                          <td style={{ color: "white", maxWidth: "260px" }}>{r.question}</td>
                          <td style={{ color: "var(--accent-emerald)" }}>{r.expected}</td>
                          <td>
                            {r.ordinary_correct ? (
                              <span style={{ color: "var(--accent-emerald)", fontWeight: "700" }}>✓ PASS</span>
                            ) : (
                              <span style={{ color: "var(--accent-rose)", fontWeight: "700" }}>✗ FAIL</span>
                            )}
                          </td>
                          <td>
                            {r.agentic_correct ? (
                              <span style={{ color: "var(--accent-emerald)", fontWeight: "700" }}>✓ PASS</span>
                            ) : (
                              <span style={{ color: "var(--accent-rose)", fontWeight: "700" }}>✗ FAIL</span>
                            )}
                          </td>
                          <td style={{ fontFamily: "var(--font-mono)" }}>
                            +{r.agentic_latency_ms - r.ordinary_latency_ms} ms
                          </td>
                          <td>
                            {r.agentic_verified ? (
                              <span style={{ color: "var(--accent-emerald)" }}>Grounded</span>
                            ) : (
                              <span style={{ color: "var(--accent-amber)" }}>Flagged</span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}

        {/* TAB 5: PROJECT SYNOPSIS */}
        {activeTab === "synopsis" && (
          <div className="glass-card" style={{ maxWidth: "960px", margin: "0 auto", lineHeight: "1.8" }}>
            <div style={{ textAlign: "center", borderBottom: "1px solid var(--border-subtle)", paddingBottom: "20px", marginBottom: "24px" }}>
              <span className="badge-pill badge-neutral" style={{ marginBottom: "10px" }}>
                B.Tech. CSE | VII Semester | Group No. 44
              </span>
              <h2 style={{ fontSize: "1.6rem", fontWeight: "800", color: "#ffffff", margin: "8px 0" }}>
                Adaptive Agentic Retrieval-Augmented Generation (RAG) for Reliable Multi-Step Question Answering
              </h2>
              <p style={{ color: "var(--text-muted)", fontSize: "0.95rem" }}>
                GLA University, Mathura, Uttar Pradesh · Academic Session: 2026–2027 · Proposed Supervisor: Pranshu Singh
              </p>
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "repeat(2, 1fr)", gap: "16px", marginBottom: "24px" }}>
              <div style={{ background: "rgba(0,0,0,0.3)", padding: "16px", borderRadius: "10px", border: "1px solid var(--border-subtle)" }}>
                <h4 style={{ color: "#a5b4fc", marginBottom: "8px" }}>Project Team Members</h4>
                <ul style={{ listStyle: "none", fontSize: "0.86rem", color: "var(--text-muted)" }}>
                  <li>1. Swapnaneel Bhadra (2315002266)</li>
                  <li>2. Aakarsh Saxena (2315000003)</li>
                  <li>3. Ankur Kumar Singh (2315000318)</li>
                  <li>4. Mohit Kumar Singh (2315001385)</li>
                  <li><strong>5. Sagar Paul (2315001917)</strong></li>
                </ul>
              </div>

              <div style={{ background: "rgba(0,0,0,0.3)", padding: "16px", borderRadius: "10px", border: "1px solid var(--border-subtle)" }}>
                <h4 style={{ color: "#a5b4fc", marginBottom: "8px" }}>Zero-Cost Technology Stack</h4>
                <ul style={{ listStyle: "none", fontSize: "0.86rem", color: "var(--text-muted)" }}>
                  <li>• <strong>Backend:</strong> Python 3.13, FastAPI, Uvicorn</li>
                  <li>• <strong>Agent Orchestration:</strong> LangGraph (StateGraph)</li>
                  <li>• <strong>Vector Database:</strong> ChromaDB (Local persistent)</li>
                  <li>• <strong>Embeddings:</strong> SentenceTransformers all-MiniLM-L6-v2 (Local CPU)</li>
                  <li>• <strong>Hybrid Search:</strong> BM25Okapi + Dense Vector (RRF Fusion)</li>
                  <li>• <strong>Frontend:</strong> React 19, Vite, Lucide Icons, Glassmorphic CSS</li>
                  <li>• <strong>LLM API:</strong> Google Gemini 2.5 Flash (Free Tier / $0.00)</li>
                </ul>
              </div>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: "18px", color: "#cbd5e1", fontSize: "0.92rem" }}>
              <div>
                <h3 style={{ color: "white", marginBottom: "6px" }}>1. Abstract & Problem Statement</h3>
                <p>
                  Retrieval-Augmented Generation (RAG) combines information retrieval with large language models to produce responses grounded in external sources. However, conventional RAG systems rely primarily on a single retrieval operation. If the retrieved documents are irrelevant, incomplete, or insufficient for complex queries requiring multiple reasoning steps, the system may produce incorrect or unsupported responses.
                </p>
                <p style={{ marginTop: "6px" }}>
                  This project develops an Adaptive Agentic RAG system that detects insufficient evidence, reformulates queries, performs iterative retrieval, and verifies generated answers before responding.
                </p>
              </div>

              <div>
                <h3 style={{ color: "white", marginBottom: "6px" }}>2. Core Objectives</h3>
                <ul style={{ paddingLeft: "20px" }}>
                  <li>Implement conventional RAG baseline for document-based question answering.</li>
                  <li>Develop LangGraph state machine coordinating planning, retrieval, grading, reformulation, generation, and verification.</li>
                  <li>Integrate ChromaDB vector retrieval with BM25 keyword search and Reciprocal Rank Fusion (RRF).</li>
                  <li>Incorporate Self-RAG style answer verification and source-grounding to suppress hallucinations.</li>
                  <li>Provide comparative empirical research evaluating accuracy, latency, and cost trade-offs.</li>
                </ul>
              </div>

              <div>
                <h3 style={{ color: "white", marginBottom: "6px" }}>3. Viva & Presentation Talking Points</h3>
                <ul style={{ paddingLeft: "20px" }}>
                  <li><strong>Trade-off:</strong> Agentic RAG incurs higher latency (~2-4x) due to multiple LLM reasoning passes, but achieves higher accuracy and drastically reduces unsupported claims.</li>
                  <li><strong>Hybrid Search:</strong> Dense embeddings understand semantic similarity, while BM25 handles precise acronyms and product names (e.g., "NV1", "Roadster"). Combining them via RRF maximizes recall.</li>
                  <li><strong>Zero-Cost Feasibility:</strong> The entire pipeline runs without any paid subscription or GPU cloud instance.</li>
                </ul>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

// Subcomponent: Result Panel for Single or Compare View
function ResultPanel({ data, title, isAgentic }) {
  const [showTrace, setShowTrace] = useState(true);
  const [showSources, setShowSources] = useState(false);

  return (
    <div className="glass-card result-card">
      <div className="card-header-bar">
        <div className={`card-title ${isAgentic ? "title-agentic" : "title-ordinary"}`}>
          {isAgentic ? <BrainCircuit size={20} /> : <Compass size={20} />}
          {title}
        </div>

        {isAgentic ? (
          <span className={`badge-pill ${data.verified ? "badge-verified" : "badge-unverified"}`}>
            {data.verified ? <ShieldCheck size={14} /> : <ShieldAlert size={14} />}
            {data.verified ? "Verified Grounded" : "Hallucination Risk"}
          </span>
        ) : (
          <span className="badge-pill badge-neutral">Single Pass</span>
        )}
      </div>

      {/* KPI Metrics */}
      <div className="metrics-grid">
        <div className="metric-card">
          <span className="metric-label">Latency</span>
          <span className="metric-value">{data.latency_ms} ms</span>
        </div>
        <div className="metric-card">
          <span className="metric-label">Rounds</span>
          <span className="metric-value">{data.retrieval_rounds}</span>
        </div>
        <div className="metric-card">
          <span className="metric-label">Evidence Score</span>
          <span className="metric-value">
            {data.evidence_score !== null ? data.evidence_score.toFixed(2) : "N/A"}
          </span>
        </div>
      </div>

      {/* Answer Body */}
      <div>
        <div style={{ fontSize: "0.8rem", color: "var(--text-dim)", textTransform: "uppercase", fontWeight: "700", marginBottom: "6px" }}>
          Synthesized Answer
        </div>
        <div className="answer-box">
          <p>{data.answer}</p>
        </div>
      </div>

      {/* Reasoning Trace Accordion */}
      <div className="trace-container">
        <div
          className="trace-header"
          onClick={() => setShowTrace(!showTrace)}
          style={{ cursor: "pointer", display: "flex", justifyContent: "space-between" }}
        >
          <span>Reasoning Trace ({data.trace.length} Steps)</span>
          {showTrace ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
        </div>

        {showTrace && (
          <div className="trace-steps">
            {data.trace.map((step, idx) => (
              <div
                key={idx}
                className={`trace-step-item ${
                  step.step.includes("retrieve")
                    ? "step-retrieve"
                    : step.step.includes("grade")
                    ? "step-grade"
                    : step.step.includes("reformulate")
                    ? "step-reformulate"
                    : step.step.includes("generate")
                    ? "step-generate"
                    : step.step.includes("verify")
                    ? "step-verify"
                    : ""
                }`}
              >
                <div className="step-name">{step.step}</div>
                <div className="step-detail">{step.detail}</div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Retrieved Sources Accordion */}
      <div className="trace-container">
        <div
          className="trace-header"
          onClick={() => setShowSources(!showSources)}
          style={{ cursor: "pointer", display: "flex", justifyContent: "space-between" }}
        >
          <span>Retrieved Evidence ({data.sources.length} Sources)</span>
          {showSources ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
        </div>

        {showSources && (
          <div className="sources-list">
            {data.sources.map((src, idx) => (
              <div key={idx} className="source-item">
                <div className="source-meta">
                  <span className="source-filename">{src.source}</span>
                  <span className="source-score">
                    {src.score !== null ? `Score: ${src.score.toFixed(3)}` : "Dense Match"}
                  </span>
                </div>
                <p className="source-excerpt">{src.excerpt}</p>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);
