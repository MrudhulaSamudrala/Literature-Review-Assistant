import { useEffect, useState } from "react";
import AnswerPanel from "../components/AnswerPanel.jsx";
import PdfUpload from "../components/PdfUpload.jsx";
import QuestionForm from "../components/QuestionForm.jsx";
import SourceList from "../components/SourceList.jsx";
import VectorIndexPanel from "../components/VectorIndexPanel.jsx";
import {
  getHealth,
  indexGraph,
  indexVectorPaper,
  queryGraphRAG,
  queryHybridRAG,
  queryVectorRAG,
  uploadDocument,
} from "../services/api.js";

export default function HomePage() {
  const [mode, setMode] = useState("vector");
  const [file, setFile] = useState(null);
  const [uploadStatus, setUploadStatus] = useState("");
  const [uploadError, setUploadError] = useState("");
  const [uploadResult, setUploadResult] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [indexResult, setIndexResult] = useState(null);
  const [indexError, setIndexError] = useState("");
  const [indexing, setIndexing] = useState(false);
  const [graphIndexResult, setGraphIndexResult] = useState(null);
  const [graphIndexError, setGraphIndexError] = useState("");
  const [graphIndexing, setGraphIndexing] = useState(false);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [healthStatus, setHealthStatus] = useState("checking");
  const [healthDetail, setHealthDetail] = useState("");

  useEffect(() => {
    getHealth()
      .then((payload) => {
        setHealthStatus(payload.status === "ok" ? "online" : "warning");
        setHealthDetail(`${payload.service} · ${payload.status}`);
      })
      .catch(() => {
        setHealthStatus("offline");
        setHealthDetail("API unavailable — start the FastAPI backend on port 8000");
      });
  }, []);

  async function handleUpload() {
    if (!file) return;
    setUploading(true);
    setUploadStatus("");
    setUploadError("");
    setUploadResult(null);
    setIndexResult(null);
    setIndexError("");
    setGraphIndexResult(null);
    setGraphIndexError("");
    try {
      const payload = await uploadDocument(file);
      setUploadResult(payload);
      setUploadStatus(
        `${payload.paper_id} ingested with ${payload.page_count} pages and ${payload.chunk_count} chunks.`
      );
    } catch (err) {
      setUploadError(err.message);
    } finally {
      setUploading(false);
    }
  }

  async function handleIndex() {
    if (!uploadResult?.paper_id) return;
    setIndexing(true);
    setIndexError("");
    setIndexResult(null);
    try {
      const payload = await indexVectorPaper(uploadResult.paper_id);
      setIndexResult(payload);
    } catch (err) {
      setIndexError(err.message);
    } finally {
      setIndexing(false);
    }
  }

  async function handleGraphIndex() {
    if (!uploadResult?.paper_id) return;
    setGraphIndexing(true);
    setGraphIndexError("");
    setGraphIndexResult(null);
    try {
      const payload = await indexGraph(uploadResult.paper_id);
      setGraphIndexResult(payload);
    } catch (err) {
      setGraphIndexError(err.message);
    } finally {
      setGraphIndexing(false);
    }
  }

  async function handleAsk() {
    if (!uploadResult?.paper_id || !question.trim()) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const paperIds = [uploadResult.paper_id];
      let payload;
      if (mode === "vector") {
        payload = await queryVectorRAG({ question, paperIds });
      } else if (mode === "graph") {
        payload = await queryGraphRAG({ question, paperIds });
      } else if (mode === "hybrid") {
        payload = await queryHybridRAG({ question, paperIds });
      } else if (mode === "compare") {
        const [vRes, gRes, hRes] = await Promise.allSettled([
          queryVectorRAG({ question, paperIds }),
          queryGraphRAG({ question, paperIds }),
          queryHybridRAG({ question, paperIds }),
        ]);
        const comparison = {
          vector: {
            answer: vRes.status === "fulfilled" ? vRes.value.answer : `Error: ${vRes.reason?.message || "Failed"}`,
            sources: vRes.status === "fulfilled" ? (vRes.value.sources || []) : [],
          },
          graph: {
            answer: gRes.status === "fulfilled" ? gRes.value.answer : `Error: ${gRes.reason?.message || "Failed"}`,
            sources: gRes.status === "fulfilled" ? (gRes.value.sources || []) : [],
          },
          hybrid: {
            answer: hRes.status === "fulfilled" ? hRes.value.answer : `Error: ${hRes.reason?.message || "Failed"}`,
            sources: hRes.status === "fulfilled" ? (hRes.value.sources || []) : [],
          },
        };
        const parts = [
          `VectorRAG:\n${comparison.vector.answer}`,
          `GraphRAG:\n${comparison.graph.answer}`,
          `HybridRAG:\n${comparison.hybrid.answer}`,
        ];
        const combinedSources = [
          ...comparison.vector.sources,
          ...comparison.graph.sources,
          ...comparison.hybrid.sources,
        ];
        payload = {
          retrieval_method: "Compare All",
          comparison,
          answer: parts.join("\n\n"),
          sources: combinedSources,
        };
      }
      setResult(payload);
    } catch (err) {
      setResult(null);
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const vectorIndexed = indexResult?.status === "indexed";
  const graphIndexed = graphIndexResult?.status === "indexed";
  const hasQuestion = question.trim().length > 0;
  const canAsk =
    uploadResult?.paper_id &&
    hasQuestion &&
    (mode === "vector"
      ? vectorIndexed
      : mode === "graph"
      ? graphIndexed
      : mode === "hybrid"
      ? vectorIndexed || graphIndexed
      : vectorIndexed || graphIndexed);

  let askHint = "";
  if (!uploadResult?.paper_id) {
    askHint = "Upload a research paper first to start asking questions.";
  } else if (mode === "vector" && !vectorIndexed) {
    askHint = "Click 'Index Vector' in the status bar above before asking with VectorRAG.";
  } else if (mode === "graph" && !graphIndexed) {
    askHint = "Click 'Index Graph' in the status bar above before asking with GraphRAG.";
  } else if (mode === "hybrid" && !vectorIndexed && !graphIndexed) {
    askHint = "Index this paper before asking with HybridRAG.";
  } else {
    askHint = `${
      mode === "vector"
        ? "VectorRAG: Semantic similarity retrieval via Neo4j Vector Index"
        : mode === "graph"
        ? "GraphRAG: Knowledge graph traversal via Neo4j"
        : mode === "hybrid"
        ? "HybridRAG: Fuses vector semantic retrieval and knowledge graph entities via RRF"
        : "Compare All: Evaluates question across VectorRAG, GraphRAG, and HybridRAG"
    }`;
  }

  return (
    <div className="app-container">
      {/* Header */}
      <header className="app-header">
        <div className="header-inner">
          <div className="header-brand">
            <div className="brand-logo">
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20" />
                <path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z" />
                <circle cx="12" cy="9" r="2" />
                <path d="M12 13v2" />
              </svg>
            </div>
            <div>
              <h1 className="brand-title">Smart Literature Review Assistant</h1>
              <p className="brand-subtitle">
                AI-powered research paper analysis · Grounded answers with verified citations
              </p>
            </div>
          </div>

          <div className="header-status" title={healthDetail}>
            <span className={`status-indicator ${healthStatus}`} />
            <span className="status-text">
              {healthStatus === "online" ? "System Ready" : healthStatus === "checking" ? "Connecting..." : "API Offline"}
            </span>
          </div>
        </div>
      </header>

      {/* Main Content Layout */}
      <main className="app-main">
        <div className="workflow-column">
          {/* 1. Upload Section */}
          <PdfUpload
            file={file}
            onFileChange={setFile}
            onUpload={handleUpload}
            status={uploadStatus}
            error={uploadError}
            result={uploadResult}
            uploading={uploading}
          />

          {/* 2. Paper & Index Status */}
          <VectorIndexPanel
            result={uploadResult}
            indexing={indexing}
            indexResult={indexResult}
            indexError={indexError}
            onIndex={handleIndex}
            graphIndexing={graphIndexing}
            graphIndexResult={graphIndexResult}
            graphIndexError={graphIndexError}
            onGraphIndex={handleGraphIndex}
          />

          {/* 3. Question Form with Integrated Mode Selector */}
          <QuestionForm
            question={question}
            onQuestionChange={setQuestion}
            onSubmit={handleAsk}
            loading={loading}
            canAsk={canAsk}
            hint={askHint}
            mode={mode}
            onModeChange={setMode}
          />

          {/* 4. Answer Section */}
          <AnswerPanel result={result} error={error} loading={loading} />

          {/* 5. Sources and Citations */}
          <SourceList sources={result?.sources} />
        </div>
      </main>

      {/* Modern Academic Footer */}
      <footer className="app-footer">
        <div className="footer-inner">
          <p>Smart Literature Review Assistant · Powered by Neo4j Vector & Graph, LlamaIndex & FLAN-T5</p>
        </div>
      </footer>
    </div>
  );
}
