import { useState } from "react";

export default function AnswerPanel({ result, error, loading }) {
  const [copied, setCopied] = useState(false);

  function copyToClipboard(text) {
    if (!text) return;
    navigator.clipboard.writeText(text).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    });
  }

  if (error) {
    return (
      <section className="card answer-card error-answer-card">
        <div className="card-header">
          <div className="card-title-group">
            <span className="card-icon card-icon-danger">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <circle cx="12" cy="12" r="10" />
                <line x1="12" y1="8" x2="12" y2="12" />
                <line x1="12" y1="16" x2="12.01" y2="16" />
              </svg>
            </span>
            <div>
              <h2 className="card-title">Generation Error</h2>
              <p className="card-subtitle">Unable to complete answer synthesis</p>
            </div>
          </div>
        </div>
        <div className="alert alert-error">
          <p>{error}</p>
        </div>
      </section>
    );
  }

  if (loading) {
    return (
      <section className="card answer-card loading-answer-card">
        <div className="card-header">
          <div className="card-title-group">
            <span className="card-icon card-icon-primary">
              <span className="btn-spinner" />
            </span>
            <div>
              <h2 className="card-title">Generating Answer</h2>
              <p className="card-subtitle">Retrieving evidence chunks and synthesizing grounded response...</p>
            </div>
          </div>
        </div>
        <div className="skeleton-wrapper">
          <div className="skeleton-line skeleton-line-title" />
          <div className="skeleton-line" />
          <div className="skeleton-line" />
          <div className="skeleton-line skeleton-line-short" />
        </div>
      </section>
    );
  }

  if (!result) {
    return (
      <section className="card answer-card empty-answer-card">
        <div className="empty-state">
          <div className="empty-icon">
            <svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
              <path d="M21 11.5a8.38 8.38 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.38 8.38 0 0 1-3.8-.9L3 21l1.9-5.7a8.38 8.38 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.38 8.38 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8v.5z" />
            </svg>
          </div>
          <h3 className="empty-title">No Answer Generated Yet</h3>
          <p className="empty-description">
            Upload a research paper, verify indexing is ready, and ask a question to receive a verified, grounded answer with page citations.
          </p>
        </div>
      </section>
    );
  }

  // Handle Compare All View
  if (result.comparison) {
    const { vector, graph, hybrid } = result.comparison;
    return (
      <section className="card answer-card comparison-answer-card">
        <div className="card-header">
          <div className="card-title-group">
            <span className="card-icon card-icon-primary">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <rect x="2" y="3" width="20" height="18" rx="2" />
                <line x1="9" y1="3" x2="9" y2="21" />
              </svg>
            </span>
            <div>
              <h2 className="card-title">Retrieval Comparison</h2>
              <p className="card-subtitle">Side-by-side synthesis across VectorRAG, GraphRAG, and HybridRAG</p>
            </div>
          </div>
          <span className="badge badge-comparison">3-Way Evaluation</span>
        </div>

        <div className="comparison-grid">
          {/* VectorRAG Card */}
          <div className="comparison-col">
            <div className="col-header col-header-vector">
              <span className="col-badge badge-vector">VectorRAG</span>
              <span className="col-sub">Dense Semantic Search</span>
            </div>
            <div className="col-body">
              <p className="comparison-text">{vector.answer}</p>
            </div>
            <div className="col-footer">
              <span>{vector.sources?.length || 0} citations</span>
            </div>
          </div>

          {/* GraphRAG Card */}
          <div className="comparison-col">
            <div className="col-header col-header-graph">
              <span className="col-badge badge-graph">GraphRAG</span>
              <span className="col-sub">Knowledge Graph Entities</span>
            </div>
            <div className="col-body">
              <p className="comparison-text">{graph.answer}</p>
            </div>
            <div className="col-footer">
              <span>{graph.sources?.length || 0} citations</span>
            </div>
          </div>

          {/* HybridRAG Card */}
          <div className="comparison-col col-highlight">
            <div className="col-header col-header-hybrid">
              <span className="col-badge badge-hybrid">HybridRAG</span>
              <span className="col-sub">RRF Dense + Graph Fusion</span>
            </div>
            <div className="col-body">
              <p className="comparison-text">{hybrid.answer}</p>
            </div>
            <div className="col-footer">
              <span>{hybrid.sources?.length || 0} citations</span>
            </div>
          </div>
        </div>
      </section>
    );
  }

  // Handle Standard Single Mode Answer
  const method = result.retrieval_method || result.mode || "VectorRAG";
  const modelName = result.llm_model || "google/flan-t5-small";

  return (
    <section className="card answer-card">
      <div className="card-header">
        <div className="card-title-group">
          <span className="card-icon card-icon-success">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14" />
              <polyline points="22 4 12 14.01 9 11.01" />
            </svg>
          </span>
          <div>
            <h2 className="card-title">Answer</h2>
            <p className="card-subtitle">Synthesized from grounded scientific paper evidence</p>
          </div>
        </div>

        <div className="answer-header-badges">
          <span className="badge badge-method">{method}</span>
          <span className="badge badge-model">{modelName}</span>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => copyToClipboard(result.answer)}
            title="Copy answer to clipboard"
          >
            {copied ? (
              <>
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                  <polyline points="20 6 9 17 4 12" />
                </svg>
                <span>Copied</span>
              </>
            ) : (
              <>
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <rect x="9" y="9" width="13" height="13" rx="2" ry="2" />
                  <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
                </svg>
                <span>Copy</span>
              </>
            )}
          </button>
        </div>
      </div>

      <div className="answer-content">
        <p className="answer-prose">{result.answer}</p>
      </div>

      {result.total_latency_ms != null && (
        <div className="answer-latency-bar">
          <span className="latency-label">Pipeline Latency:</span>
          <div className="latency-metrics">
            {result.embedding_latency_ms != null && (
              <span className="latency-tag">Embedding: {result.embedding_latency_ms.toFixed(1)}ms</span>
            )}
            {result.retrieval_latency_ms != null && (
              <span className="latency-tag">Retrieval: {result.retrieval_latency_ms.toFixed(1)}ms</span>
            )}
            {result.generation_latency_ms != null && (
              <span className="latency-tag">Generation: {result.generation_latency_ms.toFixed(1)}ms</span>
            )}
            <span className="latency-tag latency-tag-total">Total: {result.total_latency_ms.toFixed(1)}ms</span>
          </div>
        </div>
      )}
    </section>
  );
}
