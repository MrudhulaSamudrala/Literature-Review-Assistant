import { EXAMPLE_QUESTIONS } from "../types";
import ModeSelector from "./ModeSelector.jsx";

export default function QuestionForm({
  question,
  onQuestionChange,
  onSubmit,
  loading,
  canAsk,
  hint,
  mode,
  onModeChange,
}) {
  const modeLabel =
    mode === "graph"
      ? "GraphRAG"
      : mode === "hybrid"
      ? "HybridRAG"
      : mode === "compare"
      ? "Compare All"
      : "VectorRAG";

  function handleKeyDown(e) {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
      if (canAsk && !loading) {
        onSubmit();
      }
    }
  }

  return (
    <section className="card question-card">
      <div className="card-header">
        <div className="card-title-group">
          <span className="card-icon card-icon-primary">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <circle cx="11" cy="11" r="8" />
              <line x1="21" y1="21" x2="16.65" y2="16.65" />
            </svg>
          </span>
          <div>
            <h2 className="card-title">Ask a Research Question</h2>
            <p className="card-subtitle">Synthesize grounded answers with verified section and page citations</p>
          </div>
        </div>
      </div>

      <div className="question-input-wrapper">
        <textarea
          className="question-textarea"
          rows={3}
          value={question}
          onChange={(event) => onQuestionChange(event.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="What are the main contributions and methodology of this paper?"
        />
      </div>

      {/* Example suggestion chips */}
      <div className="example-queries">
        <span className="example-label">Try asking:</span>
        <div className="example-chips">
          {EXAMPLE_QUESTIONS.map((q, idx) => (
            <button
              type="button"
              key={idx}
              className="chip-btn"
              onClick={() => onQuestionChange(q)}
            >
              {q}
            </button>
          ))}
        </div>
      </div>

      <div className="question-actions-bar">
        {onModeChange ? (
          <ModeSelector value={mode} onChange={onModeChange} />
        ) : null}

        <div className="submit-group">
          <button
            type="button"
            className="btn btn-primary btn-lg"
            onClick={onSubmit}
            disabled={!canAsk || loading}
          >
            {loading ? (
              <>
                <span className="btn-spinner" />
                <span>Generating Answer...</span>
              </>
            ) : (
              <>
                <span>Ask with {modeLabel}</span>
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <line x1="5" y1="12" x2="19" y2="12" />
                  <polyline points="12 5 19 12 12 19" />
                </svg>
              </>
            )}
          </button>
        </div>
      </div>

      {hint ? (
        <div className="question-hint">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <circle cx="12" cy="12" r="10" />
            <line x1="12" y1="16" x2="12" y2="12" />
            <line x1="12" y1="8" x2="12.01" y2="8" />
          </svg>
          <span>{hint}</span>
        </div>
      ) : null}
    </section>
  );
}
