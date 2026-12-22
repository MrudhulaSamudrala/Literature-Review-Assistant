export default function VectorIndexPanel({
  result,
  indexing,
  indexResult,
  indexError,
  onIndex,
  graphIndexing,
  graphIndexResult,
  graphIndexError,
  onGraphIndex,
}) {
  if (!result) {
    return null;
  }

  const vectorIndexed = indexResult?.status === "indexed";
  const graphIndexed = graphIndexResult?.status === "indexed";

  return (
    <section className="card index-status-card">
      <div className="index-status-header">
        <div className="status-header-title">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
          </svg>
          <h3>Index & Retrieval Status</h3>
        </div>
        <span className="paper-ref">Paper: {result.paper_id}</span>
      </div>

      <div className="index-steps-grid">
        {/* 1. PDF Uploaded */}
        <div className="index-step-pill step-completed">
          <span className="step-icon">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3">
              <polyline points="20 6 9 17 4 12" />
            </svg>
          </span>
          <div className="step-content">
            <span className="step-label">PDF Uploaded</span>
            <span className="step-sub">{result.filename || "Uploaded"}</span>
          </div>
        </div>

        {/* 2. Paper Ingested */}
        <div className="index-step-pill step-completed">
          <span className="step-icon">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3">
              <polyline points="20 6 9 17 4 12" />
            </svg>
          </span>
          <div className="step-content">
            <span className="step-label">Paper Ingested</span>
            <span className="step-sub">{result.chunk_count} chunks ready</span>
          </div>
        </div>

        {/* 3. Vector Index */}
        <div className={`index-step-pill ${vectorIndexed ? "step-completed" : "step-pending"}`}>
          <span className="step-icon">
            {vectorIndexed ? (
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3">
                <polyline points="20 6 9 17 4 12" />
              </svg>
            ) : (
              <span className="dot-pending" />
            )}
          </span>
          <div className="step-content">
            <span className="step-label">Vector Index</span>
            <span className="step-sub">
              {vectorIndexed ? "Neo4j Vector Ready" : "Vector Index Pending"}
            </span>
          </div>
          {!vectorIndexed ? (
            <button
              type="button"
              className="btn btn-sm btn-outline"
              onClick={onIndex}
              disabled={indexing}
            >
              {indexing ? (
                <>
                  <span className="btn-spinner" />
                  <span>Indexing...</span>
                </>
              ) : (
                "Index Vector"
              )}
            </button>
          ) : (
            <span className="badge-ready">Ready</span>
          )}
        </div>

        {/* 4. Graph Index */}
        <div className={`index-step-pill ${graphIndexed ? "step-completed" : "step-pending"}`}>
          <span className="step-icon">
            {graphIndexed ? (
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3">
                <polyline points="20 6 9 17 4 12" />
              </svg>
            ) : (
              <span className="dot-pending" />
            )}
          </span>
          <div className="step-content">
            <span className="step-label">Graph Index</span>
            <span className="step-sub">
              {graphIndexed ? "Neo4j Ready" : "Neo4j Pending"}
            </span>
          </div>
          {!graphIndexed ? (
            <button
              type="button"
              className="btn btn-sm btn-outline"
              onClick={onGraphIndex}
              disabled={graphIndexing}
            >
              {graphIndexing ? (
                <>
                  <span className="btn-spinner" />
                  <span>Indexing...</span>
                </>
              ) : (
                "Index Graph"
              )}
            </button>
          ) : (
            <span className="badge-ready">Ready</span>
          )}
        </div>
      </div>

      {indexError ? (
        <div className="alert alert-error">
          <span>Vector Indexing Error: {indexError}</span>
        </div>
      ) : null}

      {graphIndexError ? (
        <div className="alert alert-error">
          <span>Graph Indexing Error: {graphIndexError}</span>
        </div>
      ) : null}

      {(vectorIndexed || graphIndexed) && (
        <div className="index-summary-footer">
          {vectorIndexed && indexResult && (
            <span className="summary-tag">
              Vector: {indexResult.chunk_count} chunks embedded with {indexResult.embedding_model}
            </span>
          )}
          {graphIndexed && graphIndexResult && (
            <span className="summary-tag">
              Graph: {graphIndexResult.entity_count} entities, {graphIndexResult.relationship_count} relationships in Neo4j
            </span>
          )}
        </div>
      )}
    </section>
  );
}
