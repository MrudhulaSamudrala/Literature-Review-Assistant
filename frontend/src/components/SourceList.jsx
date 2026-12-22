export default function SourceList({ sources }) {
  if (!sources?.length) {
    return null;
  }

  return (
    <section className="card sources-card">
      <div className="card-header">
        <div className="card-title-group">
          <span className="card-icon card-icon-secondary">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20" />
              <path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z" />
            </svg>
          </span>
          <div>
            <h2 className="card-title">Sources & Citations</h2>
            <p className="card-subtitle">Verified evidence chunks retrieved from indexed literature</p>
          </div>
        </div>
        <span className="badge badge-sources-count">{sources.length} {sources.length === 1 ? "Citation" : "Citations"}</span>
      </div>

      <div className="sources-grid">
        {sources.map((source, index) => {
          const citationNum = index + 1;
          const key = `${source.chunk_id ?? source.document_id ?? "source"}-${index}`;
          const snippetText = source.snippet || source.text;

          return (
            <div key={key} className="citation-item">
              <div className="citation-header">
                <span className="citation-num">[{citationNum}]</span>
                <span className="citation-title">{source.title || `Evidence Chunk ${citationNum}`}</span>
                {source.score != null && (
                  <span className="citation-score">
                    Score: {typeof source.score === "number" ? source.score.toFixed(3) : source.score}
                  </span>
                )}
              </div>

              <div className="citation-metadata-row">
                {source.page != null && (
                  <span className="meta-tag meta-tag-page">Page {source.page}</span>
                )}
                {source.chunk_id && (
                  <span className="meta-tag meta-tag-chunk">{source.chunk_id}</span>
                )}
                {source.paper_id && (
                  <span className="meta-tag meta-tag-paper">{source.paper_id}</span>
                )}
                {source.section && (
                  <span className="meta-tag meta-tag-section">§ {source.section}</span>
                )}
                {source.source_filename && (
                  <span className="meta-tag meta-tag-file">{source.source_filename}</span>
                )}
              </div>

              {snippetText && (
                <blockquote className="citation-snippet">
                  "{snippetText.trim()}"
                </blockquote>
              )}
            </div>
          );
        })}
      </div>
    </section>
  );
}
