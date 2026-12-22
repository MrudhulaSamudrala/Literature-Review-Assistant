import { useState, useRef } from "react";

export default function PdfUpload({
  file,
  onFileChange,
  onUpload,
  status,
  error,
  uploading,
  result,
}) {
  const [isDragging, setIsDragging] = useState(false);
  const [showDetails, setShowDetails] = useState(false);
  const fileInputRef = useRef(null);

  function handleDragOver(e) {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(true);
  }

  function handleDragLeave(e) {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  }

  function handleDrop(e) {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    const droppedFile = e.dataTransfer.files?.[0];
    if (droppedFile && (droppedFile.type === "application/pdf" || droppedFile.name.endsWith(".pdf"))) {
      onFileChange(droppedFile);
    }
  }

  function formatBytes(bytes) {
    if (!bytes || bytes === 0) return "0 Bytes";
    const k = 1024;
    const sizes = ["Bytes", "KB", "MB", "GB"];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + " " + sizes[i];
  }

  return (
    <section className="card upload-card">
      <div className="card-header">
        <div className="card-title-group">
          <span className="card-icon">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
              <polyline points="14 2 14 8 20 8" />
              <line x1="16" y1="13" x2="8" y2="13" />
              <line x1="16" y1="17" x2="8" y2="17" />
              <polyline points="10 9 9 9 8 9" />
            </svg>
          </span>
          <div>
            <h2 className="card-title">Upload Research Paper</h2>
            <p className="card-subtitle">PDF papers are automatically parsed and split into semantic chunks</p>
          </div>
        </div>
      </div>

      {!result ? (
        <div className="upload-flow">
          <div
            className={`dropzone ${isDragging ? "dropzone-active" : ""} ${file ? "has-file" : ""}`}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="application/pdf,.pdf"
              className="sr-only"
              onChange={(e) => onFileChange(e.target.files?.[0] ?? null)}
            />

            <div className="dropzone-content">
              <div className="dropzone-icon">
                <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                  <polyline points="17 8 12 3 7 8" />
                  <line x1="12" y1="3" x2="12" y2="15" />
                </svg>
              </div>
              <div className="dropzone-text">
                <span className="dropzone-prompt">
                  <strong>Click to browse</strong> or drag & drop your research paper
                </span>
                <span className="dropzone-hint">Standard PDF format up to 50MB</span>
              </div>
            </div>
          </div>

          {file ? (
            <div className="selected-file-bar">
              <div className="selected-file-info">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                  <polyline points="14 2 14 8 20 8" />
                </svg>
                <span className="file-name">{file.name}</span>
                <span className="file-size">({formatBytes(file.size)})</span>
              </div>
              <button
                type="button"
                className="btn btn-primary"
                onClick={onUpload}
                disabled={uploading}
              >
                {uploading ? (
                  <>
                    <span className="btn-spinner" />
                    <span>Processing Paper...</span>
                  </>
                ) : (
                  <>
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                      <polyline points="20 6 9 17 4 12" />
                    </svg>
                    <span>Upload & Process PDF</span>
                  </>
                )}
              </button>
            </div>
          ) : null}

          {uploading ? (
            <div className="progress-banner">
              <div className="pulse-dot" />
              <span>Extracting PDF text, recognizing sections, and computing semantic chunk boundaries...</span>
            </div>
          ) : null}

          {error ? (
            <div className="alert alert-error">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <circle cx="12" cy="12" r="10" />
                <line x1="12" y1="8" x2="12" y2="12" />
                <line x1="12" y1="16" x2="12.01" y2="16" />
              </svg>
              <span>{error}</span>
            </div>
          ) : null}

          {status && !error ? (
            <div className="status-note">{status}</div>
          ) : null}
        </div>
      ) : (
        /* Paper ready card */
        <div className="paper-ready-card">
          <div className="paper-ready-header">
            <div className="paper-ready-badge">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14" />
                <polyline points="22 4 12 14.01 9 11.01" />
              </svg>
              <span>Paper Ready</span>
            </div>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={() => {
                onFileChange(null);
                fileInputRef.current?.click();
              }}
            >
              Upload another paper
            </button>
          </div>

          <div className="paper-main-meta">
            <h3 className="paper-filename">{result.filename || file?.name || "Uploaded Research Paper"}</h3>
            <div className="paper-badges-row">
              <span className="meta-pill">{result.page_count} pages</span>
              <span className="meta-pill">{result.chunk_count} semantic chunks</span>
              <span className="meta-pill meta-pill-accent">ID: {result.paper_id}</span>
              <span className="meta-pill meta-pill-success">Status: Ready</span>
            </div>
          </div>

          <div className="technical-details-toggle">
            <button
              type="button"
              className="toggle-link"
              onClick={() => setShowDetails(!showDetails)}
            >
              <span>{showDetails ? "Hide technical details" : "View technical details"}</span>
              <svg
                width="14"
                height="14"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                style={{ transform: showDetails ? "rotate(180deg)" : "none", transition: "transform 0.2s" }}
              >
                <polyline points="6 9 12 15 18 9" />
              </svg>
            </button>

            {showDetails ? (
              <div className="technical-details-grid">
                <div className="detail-item">
                  <span className="detail-label">Paper ID</span>
                  <span className="detail-value">{result.paper_id}</span>
                </div>
                <div className="detail-item">
                  <span className="detail-label">Filename</span>
                  <span className="detail-value">{result.filename}</span>
                </div>
                <div className="detail-item">
                  <span className="detail-label">Ingestion Status</span>
                  <span className="detail-value">{result.status}</span>
                </div>
                <div className="detail-item">
                  <span className="detail-label">Total Pages</span>
                  <span className="detail-value">{result.page_count}</span>
                </div>
                <div className="detail-item">
                  <span className="detail-label">Semantic Chunks</span>
                  <span className="detail-value">{result.chunk_count}</span>
                </div>
                <div className="detail-item">
                  <span className="detail-label">Processing Time</span>
                  <span className="detail-value">{result.processing_time_seconds}s</span>
                </div>
              </div>
            ) : null}
          </div>
        </div>
      )}
    </section>
  );
}
