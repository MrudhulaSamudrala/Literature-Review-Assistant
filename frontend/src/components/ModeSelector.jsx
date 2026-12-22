import { RAG_MODES } from "../types";

export default function ModeSelector({ value, onChange, className = "" }) {
  return (
    <div className={`retrieval-mode-control ${className}`}>
      <span className="control-label">Retrieval Method:</span>
      <div className="segmented-control" role="radiogroup" aria-label="Retrieval Method">
        {RAG_MODES.map((mode) => {
          const isActive = value === mode.id;
          return (
            <button
              type="button"
              key={mode.id}
              role="radio"
              aria-checked={isActive}
              disabled={mode.disabled}
              className={`segmented-item ${isActive ? "active" : ""}`}
              onClick={() => onChange(mode.id)}
              title={mode.description}
            >
              <span className="mode-indicator" />
              <span className="mode-title">{mode.label}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
