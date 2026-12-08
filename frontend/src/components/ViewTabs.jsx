import { useRovingTablist } from "./roving"

/* Primary mode switch: the match predictor (default) vs the betting-edge view.
   Predictions is the first-and-foremost product; Edges is the odds/value layer. */
const VIEWS = [
  { key: "predictions", label: "Predictions" },
  { key: "edges", label: "Edges" },
]

export default function ViewTabs({ selectedView, onViewSelect }) {
  const { refs, onKeyDown } = useRovingTablist()
  return (
    <div className="seg" role="tablist" aria-label="View">
      {VIEWS.map((v, i) => (
        <button
          key={v.key}
          ref={(el) => (refs.current[i] = el)}
          role="tab"
          aria-selected={selectedView === v.key}
          aria-controls="linelab-panel"
          tabIndex={selectedView === v.key ? 0 : -1}
          className={`seg-btn ${selectedView === v.key ? "is-active" : ""}`}
          onClick={() => onViewSelect(v.key)}
          onKeyDown={(e) => onKeyDown(e, i, VIEWS.length)}
        >
          {v.label}
        </button>
      ))}
    </div>
  )
}
