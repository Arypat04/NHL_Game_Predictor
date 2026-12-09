import { useRovingTablist } from "./roving"

/* Primary mode switch: the match predictor is the headline product; Edges is a
   secondary odds/value layer, styled subordinate so the predictor leads. */
const VIEWS = [
  { key: "predictions", label: "Match Predictor" },
  { key: "edges", label: "Edges", tag: "odds" },
]

export default function ViewTabs({ selectedView, onViewSelect }) {
  const { refs, onKeyDown } = useRovingTablist()
  return (
    <div className="seg seg--views" role="tablist" aria-label="View">
      {VIEWS.map((v, i) => (
        <button
          key={v.key}
          ref={(el) => (refs.current[i] = el)}
          role="tab"
          aria-selected={selectedView === v.key}
          aria-controls="linelab-panel"
          tabIndex={selectedView === v.key ? 0 : -1}
          className={`seg-btn ${v.tag ? "seg-btn--aux" : ""} ${selectedView === v.key ? "is-active" : ""}`}
          onClick={() => onViewSelect(v.key)}
          onKeyDown={(e) => onKeyDown(e, i, VIEWS.length)}
        >
          {v.label}
          {v.tag && <span className="seg-tag">{v.tag}</span>}
        </button>
      ))}
    </div>
  )
}
