/* A compact before/after bar for the "why" card: away on the left, home on the
   right. A hollow mark sits at the model's home-win chance on form alone; a
   filled mark at its chance with today's lineup; the band between them is how
   much who's-playing moved it. Plain-language, no jargon. */
export default function ProbShift({ base, final, homeCode = "HOME", awayCode = "AWAY" }) {
  const toPct = (v) => `${Math.round(v * 100)}%`
  const lo = Math.min(base, final)
  const hi = Math.max(base, final)
  const moved = Math.round((hi - lo) * 100) >= 1

  return (
    <div
      className="shift"
      role="img"
      aria-label={`On form, ${homeCode} ${toPct(base)} to win; with today's lineup, ${homeCode} ${toPct(final)}.`}
    >
      <div className="shift-track">
        {[0, 50, 100].map((t) => (
          <span key={t} className={`shift-tick ${t === 50 ? "is-mid" : ""}`} style={{ left: `${t}%` }} />
        ))}
        {moved && <span className="shift-band" style={{ left: toPct(lo), width: `${(hi - lo) * 100}%` }} />}
        <span className="shift-mk shift-mk--base" style={{ left: toPct(base) }} aria-hidden="true" />
        <span className="shift-mk shift-mk--final" style={{ left: toPct(final) }} aria-hidden="true" />
      </div>
      <div className="shift-legend">
        <span className="shift-cap">{awayCode}</span>
        <span className="shift-reads">
          <span className="shift-read"><i className="shift-swatch shift-swatch--base" />on form <b>{toPct(base)}</b></span>
          <span className="shift-read"><i className="shift-swatch shift-swatch--final" />with lineup <b>{toPct(final)}</b></span>
        </span>
        <span className="shift-cap">{homeCode}</span>
      </div>
    </div>
  )
}
