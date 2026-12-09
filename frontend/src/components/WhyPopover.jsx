import { useState, useRef, useEffect, useId, useCallback, useLayoutEffect } from "react"
import { createPortal } from "react-dom"
import ProbShift from "./ProbShift"

/* Per-game "why" affordance on a prediction row. Shows the lineup note inline
   (or a muted "Why this pick?" when nothing is flagged) and, on hover or tap,
   opens a card explaining how the model reached its number: the form-only vs
   with-lineup win chance and which players moved it. The card is portaled to
   <body> so the board's rounded overflow:hidden never clips it. */
export default function WhyPopover({ game, explain, state, onOpen }) {
  const [open, setOpen] = useState(false)
  const [pos, setPos] = useState(null)        // {top, left, placement}
  const anchorRef = useRef(null)
  const cardRef = useRef(null)
  const closeTimer = useRef(0)
  const id = useId()
  const note = game.Lineup_Note

  const show = useCallback(() => {
    clearTimeout(closeTimer.current)
    onOpen?.()
    setOpen(true)
  }, [onOpen])
  const hideSoon = useCallback(() => {
    clearTimeout(closeTimer.current)
    closeTimer.current = setTimeout(() => setOpen(false), 130)
  }, [])

  // place the card relative to the trigger, clamped to the viewport
  const place = useCallback(() => {
    const a = anchorRef.current
    if (!a) return
    const r = a.getBoundingClientRect()
    const W = 340
    const left = Math.max(12, Math.min(r.left, window.innerWidth - W - 12))
    const below = window.innerHeight - r.bottom
    const placement = below < 300 && r.top > below ? "above" : "below"
    setPos({
      left,
      top: placement === "below" ? r.bottom + 6 : r.top - 6,
      placement,
    })
  }, [])

  useLayoutEffect(() => { if (open) place() }, [open, place, explain, state])

  useEffect(() => {
    if (!open) return
    const onDoc = (e) => {
      if (anchorRef.current?.contains(e.target) || cardRef.current?.contains(e.target)) return
      setOpen(false)
    }
    const onKey = (e) => { if (e.key === "Escape") setOpen(false) }
    const onScroll = () => setOpen(false)
    document.addEventListener("mousedown", onDoc)
    document.addEventListener("keydown", onKey)
    window.addEventListener("scroll", onScroll, true)
    window.addEventListener("resize", onScroll)
    return () => {
      document.removeEventListener("mousedown", onDoc)
      document.removeEventListener("keydown", onKey)
      window.removeEventListener("scroll", onScroll, true)
      window.removeEventListener("resize", onScroll)
    }
  }, [open])

  return (
    <div className="why" ref={anchorRef} onMouseEnter={show} onMouseLeave={hideSoon}>
      <button
        type="button"
        className={`why-trigger ${note ? "has-note" : ""}`}
        aria-expanded={open}
        aria-controls={open ? id : undefined}
        onClick={() => (open ? setOpen(false) : show())}
        onFocus={show}
        onBlur={hideSoon}
      >
        {note ? <span className="why-note">{note}</span> : <span className="why-ask">Why this pick?</span>}
        <span className="why-caret" aria-hidden="true" />
      </button>

      {open && pos && createPortal(
        <div
          ref={cardRef}
          id={id}
          role="dialog"
          aria-label={`How the model sees ${game.Away} at ${game.Home}`}
          className={`why-card is-${pos.placement}`}
          style={{
            left: pos.left,
            [pos.placement === "below" ? "top" : "bottom"]:
              pos.placement === "below" ? pos.top : window.innerHeight - pos.top,
          }}
          onMouseEnter={show}
          onMouseLeave={hideSoon}
        >
          <WhyBody game={game} explain={explain} state={state} />
        </div>,
        document.body,
      )}
    </div>
  )
}

function WhyBody({ game, explain, state }) {
  if (!explain) {
    const msg = state === "error" ? "Couldn't load the lineup just now."
      : state === "ready" ? "No lineup detail for this game."
      : "Reading the lineup…"
    return <div className="why-loading">{msg}</div>
  }
  const hasFactors = explain.home_factors.length || explain.away_factors.length
  return (
    <>
      <div className="why-head">
        <span className="why-tick" aria-hidden="true" />
        <span className="why-title">How the model sees this</span>
      </div>
      <ProbShift
        base={explain.base_home_prob}
        final={explain.final_home_prob}
        homeCode={game.Home}
        awayCode={game.Away}
      />
      {hasFactors ? (
        <div className="why-groups">
          <FactorGroup code={game.Away} items={explain.away_factors} />
          <FactorGroup code={game.Home} items={explain.home_factors} />
        </div>
      ) : (
        <p className="why-none">No key players ruled in or out — this is the model on recent form alone.</p>
      )}
      <p className="why-summary">{explain.summary}</p>
    </>
  )
}

function FactorGroup({ code, items }) {
  if (!items.length) return null
  return (
    <div className="why-group">
      <div className="why-team mono">{code}</div>
      <ul className="why-list">
        {items.map((f, i) => (
          <li key={i} className="why-factor">
            <span className="why-player">{f.player}</span>
            <span className="why-status">{f.status}</span>
            <span className={`why-dir is-${f.direction}`}>{f.direction}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}
