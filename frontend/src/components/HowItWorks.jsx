import { useState, useEffect, useRef, useId } from "react"
import { createPortal } from "react-dom"
import { IconHelp, IconClose } from "./Icons"

/* A global "how the model works" info card, opened from a ? button in the
   header. Where the per-game "Why this pick?" popover answers "why THIS pick",
   this answers "how does the whole thing decide" — team strength (Elo), the
   formula, and how today's lineup nudges the number. Casual-legible: the math
   is shown, but every line has a plain-English gloss. Portaled to <body> as a
   centered modal so nothing on the page clips it. */
export default function HowItWorks() {
  const [open, setOpen] = useState(false)
  const closeRef = useRef(null)
  const titleId = useId()

  // lock page scroll, focus the close button, and wire Escape while open
  useEffect(() => {
    if (!open) return
    const prev = document.body.style.overflow
    document.body.style.overflow = "hidden"
    closeRef.current?.focus()
    const onKey = (e) => { if (e.key === "Escape") setOpen(false) }
    document.addEventListener("keydown", onKey)
    return () => {
      document.body.style.overflow = prev
      document.removeEventListener("keydown", onKey)
    }
  }, [open])

  return (
    <>
      <button
        type="button"
        className="help-toggle"
        onClick={() => setOpen(true)}
        aria-label="How the model works"
        title="How the model works"
      >
        <IconHelp size={17} />
      </button>

      {open && createPortal(
        <div className="howto-overlay" onMouseDown={() => setOpen(false)}>
          <div
            className="howto"
            role="dialog"
            aria-modal="true"
            aria-labelledby={titleId}
            onMouseDown={(e) => e.stopPropagation()}
          >
            <div className="howto-head">
              <span className="howto-tick" aria-hidden="true" />
              <h2 className="howto-title" id={titleId}>How the model works</h2>
              <button
                ref={closeRef}
                type="button"
                className="howto-x"
                onClick={() => setOpen(false)}
                aria-label="Close"
              >
                <IconClose size={16} />
              </button>
            </div>

            <p className="howto-lede">
              How each win chance gets picked, in plain terms.
            </p>

            <ol className="howto-steps">
              <li className="howto-step">
                <span className="howto-num mono">1</span>
                <p className="howto-p">
                  <b>Team strength.</b> Every team has a rating that climbs with good wins
                  and drops with bad losses. The gap between two ratings sets the baseline
                  odds.
                </p>
              </li>

              <li className="howto-step">
                <span className="howto-num mono">2</span>
                <p className="howto-p">
                  <b>Who's playing.</b> Then it adjusts for tonight's lineup — a star out, a
                  backup goalie or QB, a weaker starting pitcher all nudge the number
                  (<span className="howto-dir is-hurts">hurts</span> or
                  <span className="howto-dir is-helps">helps</span>).
                </p>
              </li>

              <li className="howto-step">
                <span className="howto-num mono">3</span>
                <p className="howto-p">
                  <b>The pick.</b> The result is each team's win chance — that's the
                  confidence. Open any game's <b>Why this pick?</b> to see what moved it.
                </p>
              </li>
            </ol>
          </div>
        </div>,
        document.body,
      )}
    </>
  )
}
