import ProbScale from "./ProbScale"
import WhyPopover from "./WhyPopover"
import { byTime, splitTime, fmtPct } from "./format"
import { ReadingSkeleton, surfaceStateFor } from "./States"

/* The match predictor: each game once, led by the model's win probability, the
   pick, and confidence. No odds, market, or edge — that lives in the Edges view.
   Each game carries a "why" affordance that opens the lineup breakdown. */
function sorter(mode) {
  if (mode === "time") return byTime
  return (a, b) => b.Confidence - a.Confidence   // confidence (default)
}

function PredictionsTable({ board, loading, error, rawCount = 0, threshold, onClear, mode = "confidence", onRetry,
                            explainMap = {}, explainState = "idle", onNeedExplain }) {
  if (loading) return <ReadingSkeleton />

  const items = board || []
  const state = surfaceStateFor(error, {
    empty: rawCount === 0,
    filtered: rawCount > 0 && items.length === 0
      ? { hiddenCount: rawCount, threshold, onClear, noun: "games" }
      : undefined,
    onRetry,
  })
  if (state) return state

  const rows = [...items].sort(sorter(mode))

  return (
    <div className="readings">
      {rows.map((g, i) => {
        const { t, ap } = splitTime(g.Time)
        const pickHome = g.Predicted_Winner === g.Home
        const pickCode = pickHome ? g.Home : g.Away

        return (
          <div className="reading" key={i}>
            <div className="r-time">{t}<span className="r-ampm"> {ap}</span></div>

            <div className="r-match">
              <div className={`r-team ${!pickHome ? "is-pick" : ""}`}>
                <span className="r-code mono">{g.Away}</span>
                {!pickHome && <span className="r-pickflag">PICK</span>}
              </div>
              <div className={`r-team ${pickHome ? "is-pick" : ""}`}>
                <span className="r-at">@</span>
                <span className="r-code mono">{g.Home}</span>
                {pickHome && <span className="r-pickflag">PICK</span>}
              </div>
              <WhyPopover
                game={g}
                explain={explainMap[`${g.Away}@${g.Home}`]}
                state={explainState}
                onOpen={onNeedExplain}
              />
            </div>

            <div className="r-scale">
              <ProbScale
                modelHome={g.Home_Win_Prob}
                marketHome={null}
                homeCode={g.Home}
                awayCode={g.Away}
              />
            </div>

            <div className="r-read">
              <div className="r-metric mono">{fmtPct(g.Confidence)}</div>
              <div className="r-sub"><span className="r-betk">pick</span><b className="mono">{pickCode}</b> confidence</div>
            </div>
          </div>
        )
      })}
    </div>
  )
}

export default PredictionsTable
