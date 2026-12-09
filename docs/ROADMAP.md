# Roadmap — Line Lab

The product direction and the order of work. Line Lab is becoming a true,
paywalled product built around a **lineup-aware match predictor** — not an edge
screener. This supersedes the earlier "the edge is the product" framing; see
`docs/PRODUCT.md` for the current positioning and `docs/MODELING.md` for how the
models work.

The sequence is deliberate: a polished moneyline match-predictor site first, then
a subscription paywall on top of it, then player props. Each phase stands on the
one before it.

---

## Phase 1 — The moneyline match-predictor product

Make the lineup-aware match predictor the headline, across all four sports, with a
transparent "why" a casual user can follow.

- [x] **Add NBA + NFL** — all four sports (NHL, MLB, NFL, NBA) have Elo
  predictors sharing one sport-generic structure.
- [x] **Lineup-delta on Elo** — the core mechanism. The Elo baseline rates team
  form; a validated lineup adjustment handles who's actually playing, via the
  shared `home_adj`/`away_adj` hook in `backend/elo.py`. Shipped and gated per
  sport: NFL starting QB, NHL skaters/goalies, NBA key injuries, MLB starting
  pitcher. Signals that don't beat team-only Elo are disabled, not shown (MLB
  hitter availability is currently off). See `docs/MODELING.md` and the
  per-sport `lineup.py` / value models.
- [x] **Live lineup feeds** — ESPN injuries (NHL/NBA/NFL) and MLB StatsAPI
  probable pitchers, fetched per process (current-only; today/upcoming games).
- [x] **Explain API** — `GET /explain?sport&date` serves a per-game breakdown:
  form-only vs. with-lineup win chance, the itemized players who moved the number
  (helps/hurts + how material), and a casual summary. Shared formatter
  `backend/sports/explain.py`; each predictor has `explain_date()`.
- [x] **Reframe the site** — the match predictor is the headline; the Edges view
  is demoted to a secondary "odds" layer. Each game has a **"Why this pick?"**
  card (hover/tap) showing the lineup story in plain language.
- [x] **Docs** — PRODUCT.md rewritten to the match-predictor framing; this
  roadmap added.

Phase 1 is essentially complete. Remaining polish is incremental (impact-tier
tuning for the "why" chips, broader live verification per sport).

---

## Phase 2 — Subscription paywall

Turn the site into a real product: a few free games per slate, the rest unlocked
by a subscription. This is a genuine SaaS phase, not a bolt-on.

- [ ] User accounts + auth.
- [ ] Billing — Stripe Checkout (handles PCI); subscription records in MongoDB.
- [ ] Server-side gating — free vs. locked games enforced in the API, not just
  hidden in the UI. Design the free/paid boundary so the match-predictor board
  and the `/explain` detail gate cleanly.
- [ ] Locked-state UI — a clear, honest upsell, not a dark pattern.

Not started. The Phase-1 API should be shaped with this gating in mind.

---

## Phase 3 — Player props

Only after a fully-fledged moneyline site is live. Leans on the per-player value
models already built for the lineup signals.

- [ ] Prop markets per sport (the "Player Props — Soon" affordance already exists).
- [ ] Prop-level predictions + their own "why".

Parked until Phases 1–2 are done.

---

## Non-goals / parked

- **Edge as the headline.** Deliberately demoted. The market-vs-model edge stays
  available as a secondary view, but probability-calibration / edge-backtest /
  P&L work serves the old edge-first thesis and is not a near-term priority.
- **Fabricated social proof.** No testimonials, user counts, or performance
  guarantees — the honest-by-construction voice is a brand commitment.
