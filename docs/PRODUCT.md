# Product

<!-- impeccable:product-schema 1 -->

<!-- Rewritten Dec 2026 for the product pivot: the lineup-aware MATCH PREDICTOR
is now the headline; the market "edge" is demoted to a secondary odds layer; a
subscription paywall and (later) player props are the roadmap. Supersedes the
earlier "the edge is the product" framing. Every fact below is confirmed from
the code/behavior — flag anything that has changed. -->

## Platform

web

## Users

Sports fans deciding who to back tonight — from the line-shopping regular who
already reads box scores to the more casual bettor who just wants a pick they can
trust and understand. They arrive with a question ("who wins this one, and why?")
and leave once they've scanned the slate. What earns their trust is a clear
prediction **plus a plain-language reason** — who's actually playing and how it
moved the number. Secondary: the owner/operator checking model health.

## Product Purpose

Line Lab predicts moneyline outcomes for NHL, MLB, NFL, and NBA games with a
model that accounts for **major lineup changes first and foremost** — a star
ruled out, a backup QB starting, a weak spot-starter on the mound — not just
long-run team strength. Success is a fan trusting the number enough to act on it:
a clear read on who the model favors, how confidently, and — in one tap — *why*.
A secondary Edges view compares the model to the bookmaker's line for users who
want the market angle.

## Positioning

Not a tout service and not a raw stats site. The mechanism a neighbor can't
truthfully copy: a transparent, leakage-safe matchup model — a sport-agnostic
Elo baseline (both teams' rolling form) plus **validated lineup-delta signals**
layered on top (NHL skaters/goalies, NBA key injuries, the NFL starting QB, the
MLB starting pitcher), each gated against team-only Elo so it only ships if it
genuinely helps. The product's unit of value is a **trustworthy, explainable
prediction** — the model shows its work, naming the players who moved the number
and the form-only vs. with-lineup win chance. The market "edge" (model prob −
implied prob) still exists as a secondary layer, but it is no longer the headline.

## Operating Context

Checked in short sessions, typically the day of or day before games, often on a
phone. The core loop: pick a sport, pick a date, scan the match predictor, open a
game's "why" to see the lineup story, and (for past dates) see how the model did.
Lineup detail is live for today/upcoming games only — the injury and
probable-starter feeds describe the present, so past dates show the model on form
alone. Odds for the secondary Edges view come from a free tier with a monthly
request cap, so edges can be temporarily unavailable — a real state the UI handles
gracefully, not an error. The season rolls over automatically; each sport has an
offseason where a date legitimately has no games. A subscription paywall (a few
free games per slate, the rest unlocked by subscribers) is the planned next phase
and is not built yet.

## Capabilities and Constraints

- Sports: NHL, MLB, NFL, and NBA are all live (the UI must not hardcode a sport
  count). Bet type: moneyline today; player props are planned (there is already a
  disabled "Player Props — Soon" affordance).
- Surfaces per sport/date: **Match Predictor** (the headline — model pick,
  home/away win %, confidence, and a per-game "Why this pick?" card), **Edges**
  (secondary odds layer: model vs. market, the value column), **Results** (past
  dates: predicted vs. actual, correct/incorrect), and a **status bar** (season
  accuracy, total predictions, last refreshed, odds-API health).
- The "why" card (served by `GET /explain`) shows the **form-only vs.
  with-lineup** win chance, the named players who moved it (with a plain
  helps/hurts and how material), and a one-line casual summary. It is lazily
  loaded so the default board stays fast.
- A min-confidence filter (50–90%) trims the board.
- Backend is FastAPI + MongoDB; the free host spins down, so the app can return a
  503 "warming up" state the UI must show as transient, not broken.
- Numbers shown: probabilities and confidence as percentages; accuracy as a
  season figure (acknowledged in-house to be slightly optimistic vs. true unseen
  CV).

## Brand Commitments

- Name: **Line Lab** (current logo treatment sets "Line" + accented "Lab").
- Honest-by-construction voice: the product's credibility rests on not
  overclaiming. No fabricated guarantees, no "lock of the day" hype. Predictions,
  confidence, and lineup effects are shown as what they are — probabilities and
  model adjustments, not promises.
- Casual-legible: the "why" is written for a non-expert. User-facing copy avoids
  internal jargon ("Elo", "implied probability", "no-vig") in favor of plain
  language ("on form", "with today's lineup", "helps/hurts their chances").

## Evidence on Hand

- Real model output and live data via the backend API (predictions, explain,
  edges, results, status). No testimonials, user counts, or performance
  guarantees exist — future work must not fabricate them.
- Real season accuracy figures per sport (e.g. NHL ~58% in-app, MLB ~54%); these
  are genuine and must not be inflated, and no made-up figures may stand in for a
  sport whose number isn't on hand.
- Lineup signals are each validated against team-only Elo on held-out seasons
  before shipping; a signal that doesn't beat the baseline is disabled rather than
  shown (e.g. MLB hitter availability is currently off).

## Product Principles

- **The match predictor is the product.** The lineup-aware pick and its "why" are
  the reason to be here; the market edge is a secondary layer, never the headline.
- **Show your work.** A user can always see, in plain language, how the model
  reached its number — who's playing and how much it moved things. Transparency is
  the trust mechanism.
- **Confidence is a signal, shown honestly.** Make certainty legible (a 71% pick
  should look different from a 51% coin-flip) without dressing a probability up as
  a sure thing.
- **Scannable in one sitting.** A fan checks the slate fast; hierarchy and density
  serve the scan, on phone first. The "why" is one tap deep, not in the way.
- **Degrade with dignity.** Warming-up, no-games, no-lineup-news, and
  odds-quota-exhausted are normal states, designed for — not bugs to apologize for.
- **Built to grow.** All four sports share one structure; player props and a
  subscription paywall are coming, and the architecture anticipates them.

## Accessibility & Inclusion

No formal standard established yet. Practical requirement: the interface must stay
legible and usable on a phone, and must not encode win/loss, correct/incorrect, or
helps/hurts meaning in color alone (color-blind-safe) — the helps/hurts chips and
outcome marks carry a text label, not just a hue, since red/green signaling is the
obvious trap for this category.
