"""
Starting-pitcher QUALITY model for the MLB lineup-aware predictor.

The pitcher analog of the NFL QB model (sports/nfl/qb_value.py) — and distinct
from the FAILED SP-rotation signal. It does NOT predict which pitcher starts: it
takes the KNOWN starter for a game and shifts that team's effective rating by

    adj = SCALE * (quality(starter) - quality(team's trailing-average starter))

where `quality` is an as-of trailing mean of a FIP-style skill metric over a
pitcher's PRIOR starts only (league-average fallback until MIN_PRIOR starts) — so
there is no outcome leakage. ~0 when a typical starter goes; positive when an ace
starts, negative on a bullpen/spot-start day. The team baseline is the team's own
trailing-average starter quality (what the team Elo rating already bakes in), so
the signal is the surprise relative to that, not the pitcher's absolute level.

Metric — FIP-lite = -(3*BB - 2*K)/IP (fielding-independent, no HR available in
the start log; negated so higher = better). FIP beat ERA decisively in the gate:
ERA is too noisy/defense-driven, while strikeouts and walks are what a pitcher
controls. This is also sabermetric consensus (FIP > ERA for pitcher skill).

Validated to beat team-only Elo walk-forward (MLB pitcher-quality gate, held-out
2024 AND 2025 independently, SCALE~20): AUC/logloss/brier all improve each season
at scales 10-30, accuracy at the low end; plateau ~20. Modest (MLB is
high-variance and the starter throws ~5-6 of 9 innings) but robust. The gate
harness builds its deltas from `historical_deltas` here, so this module is what
was validated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Elo points per unit of FIP-lite quality delta. Center of the walk-forward
# plateau (~10-30). SCALE*mean|delta| works out to a low-teens Elo swing on a
# typical start and larger for an ace-vs-spot-start mismatch.
SCALE = 20.0
MIN_PRIOR = 3                 # prior starts before a pitcher's own trailing mean is trusted
SHRINK_K = 5                  # small-sample regression toward league: weight = n/(n+K)
_MIN_IP = 0.334               # floor IP so an opener yanked in the 1st can't blow up the rate

_NEED = ["Date", "Season", "Team", "Pitcher", "IP", "ER", "K", "BB"]
_OUT_COLS = ["Date", "Season", "Team", "Pitcher", "quality", "team_quality", "delta"]


def _fip_lite(bb: pd.Series, k: pd.Series, ip: pd.Series) -> pd.Series:
    """FIP-lite goodness (higher = better), HR-less FIP numerator per inning,
    negated. The additive constant is irrelevant — `delta` subtracts the team
    trailing mean, which cancels it."""
    return -((3.0 * bb - 2.0 * k) / ip)


def as_of_quality(sp: pd.DataFrame) -> pd.DataFrame:
    """Enrich raw start rows (Date, Season, Team, Pitcher, IP, ER, K, BB) with,
    per start:
      quality      — as-of trailing-mean FIP-lite (prior starts only, league-avg
                     until MIN_PRIOR starts); no outcome leakage.
      team_quality — the team's as-of trailing-mean starter quality (prior starts
                     only), i.e. the typical starter the Elo rating already baked in.
      delta        — quality - team_quality (==0 for a typical start, >0 for an
                     ace, <0 for a spot start).
    Rows returned sorted by Date. Safe on an empty / malformed frame."""
    if sp.empty or any(c not in sp.columns for c in _NEED):
        return pd.DataFrame(columns=_OUT_COLS)
    sp = sp.copy()
    sp["Date"] = pd.to_datetime(sp["Date"])
    sp["IP"] = pd.to_numeric(sp["IP"], errors="coerce").clip(lower=_MIN_IP)
    for c in ("ER", "K", "BB"):
        sp[c] = pd.to_numeric(sp[c], errors="coerce")
    sp = sp.dropna(subset=["Pitcher", "IP", "K", "BB"])
    if sp.empty:
        return pd.DataFrame(columns=_OUT_COLS)
    sp["g"] = _fip_lite(sp["BB"], sp["K"], sp["IP"])
    league = float(sp["g"].mean())

    # pitcher as-of quality: trailing mean of PRIOR starts only, regressed toward
    # league by the as-of prior-start count (so a 4-start sample can't rank at the
    # extremes — the same small-sample fix the hitter/goalie models use).
    sp = sp.sort_values(["Pitcher", "Date"])
    gp = sp.groupby("Pitcher")["g"]
    prior_mean = gp.transform(lambda s: s.shift().expanding().mean())
    prior_n = gp.cumcount()
    raw = np.where(prior_n >= MIN_PRIOR, prior_mean, league)
    raw = pd.Series(raw, index=sp.index).fillna(league)
    w = prior_n / (prior_n + SHRINK_K)
    sp["quality"] = league + (raw - league) * w

    # team baseline: trailing mean of the team's PRIOR starts' quality
    sp = sp.sort_values(["Team", "Date"])
    tb = sp.groupby("Team")["quality"].transform(lambda s: s.shift().expanding().mean())
    sp["team_quality"] = tb.fillna(league)

    sp["delta"] = sp["quality"] - sp["team_quality"]
    return sp.sort_values("Date")[_OUT_COLS]


def historical_deltas(sp: pd.DataFrame) -> dict[tuple[pd.Timestamp, str], float]:
    """{(Date, Team): delta} for every historical start — the as-of starter
    delta used by the walk-forward gate and offline evaluation."""
    q = as_of_quality(sp)
    return {(d, t): dl for d, t, dl in zip(q["Date"], q["Team"], q["delta"])}


def pitcher_quality_table(sp: pd.DataFrame) -> pd.DataFrame:
    """Per-pitcher AS-OF-LATEST quality + team, plus the team baseline — the small
    table the live provider and the value-template refresh read. Columns:
    Pitcher, Team, GP, Quality, Team_Quality (last-known team/baseline per pitcher)."""
    q = as_of_quality(sp)
    if q.empty:
        return pd.DataFrame(columns=["Pitcher", "Team", "GP", "Quality", "Team_Quality"])
    q = q.sort_values("Date")
    out = (q.groupby("Pitcher")
           .agg(Team=("Team", lambda s: s.iloc[-1]),
                GP=("Pitcher", "size"),
                Quality=("quality", lambda s: s.iloc[-1]),
                Team_Quality=("team_quality", lambda s: s.iloc[-1]))
           .reset_index())
    return out[["Pitcher", "Team", "GP", "Quality", "Team_Quality"]]


def team_profiles(sp: pd.DataFrame, season: int | None = None) -> dict[str, dict]:
    """Per team for `season` (default: latest present): the as-of team baseline
    quality and each known pitcher's latest as-of quality. Used by the live
    provider to value whichever pitcher is the probable starter today.

    Returns {team: {baseline, pitchers: {name: quality}}}."""
    q = as_of_quality(sp)
    if q.empty:
        return {}
    if season is None:
        season = int(q["Season"].max())
    q = q[q["Season"] == season]
    out: dict[str, dict] = {}
    for team, g in q.groupby("Team"):
        g = g.sort_values("Date")
        pitchers = (g.groupby("Pitcher")["quality"].last().to_dict())
        out[team] = {"baseline": float(g.iloc[-1]["team_quality"]), "pitchers": pitchers}
    return out


def starter_delta(profile: dict, starter: str | None) -> float:
    """Elo-ready quality delta for a team given its probable starter.

    profile — one team's team_profiles() entry.
    starter — the probable starting pitcher's name, or None (unknown → 0, fall
              back to team-only Elo).

    An unknown-to-us starter (no prior quality) returns 0 rather than guessing a
    replacement level — MLB spot-starters are too varied to assume. Returns the
    raw quality delta; delta_to_elo() applies SCALE."""
    if not profile or not starter:
        return 0.0
    q = profile.get("pitchers", {}).get(starter)
    if q is None:
        return 0.0
    return float(q) - float(profile["baseline"])


def delta_to_elo(delta: float) -> float:
    """Quality delta -> Elo points (the walk-forward-chosen SCALE)."""
    return SCALE * float(delta)
