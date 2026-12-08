"""
QB lineup-value model for the NFL lineup-aware predictor.

Turns historical starting-QB passer ratings into a predict-time Elo-point
adjustment: when a team starts someone other than its usual QB, shift that
team's effective rating by

    adj = SCALE * (quality(starter) - quality(primary_starter))

where `quality` is an as-of trailing-mean passer rating over a QB's PRIOR starts
only (league-average fallback until MIN_PRIOR starts) — so there is no outcome
leakage. ~0 when the usual starter plays; negative when a weaker backup starts.

The adjustment feeds elo.py's prob_home(home_adj/away_adj) hook, which moves the
PREDICTION only, never the rating update — team ratings stay team-only.

Validated to beat team-only Elo walk-forward (NFL QB signal gate, held-out
2024+2025, SCALE=4.0): acc 0.658->0.668, AUC 0.714->0.722, logloss 0.623->0.616,
and both held-out seasons improve independently. The gate harness imports
`as_of_quality` from here, so this module is exactly what was validated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Elo points per passer-rating point. Center of the walk-forward plateau (3-6);
# a full backup (~ -20 RTG vs the starter) => ~ -80 Elo, a sane QB swing.
SCALE = 4.0
MIN_PRIOR = 3                 # prior starts before a QB's own trailing RTG is trusted
LEAGUE_AVG_RTG = 91.6         # NFL passer-rating mean (2021-2025); fallback quality
# Conservative quality for an unknown fill-in when the usual starter is OUT and we
# can't name the backup. Below average but not a disaster — NOT walk-forward tuned
# (the unknown-backup case can't be; the gate measured known historical starters).
REPLACEMENT_RTG = LEAGUE_AVG_RTG - 15.0


def as_of_quality(qb: pd.DataFrame) -> pd.DataFrame:
    """Enrich raw QB-start rows (Date, Season, Team, QB, RTG) with, per start:
      quality      — as-of trailing-mean RTG (prior starts only, league-avg until
                     MIN_PRIOR starts); no outcome leakage.
      is_primary   — QB is the team-season's most-frequent starter (roster identity).
      prim_quality — the team-season primary's as-of quality, carried forward.
      delta_rtg    — quality - prim_quality (==0 for a usual start, <0 for a weaker
                     backup, >0 for an upgrade).
    Rows are returned sorted by Date. Safe on an empty / malformed frame."""
    cols = ["Date", "Season", "Team", "QB", "RTG"]
    if qb.empty or any(c not in qb.columns for c in cols):
        return pd.DataFrame(columns=[*cols, "quality", "is_primary",
                                     "prim_quality", "delta_rtg"])
    qb = qb.copy()
    qb["Date"] = pd.to_datetime(qb["Date"])
    qb["RTG"] = pd.to_numeric(qb["RTG"], errors="coerce")
    qb = qb.dropna(subset=["QB", "RTG"]).sort_values(["QB", "Date"])

    grp = qb.groupby("QB")["RTG"]
    prior_mean = grp.transform(lambda s: s.shift().expanding().mean())
    prior_n = grp.cumcount()
    qb["quality"] = np.where(prior_n >= MIN_PRIOR, prior_mean, LEAGUE_AVG_RTG)
    qb["quality"] = qb["quality"].fillna(LEAGUE_AVG_RTG)

    primary = (qb.groupby(["Season", "Team", "QB"]).size()
               .reset_index(name="n").sort_values("n")
               .drop_duplicates(["Season", "Team"], keep="last")
               .set_index(["Season", "Team"])["QB"].to_dict())
    qb["is_primary"] = [primary.get((s, t)) == q
                        for s, t, q in zip(qb["Season"], qb["Team"], qb["QB"])]

    qb = qb.sort_values("Date")
    prim_raw = np.where(qb["is_primary"], qb["quality"], np.nan)
    qb["prim_quality"] = (pd.Series(prim_raw, index=qb.index)
                          .groupby([qb["Season"], qb["Team"]]).ffill()
                          .fillna(LEAGUE_AVG_RTG))
    qb["delta_rtg"] = qb["quality"] - qb["prim_quality"]
    return qb


def historical_deltas(qb: pd.DataFrame) -> dict[tuple[pd.Timestamp, str], float]:
    """{(Date, Team): delta_rtg} for every historical start — the as-of starter
    delta used by the walk-forward signal test and offline evaluation."""
    q = as_of_quality(qb)
    return {(d, t): dl for d, t, dl in zip(q["Date"], q["Team"], q["delta_rtg"])}


def team_profiles(qb: pd.DataFrame, season: int | None = None) -> dict[str, dict]:
    """Per team for `season` (default: latest present): the primary starter name
    and as-of quality, plus the most recent actual starter name/quality. Used by
    the live provider to value an injury-driven QB change.

    Returns {team: {primary, primary_quality, last_starter, last_quality}}."""
    q = as_of_quality(qb)
    if q.empty:
        return {}
    if season is None:
        season = int(q["Season"].max())
    q = q[q["Season"] == season]
    out: dict[str, dict] = {}
    for team, g in q.groupby("Team"):
        g = g.sort_values("Date")
        prim = g[g["is_primary"]]
        last = g.iloc[-1]
        out[team] = {
            "primary": (prim.iloc[-1]["QB"] if not prim.empty else last["QB"]),
            "primary_quality": float(prim.iloc[-1]["prim_quality"] if not prim.empty
                                     else last["quality"]),
            "last_starter": last["QB"],
            "last_quality": float(last["quality"]),
        }
    return out


def starter_delta_rtg(profile: dict, expected_starter: str | None,
                      out: bool = False, play_prob: float = 1.0) -> float:
    """RTG delta for a team given who is expected to start.

    profile          — one team's team_profiles() entry.
    expected_starter — named backup expected to start (quality from recent starts
                       if known), or None.
    out              — True when the primary starter is ruled OUT/IR.
    play_prob        — probability the primary actually plays (Questionable ~0.5);
                       the deduction is weighted by (1 - play_prob) so a doubtful
                       starter counts partially, a healthy one not at all.

    Returns 0.0 when the usual starter is expected to play."""
    if not profile:
        return 0.0
    prim_q = profile["primary_quality"]
    # quality of whoever replaces the starter
    if expected_starter and expected_starter == profile.get("last_starter") \
            and expected_starter != profile.get("primary"):
        backup_q = profile["last_quality"]           # a known recent backup
    else:
        backup_q = REPLACEMENT_RTG                    # unknown fill-in
    full_delta = backup_q - prim_q                    # negative for a downgrade
    if out:
        return full_delta
    # Questionable: weight by how likely the starter is to miss
    return full_delta * max(0.0, min(1.0, 1.0 - play_prob))


def delta_to_elo(delta_rtg: float) -> float:
    """RTG delta -> Elo points (the walk-forward-chosen SCALE)."""
    return SCALE * float(delta_rtg)
