"""
NFL per-player Elo-value model (box-score derived) — non-QB skill positions.

Turns per-game offensive box scores into each skill player's value in Elo points
— "how much the team's rating drops if he's out and a replacement takes his
touches" (replacement = 0 Elo). Used by the injury/availability adjustment
(sports/nfl/lineup.py) for RB/WR/TE.

QUARTERBACKS ARE DELIBERATELY NOT VALUED HERE. The QB signal is the one that was
walk-forward validated (sports/nfl/qb_value.py), so the lineup provider values a
QB change through that model and excludes QB-position injuries from this general
path — a QB is therefore never deducted twice. Box scores can't see the offensive
line or defense, so non-QB NFL value is inherently rough (noted for calibration).

Method: a fantasy-style scoring composite per game → per-game value → Elo via a
composite→margin regression (team composite vs team scoring margin) × Elo-per-
point (team rating deviation vs margin, self-consistent with the NFL Elo model).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import elo

ELO_PER_POINT_FALLBACK = 18.0
MIN_GP = 4
_COMP_COLS = ["pass_yds", "pass_td", "pass_int", "rush_yds", "rush_td", "rec_yds", "rec_td"]


def _team_margins(results_df: pd.DataFrame) -> pd.Series:
    rows = []
    for h, a, m in zip(results_df["home"], results_df["away"], results_df["margin"]):
        if pd.notna(m):
            rows.append((h, m)); rows.append((a, -m))
    return pd.DataFrame(rows, columns=["Team", "m"]).groupby("Team")["m"].mean()


def _elo_per_point(results_df: pd.DataFrame) -> float:
    if results_df.empty or "margin" not in results_df.columns:
        return ELO_PER_POINT_FALLBACK
    ratings = elo.Elo.for_sport("nfl").fit(results_df).rating
    tm = _team_margins(results_df)
    cal = pd.DataFrame([(ratings[t] - 1500.0, tm.get(t)) for t in ratings if t in tm.index],
                       columns=["dev", "margin"]).dropna()
    if len(cal) < 5:
        return ELO_PER_POINT_FALLBACK
    return float(np.polyfit(cal["margin"], cal["dev"], 1)[0])


def player_values(box_df: pd.DataFrame, results_df: pd.DataFrame) -> pd.DataFrame:
    """Per-skill-player Elo value. Columns Player, Team, GP, Elo. Safe (empty) on
    missing/short input. QBs are included in the raw composite but the provider
    never looks them up (they route to qb_value)."""
    need = {"Player", "Team", "Date", *_COMP_COLS}
    if box_df.empty or not need.issubset(box_df.columns):
        return pd.DataFrame(columns=["Player", "Team", "GP", "Elo"])
    box = box_df.copy().fillna(0)
    box["comp"] = (0.04 * box["pass_yds"] + 4 * box["pass_td"] - 2 * box["pass_int"]
                   + 0.1 * box["rush_yds"] + 6 * box["rush_td"]
                   + 0.1 * box["rec_yds"] + 6 * box["rec_td"])
    agg = (box.groupby(["Player", "Team"])
           .agg(GP=("comp", "size"), comp=("comp", "sum"), last=("Date", "max")).reset_index())
    agg["val"] = agg["comp"] / agg["GP"].clip(lower=1)

    # calibrate per-game composite → margin via team offense, then → Elo
    tsum = agg.groupby("Team")["val"].sum()
    tm = _team_margins(results_df) if ("margin" in results_df.columns and not results_df.empty) else pd.Series(dtype=float)
    cal = pd.DataFrame([(tsum.get(t), tm.get(t)) for t in tsum.index if t in tm.index],
                       columns=["q", "m"]).dropna()
    ppv = float(np.polyfit(cal["q"], cal["m"], 1)[0]) if len(cal) >= 5 else 0.0
    agg["Elo"] = agg["val"] * ppv * _elo_per_point(results_df)

    agg = agg.sort_values("last")
    tot = (agg.assign(wElo=agg["Elo"] * agg["GP"])
           .groupby("Player")
           .agg(GP=("GP", "sum"), wElo=("wElo", "sum"),
                Team=("Team", lambda s: s.iloc[-1])).reset_index())
    tot["Elo"] = tot["wElo"] / tot["GP"].clip(lower=1)
    return tot[["Player", "Team", "GP", "Elo"]]


def value_map(box_df: pd.DataFrame, results_df: pd.DataFrame) -> dict[str, float]:
    """{casefolded player name: Elo value} for quick injury lookup."""
    pv = player_values(box_df, results_df)
    return {str(n).casefold(): float(e) for n, e in zip(pv["Player"], pv["Elo"])}
