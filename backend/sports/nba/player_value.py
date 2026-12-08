"""
NBA per-player Elo-value model (box-score derived).

Turns per-player box scores into each player's value in Elo points — "how much the
team's rating drops if he's out and a replacement takes his minutes" (replacement =
0 Elo). Used by the injury/availability adjustment (sports/nba/lineup.py): a player
ruled out subtracts his Elo value via elo.py's home_adj/away_adj hook.

Method (validated in the cross-sport player-value breakdown):
  Game Score (Hollinger) per game  ->  production rate per minute
  value above replacement/gm       =  (rate - replacement_rate) * minutes
  Elo                              =  value * (points per value-unit) * (Elo per point)
where the two scale factors are calibrated from the data itself: points-per-value
from a regression of on-court +/- on box value, and Elo-per-point from team Elo-rating
deviations vs team scoring margin (self-consistent with the NBA Elo model).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import elo

MIN_GP, MIN_MPG = 20, 10.0        # "rotation player" qualifier for replacement/calibration


def game_score(d: pd.DataFrame) -> pd.Series:
    return (d["PTS"] + 0.4 * d["FGM"] - 0.7 * d["FGA"] - 0.4 * (d["FTA"] - d["FTM"])
            + 0.7 * d["OREB"] + 0.3 * d["DREB"] + d["STL"] + 0.7 * d["AST"]
            + 0.7 * d["BLK"] - 0.4 * d["PF"] - d["TO"])


def _elo_per_point(results_df: pd.DataFrame) -> float:
    """Elo rating points per point of game margin (team rating deviation vs team
    avg scoring margin). ~31 for the NBA. Falls back to 31 on thin data."""
    if results_df.empty or "margin" not in results_df.columns:
        return 31.0
    ratings = elo.Elo.for_sport("nba").fit(results_df).rating
    rows = []
    for h, a, m in zip(results_df["home"], results_df["away"], results_df["margin"]):
        if pd.notna(m):
            rows.append((h, m)); rows.append((a, -m))
    tm = pd.DataFrame(rows, columns=["Team", "m"]).groupby("Team")["m"].mean()
    cal = pd.DataFrame([(ratings[t] - 1500.0, tm.get(t)) for t in ratings if t in tm.index],
                       columns=["dev", "margin"]).dropna()
    if len(cal) < 5:
        return 31.0
    return float(np.polyfit(cal["margin"], cal["dev"], 1)[0])


def player_values(box_df: pd.DataFrame, results_df: pd.DataFrame) -> pd.DataFrame:
    """Per-player Elo value. Returns columns Player, Team (most-recent), GP, MPG, Elo.
    Safe (empty frame) on missing/short input."""
    need = {"Player", "Team", "MIN", "PTS", "FGM", "FGA", "FTM", "FTA",
            "OREB", "DREB", "STL", "AST", "BLK", "PF", "TO", "PM", "Date"}
    if box_df.empty or not need.issubset(box_df.columns):
        return pd.DataFrame(columns=["Player", "Team", "GP", "MPG", "Elo"])
    box = box_df.copy()
    box["GmSc"] = game_score(box)

    agg = (box.groupby(["Player", "Team"])
           .agg(GP=("GmSc", "size"), MIN=("MIN", "sum"), GmSc=("GmSc", "sum"),
                PM=("PM", "sum"), MPG=("MIN", "mean"),
                last=("Date", "max")).reset_index())
    agg["PM_pg"] = agg["PM"] / agg["GP"]
    agg["rate"] = agg["GmSc"] / agg["MIN"].clip(lower=1)
    rot = agg[(agg["GP"] >= MIN_GP) & (agg["MPG"] >= MIN_MPG)]
    if len(rot) < 10:
        return pd.DataFrame(columns=["Player", "Team", "GP", "MPG", "Elo"])
    repl = rot["rate"].quantile(0.15)
    agg["val_pg"] = (agg["rate"] - repl) * agg["MPG"]
    rot = agg[(agg["GP"] >= MIN_GP) & (agg["MPG"] >= MIN_MPG)]   # re-slice now that val_pg exists
    pts_per_val = float(np.polyfit(rot["val_pg"], rot["PM_pg"], 1)[0])
    agg["Elo"] = agg["val_pg"] * pts_per_val * _elo_per_point(results_df)

    # one row per player: most-recent team, minutes-weighted Elo across any teams
    agg = agg.sort_values("last")
    tot = (agg.assign(wElo=agg["Elo"] * agg["GP"])
           .groupby("Player")
           .agg(GP=("GP", "sum"), MPG=("MPG", "mean"), wElo=("wElo", "sum"),
                Team=("Team", lambda s: s.iloc[-1])).reset_index())
    tot["Elo"] = tot["wElo"] / tot["GP"].clip(lower=1)
    return tot[["Player", "Team", "GP", "MPG", "Elo"]]


def value_map(box_df: pd.DataFrame, results_df: pd.DataFrame) -> dict[str, float]:
    """{casefolded player name: Elo value} for quick injury lookup."""
    pv = player_values(box_df, results_df)
    return {str(n).casefold(): float(e) for n, e in zip(pv["Player"], pv["Elo"])}
