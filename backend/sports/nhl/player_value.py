"""
NHL per-player Elo-value model (box-score derived) — skaters AND goalies.

Turns per-game box scores into each player's value in Elo points — "how much the
team's rating drops if he's out and a replacement takes his place" (replacement =
0 Elo). Used by the injury/availability adjustment (sports/nhl/lineup.py).

Skaters: a simplified game score (goals/assists/shots/blocks/hits) per minute →
value above replacement × minutes → Elo. Goalies get a value the SAME way, from
goals-saved-above-replacement (save% vs a replacement-level baseline × shot
volume) — this is a goalie's AVAILABILITY value (an injured #1 forced to a
call-up), NOT the failed rotation signal. Both map to Elo via Elo-per-goal (team
rating deviation vs scoring margin, self-consistent with the NHL Elo model).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import elo

SKATER_MIN_GP, SKATER_MIN_TOI = 20, 10.0     # "rotation skater" qualifier
GOALIE_MIN_GP = 15                           # starts before a goalie's save% is trusted
SHRINK_K = 10                                # small-sample regression: Elo *= GP/(GP+K)
ELO_PER_GOAL_FALLBACK = 89.0


def _elo_per_goal(results_df: pd.DataFrame) -> float:
    if results_df.empty or "margin" not in results_df.columns:
        return ELO_PER_GOAL_FALLBACK
    ratings = elo.Elo.for_sport("nhl").fit(results_df).rating
    rows = []
    for h, a, m in zip(results_df["home"], results_df["away"], results_df["margin"]):
        if pd.notna(m):
            rows.append((h, m)); rows.append((a, -m))
    tm = pd.DataFrame(rows, columns=["Team", "m"]).groupby("Team")["m"].mean()
    cal = pd.DataFrame([(ratings[t] - 1500.0, tm.get(t)) for t in ratings if t in tm.index],
                       columns=["dev", "margin"]).dropna()
    if len(cal) < 5:
        return ELO_PER_GOAL_FALLBACK
    return float(np.polyfit(cal["margin"], cal["dev"], 1)[0])


def _skater_values(box: pd.DataFrame, epp: float) -> pd.DataFrame:
    need = {"Player", "Team", "TOI", "G", "A", "SOG", "BLK", "HIT", "PM", "Date"}
    if box.empty or not need.issubset(box.columns):
        return pd.DataFrame(columns=["Player", "Team", "GP", "Elo", "Pos", "last"])
    box = box.copy()
    box["GS"] = (0.75 * box["G"] + 0.55 * box["A"] + 0.075 * box["SOG"]
                 + 0.05 * box["BLK"] + 0.05 * box["HIT"])
    agg = (box.groupby(["Player", "Team"])
           .agg(GP=("GS", "size"), TOI=("TOI", "sum"), GS=("GS", "sum"),
                PM=("PM", "sum"), TOIpg=("TOI", "mean"), last=("Date", "max")).reset_index())
    agg["PMpg"] = agg["PM"] / agg["GP"]
    agg["rate"] = agg["GS"] / agg["TOI"].clip(lower=1)
    rot = agg[(agg["GP"] >= SKATER_MIN_GP) & (agg["TOIpg"] >= SKATER_MIN_TOI)]
    if len(rot) < 10:
        return pd.DataFrame(columns=["Player", "Team", "GP", "Elo", "Pos", "last"])
    repl = rot["rate"].quantile(0.15)
    agg["val"] = (agg["rate"] - repl) * agg["TOIpg"]
    rot = agg[(agg["GP"] >= SKATER_MIN_GP) & (agg["TOIpg"] >= SKATER_MIN_TOI)]  # re-slice: val exists now
    ppv = float(np.polyfit(rot["val"], rot["PMpg"], 1)[0])
    agg["Elo"] = agg["val"] * ppv * epp * (agg["GP"] / (agg["GP"] + SHRINK_K))  # small-sample shrink
    agg["Pos"] = "S"
    return agg[["Player", "Team", "GP", "Elo", "Pos", "last"]]


def _goalie_values(gl: pd.DataFrame, epp: float) -> pd.DataFrame:
    need = {"Goalie", "Team", "SA", "SV", "Date"}
    if gl.empty or not need.issubset(gl.columns):
        return pd.DataFrame(columns=["Player", "Team", "GP", "Elo", "Pos", "last"])
    gg = (gl.groupby(["Goalie", "Team"])
          .agg(GP=("SA", "size"), SA=("SA", "sum"), SV=("SV", "sum"),
               last=("Date", "max")).reset_index())
    gg["svpct"] = gg["SV"] / gg["SA"].clip(lower=1)
    gg["shots_pg"] = gg["SA"] / gg["GP"].clip(lower=1)
    trusted = gg[gg["GP"] >= GOALIE_MIN_GP]
    if trusted.empty:
        return pd.DataFrame(columns=["Player", "Team", "GP", "Elo", "Pos", "last"])
    grepl = trusted["svpct"].quantile(0.15)
    gg["gsax_pg"] = (gg["svpct"] - grepl) * gg["shots_pg"]      # goals saved/gm vs replacement
    gg["Elo"] = gg["gsax_pg"] * epp
    # a goalie with too few starts is an unproven call-up → treat as replacement
    # level (0), not a small-sample hero. Only trusted starters carry a value.
    gg = gg[gg["GP"] >= GOALIE_MIN_GP]
    gg = gg.rename(columns={"Goalie": "Player"})
    gg["Pos"] = "G"
    return gg[["Player", "Team", "GP", "Elo", "Pos", "last"]]


def player_values(skater_box: pd.DataFrame, goalie_starts: pd.DataFrame,
                  results_df: pd.DataFrame) -> pd.DataFrame:
    """Per-player Elo value (skaters + goalies). Columns Player, Team, GP, Elo, Pos.
    Safe (empty frame) on missing/short input."""
    epp = _elo_per_goal(results_df)
    both = pd.concat([_skater_values(skater_box, epp), _goalie_values(goalie_starts, epp)],
                     ignore_index=True)
    if both.empty:
        return pd.DataFrame(columns=["Player", "Team", "GP", "Elo", "Pos"])
    both["last"] = pd.to_datetime(both["last"], errors="coerce")
    both = both.sort_values("last")
    tot = (both.assign(wElo=both["Elo"] * both["GP"])
           .groupby("Player")
           .agg(GP=("GP", "sum"), wElo=("wElo", "sum"),
                Team=("Team", lambda s: s.iloc[-1]),
                Pos=("Pos", lambda s: s.iloc[-1])).reset_index())
    tot["Elo"] = tot["wElo"] / tot["GP"].clip(lower=1)
    return tot[["Player", "Team", "GP", "Elo", "Pos"]]


def value_map(skater_box: pd.DataFrame, goalie_starts: pd.DataFrame,
              results_df: pd.DataFrame) -> dict[str, float]:
    """{casefolded player name: Elo value} for quick injury lookup."""
    pv = player_values(skater_box, goalie_starts, results_df)
    return {str(n).casefold(): float(e) for n, e in zip(pv["Player"], pv["Elo"])}
