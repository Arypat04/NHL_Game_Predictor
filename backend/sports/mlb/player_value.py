"""
MLB per-player Elo-value model (box-score derived) — position players.

Turns per-game batting lines into each hitter's value in Elo points — "how much
the team's rating drops if he's out and a replacement bat takes his plate
appearances" (replacement = 0 Elo). Used by the injury/availability adjustment
(sports/mlb/lineup.py).

Method: wOBA (linear-weights on-base value) → wRAA (runs above average) →
runs-above-replacement → per-game run value → Elo via Elo-per-run (team rating
deviation vs run differential, self-consistent with the MLB Elo model). Starting
pitchers are NOT modelled here — the SP rotation signal failed its gate, so MLB
availability is position-player only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import elo

ELO_PER_RUN_FALLBACK = 48.0
SHRINK_K = 15                 # small-sample regression: Elo *= GP/(GP+K)
# wOBA linear weights (2023-ish) and scale/league constants.
_W = {"BB": 0.69, "HBP": 0.72, "1B": 0.89, "2B": 1.27, "3B": 1.62, "HR": 2.10}
LEAGUE_WOBA, WOBA_SCALE, REPL_RUNS_PER_600 = 0.315, 1.24, 20.0


def _elo_per_run(results_df: pd.DataFrame) -> float:
    if results_df.empty or "margin" not in results_df.columns:
        return ELO_PER_RUN_FALLBACK
    ratings = elo.Elo.for_sport("mlb").fit(results_df).rating
    rows = []
    for h, a, m in zip(results_df["home"], results_df["away"], results_df["margin"]):
        if pd.notna(m):
            rows.append((h, m)); rows.append((a, -m))
    tm = pd.DataFrame(rows, columns=["Team", "m"]).groupby("Team")["m"].mean()
    cal = pd.DataFrame([(ratings[t] - 1500.0, tm.get(t)) for t in ratings if t in tm.index],
                       columns=["dev", "margin"]).dropna()
    if len(cal) < 5:
        return ELO_PER_RUN_FALLBACK
    return float(np.polyfit(cal["margin"], cal["dev"], 1)[0])


def player_values(box_df: pd.DataFrame, results_df: pd.DataFrame) -> pd.DataFrame:
    """Per-hitter Elo value. Columns Player, Team, GP, Elo. Safe (empty) on
    missing/short input."""
    need = {"Player", "Team", "PA", "H", "2B", "3B", "HR", "BB", "HBP", "Date"}
    if box_df.empty or not need.issubset(box_df.columns):
        return pd.DataFrame(columns=["Player", "Team", "GP", "Elo"])
    box = box_df.copy()
    box["1B"] = box["H"] - box["2B"] - box["3B"] - box["HR"]
    agg = (box.groupby(["Player", "Team"])
           .agg(GP=("PA", "size"), PA=("PA", "sum"), BB=("BB", "sum"), HBP=("HBP", "sum"),
                S1=("1B", "sum"), D=("2B", "sum"), T=("3B", "sum"), HR=("HR", "sum"),
                last=("Date", "max")).reset_index())
    woba_num = (_W["BB"] * agg["BB"] + _W["HBP"] * agg["HBP"] + _W["1B"] * agg["S1"]
                + _W["2B"] * agg["D"] + _W["3B"] * agg["T"] + _W["HR"] * agg["HR"])
    agg["wOBA"] = woba_num / agg["PA"].clip(lower=1)
    wraa = ((agg["wOBA"] - LEAGUE_WOBA) / WOBA_SCALE) * agg["PA"]
    rar = wraa + (agg["PA"] / 600.0) * REPL_RUNS_PER_600       # runs above replacement
    agg["Elo"] = ((rar / agg["GP"].clip(lower=1)) * _elo_per_run(results_df)
                  * (agg["GP"] / (agg["GP"] + SHRINK_K)))      # small-sample shrink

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
