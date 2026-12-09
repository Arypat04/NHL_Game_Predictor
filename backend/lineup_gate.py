"""
Lineup-adjustment directional gate (dev screen, run by hand).

Question: does the injury/availability adjustment beat team-only Elo on held-out
games, for NHL / NBA / MLB? (NFL QB already passed its own strict gate.)

This is a DIRECTIONAL screen, not the strict as-of gate:
  * Absence is reconstructed from the box scores — a roster "regular" (played >=R
    of the team's last W box games, counted from PRIOR games only, so leak-free)
    who is MISSING from a given game's box is treated as OUT, and his value is
    subtracted (exactly how production subtracts an injured player's value).
  * Player VALUES come from the full-history value table (compute_value_table) —
    this has mild look-ahead in the magnitudes, so the screen is an OPTIMISTIC
    UPPER BOUND. Box-absence also conflates injury with rest/scratch/trade, a
    LARGER signal than production's injury-only poll. So: if the adjustment does
    not beat baseline even here, it is dead weight for that sport; if it does,
    a strict as-of gate is worth building.

NHL uses skaters only (goalie "didn't start" is rotation, not availability — a
known-failed signal, so it is excluded here).

    python lineup_gate.py            # nhl, nba, mlb
    python lineup_gate.py nhl
"""
from __future__ import annotations

import glob
import os
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

import elo
from paths import DATA_DIR

SCORE_COLS = {"nhl": ("GF", "GA"), "mlb": ("R", "RA"), "nba": ("PTS", "PTS_OPP"),
              "nfl": ("PF", "PA")}
BOX_GLOB = {
    "nhl": "nhl_skater_box_*.csv",
    "nba": "nba_player_box_*.csv",
    "mlb": "mlb_batter_box_*.csv",
    "nfl": "nfl_player_box_*.csv",       # skill players only (QB handled separately)
}
# regular = played >= R of the team's last W games (prior only). NFL plays weekly
# with small rosters in the box, so a shorter window.
WR = {"nhl": (10, 5), "nba": (10, 5), "mlb": (10, 5), "nfl": (6, 3)}


def _load_box(sport: str) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(DATA_DIR, BOX_GLOB[sport])))]
    box = pd.concat(frames, ignore_index=True)[["Date", "Season", "Team", "Player"]].copy()
    box["Date"] = pd.to_datetime(box["Date"])
    box["Season"] = box["Season"].apply(elo.normalize_season)
    return box


def _value_map(sport: str) -> dict[str, float]:
    mod = __import__(f"sports.{sport}.lineup", fromlist=["compute_value_table"])
    vt = mod.compute_value_table()
    return {str(p): float(e) for p, e in zip(vt["Player"], vt["Elo"]) if float(e) > 0}


def _team_adjustments(box: pd.DataFrame, value: dict[str, float], W: int, R: int) -> dict[tuple, float]:
    """(Team, Date) -> adjustment in Elo points (<=0). An expected regular absent
    from this game's box subtracts his value. Leak-free: 'regular' is decided from
    the team's PRIOR games only. A game whose box is implausibly thin (< half the
    team's median dressed count) is skipped (missing data, not injuries)."""
    adj: dict[tuple, float] = {}
    for team, g in box.groupby("Team"):
        appeared = g.groupby("Date")["Player"].apply(set)
        dates = list(appeared.index.sort_values())
        dressed = pd.Series([len(appeared[d]) for d in dates])
        floor = 0.5 * dressed.median()
        for i, d in enumerate(dates):
            if i < W:                                    # need prior history
                continue
            here = appeared[d]
            if len(here) < floor:                        # missing/partial box
                continue
            prior = dates[i - W:i]
            counts: dict[str, int] = {}
            for pd_ in prior:
                for p in appeared[pd_]:
                    counts[p] = counts.get(p, 0) + 1
            regulars = {p for p, c in counts.items() if c >= R}
            absent = [p for p in regulars if p not in here]
            total = sum(value.get(p, 0.0) for p in absent)
            if total > 0:
                adj[(team, d)] = -total
    return adj


def _metrics(d: pd.DataFrame, pcol: str) -> tuple[float, float, float, float]:
    y = d["home_win"]
    return (accuracy_score(y, (d[pcol] >= 0.5).astype(int)),
            roc_auc_score(y, d[pcol]), log_loss(y, d[pcol], labels=[0, 1]),
            brier_score_loss(y, d[pcol]))


def gate(sport: str) -> None:
    pred = __import__(f"sports.{sport}.predictor", fromlist=["_load_team_data"])
    team = pred._load_team_data()
    rf = elo.results_frame(team, score_cols=SCORE_COLS[sport], with_rest=True)
    rf["Season"] = rf["Season"].apply(elo.normalize_season)

    box = _load_box(sport)
    value = _value_map(sport)
    W, R = WR[sport]
    adj = _team_adjustments(box, value, W, R)

    rf["home_adj"] = [adj.get((h, d), 0.0) for h, d in zip(rf["home"], rf["Date"])]
    rf["away_adj"] = [adj.get((a, d), 0.0) for a, d in zip(rf["away"], rf["Date"])]

    base = elo.Elo.for_sport(sport).predictions(rf.drop(columns=["home_adj", "away_adj"]))
    adjd = elo.Elo.for_sport(sport).predictions(rf)              # uses home_adj/away_adj
    merged = base[["Date", "Season", "home_win", "p"]].rename(columns={"p": "p0"})
    merged["p1"] = adjd["p"].values
    merged["dadj"] = (rf["home_adj"].abs() + rf["away_adj"].abs()).values

    box_seasons = sorted(box["Season"].unique())
    test = merged[merged["Season"].isin(box_seasons)]
    touched = test[test["dadj"] > 0]

    print(f"\n===== {sport.upper()}  (box seasons {box_seasons}, value players={len(value)}) =====")
    print(f"  held-out games: {len(test)}   adjustment applied to: {len(touched)} "
          f"({100*len(touched)/max(len(test),1):.1f}%)")
    print(f"  mean |adj| on touched games: {touched['dadj'].mean():.1f} Elo pts" if len(touched) else "  (no games touched)")
    for label, d in [("ALL held-out", test), ("TOUCHED only", touched)]:
        if len(d) < 5 or d["home_win"].nunique() < 2:
            print(f"  {label}: n={len(d)} (too few / single-class, skipped)")
            continue
        a0, u0, l0, b0 = _metrics(d, "p0")
        a1, u1, l1, b1 = _metrics(d, "p1")
        print(f"  {label}  (n={len(d)})")
        print(f"    baseline : acc={a0:.4f} auc={u0:.4f} logloss={l0:.4f} brier={b0:.4f}")
        print(f"    adjusted : acc={a1:.4f} auc={u1:.4f} logloss={l1:.4f} brier={b1:.4f}")
        flag = lambda x, y, lower_better=False: ("✓" if (y < x if lower_better else y > x) else "✗" if y != x else "=")
        print(f"    delta    : acc {flag(a0,a1)}{a1-a0:+.4f}  auc {flag(u0,u1)}{u1-u0:+.4f}  "
              f"logloss {flag(l0,l1,True)}{l1-l0:+.4f}  brier {flag(b0,b1,True)}{b1-b0:+.4f}")


if __name__ == "__main__":
    for s in (sys.argv[1:] or ["nhl", "nba", "mlb"]):
        try:
            gate(s)
        except Exception as e:
            import traceback
            print(f"\n{s}: FAILED — {e}")
            traceback.print_exc()
