"""
Strict as-of lineup gate — NHL & NBA scale tuning.

Upgrades the directional screen (lineup_gate.py) to remove value look-ahead:
player values are recomputed AS-OF, at weekly cadence, from box rows strictly
BEFORE each week (expanding window, exactly how the weekly refresh would have
seen them). Absence is still the leak-free box reconstruction (a regular missing
from a game's box = OUT). Then we SWEEP a scale multiplier on the summed Elo
deduction and report held-out metrics per scale, to locate the plateau (the NFL
QB gate did the same and landed on SCALE=4).

Test season = the latest box season (values for it come only from prior box).
NHL = skaters only (goalie rotation confound, as before).

    python strict_gate.py            # nhl, nba
    python strict_gate.py nba
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

import elo
from paths import DATA_DIR

SCORE_COLS = {"nhl": ("GF", "GA"), "nba": ("PTS", "PTS_OPP")}
BOX_GLOB = {"nhl": "nhl_skater_box_*.csv", "nba": "nba_player_box_*.csv"}
W, R = 10, 5
SCALES = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


def _load_box(sport: str) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(DATA_DIR, BOX_GLOB[sport])))]
    box = pd.concat(frames, ignore_index=True)[["Date", "Season", "Team", "Player"]].copy()
    box["Date"] = pd.to_datetime(box["Date"])
    box["Season"] = box["Season"].apply(elo.normalize_season)
    return box


def _asof_value_maps(sport: str, full_box: pd.DataFrame, results: pd.DataFrame,
                     week_starts: list[pd.Timestamp]) -> dict[pd.Timestamp, dict[str, float]]:
    """{week_start -> {player: Elo}} using only box/results strictly before the
    week start — the leak-free, weekly-cadence value table."""
    pv_mod = __import__(f"sports.{sport}.player_value", fromlist=["player_values"])
    # raw box WITH stats (not the trimmed 4-col frame) for the value model
    raw = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(DATA_DIR, BOX_GLOB[sport])))]
    raw = pd.concat(raw, ignore_index=True)
    raw["Date"] = pd.to_datetime(raw["Date"])
    maps: dict[pd.Timestamp, dict[str, float]] = {}
    for wk in week_starts:
        bx = raw[raw["Date"] < wk]
        rs = results[results["Date"] < wk]
        if bx.empty:
            maps[wk] = {}
            continue
        if sport == "nhl":
            vt = pv_mod.player_values(bx, pd.DataFrame(), rs)   # skaters only
        else:
            vt = pv_mod.player_values(bx, rs)
        maps[wk] = {str(p): float(e) for p, e in zip(vt["Player"], vt["Elo"]) if float(e) > 0}
    return maps


def _base_deductions(box: pd.DataFrame, asof: dict[pd.Timestamp, dict[str, float]],
                     week_starts: list[pd.Timestamp]) -> dict[tuple, float]:
    """(Team, Date) -> raw Elo deduction (<=0), leak-free absence × as-of value."""
    ws = pd.DatetimeIndex(sorted(week_starts))

    def value_asof(d: pd.Timestamp) -> dict[str, float]:
        i = ws.searchsorted(d, side="right") - 1
        return asof.get(ws[i], {}) if i >= 0 else {}

    adj: dict[tuple, float] = {}
    for team, g in box.groupby("Team"):
        appeared = g.groupby("Date")["Player"].apply(set)
        dates = list(appeared.index.sort_values())
        dressed = pd.Series([len(appeared[d]) for d in dates])
        floor = 0.5 * dressed.median()
        for i, d in enumerate(dates):
            if i < W:
                continue
            here = appeared[d]
            if len(here) < floor:
                continue
            counts: dict[str, int] = {}
            for pdt in dates[i - W:i]:
                for p in appeared[pdt]:
                    counts[p] = counts.get(p, 0) + 1
            regulars = {p for p, c in counts.items() if c >= R}
            val = value_asof(d)
            total = sum(val.get(p, 0.0) for p in regulars if p not in here)
            if total > 0:
                adj[(team, d)] = -total
    return adj


def _metrics(d: pd.DataFrame, pcol: str):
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
    # latest season present in BOTH the results frame and the box (the local
    # matches_current CSV can lag the box, so box.max() may have no rf games)
    common = set(rf["Season"].unique()) & set(box["Season"].unique())
    test_season = int(max(common))
    tdates = rf[rf["Season"] == test_season]["Date"]
    week_starts = list(pd.date_range(tdates.min() - pd.Timedelta(days=7),
                                     tdates.max() + pd.Timedelta(days=7), freq="7D"))

    asof = _asof_value_maps(sport, box, rf, week_starts)
    base = _base_deductions(box, asof, week_starts)

    rf = rf.reset_index(drop=True)
    h0 = np.array([base.get((h, d), 0.0) for h, d in zip(rf["home"], rf["Date"])])
    a0 = np.array([base.get((a, d), 0.0) for a, d in zip(rf["away"], rf["Date"])])
    touched_mask = (np.abs(h0) + np.abs(a0)) > 0

    engine = elo.Elo.for_sport(sport)
    is_test = (rf["Season"] == test_season).values
    y = rf["home_win"].values

    print(f"\n===== {sport.upper()}  strict as-of  (test season {test_season}) =====")
    nt = int((is_test & touched_mask).sum())
    print(f"  held-out games {int(is_test.sum())}, adjustment touched {nt} "
          f"({100*nt/max(int(is_test.sum()),1):.1f}%), mean |ded| touched "
          f"{np.abs(h0[is_test & touched_mask]).mean()+np.abs(a0[is_test & touched_mask]).mean():.1f} Elo")
    sub = is_test & touched_mask
    yb = pd.DataFrame({"home_win": y[sub]})
    for sc in SCALES:
        p = engine.predictions(rf.assign(home_adj=h0 * sc, away_adj=a0 * sc))["p"].values
        d = yb.assign(p=p[sub])
        if d["home_win"].nunique() < 2:
            continue
        acc, auc, ll, br = _metrics(d, "p")
        mark = "  <= baseline (scale 0)" if sc == 0 else ""
        print(f"  scale {sc:>4}:  acc={acc:.4f}  auc={auc:.4f}  logloss={ll:.4f}  brier={br:.4f}{mark}")


if __name__ == "__main__":
    for s in (sys.argv[1:] or ["nhl", "nba"]):
        try:
            gate(s)
        except Exception as e:
            import traceback
            print(f"\n{s}: FAILED — {e}")
            traceback.print_exc()
