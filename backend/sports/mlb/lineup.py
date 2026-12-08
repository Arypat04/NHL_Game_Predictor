"""
MLB lineup provider — live injury/availability adjustment (position players).

Turns the current ESPN injury report into the predict-time Elo-point delta the
lineup-aware predictor applies (via elo.py's home_adj/away_adj hook). Each
unavailable hitter subtracts his box-score-derived Elo value
(sports/mlb/player_value.py), weighted by how likely he is to miss. A replacement
bat plays at replacement level (0 Elo), so the player's own value IS the
deduction. Pitchers aren't valued (the SP rotation signal failed its gate), so a
listed pitcher simply isn't found and contributes nothing.

Runs only for upcoming games (the predictor guards past dates). Every failure
path falls back to 0.0 (team-only Elo), so a feed outage never breaks a
prediction.

Data: stored per-player batting box scores (MongoDB first, CSV fallback) for the
value model + the public ESPN injuries endpoint (no key).
"""
from __future__ import annotations

import glob
import os

import pandas as pd
import requests

import elo
from . import player_value
from .teams import TEAM_NAME_TO_ABBREV
from paths import DATA_DIR

INJURIES = "https://site.api.espn.com/apis/site/v2/sports/baseball/mlb/injuries"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
BOX_CSV_GLOB = os.path.join(DATA_DIR, "mlb_batter_box_*.csv")

PLAY_PROB = {
    "Out": 0.0, "Suspension": 0.0, "Injured Reserve": 0.0, "60-Day-IL": 0.0,
    "10-Day-IL": 0.0, "15-Day-IL": 0.0, "Day-To-Day": 0.6, "Questionable": 0.5,
    "Game Time Decision": 0.5, "Probable": 0.9, "Active": 1.0,
}
MIN_NOTE_ELO = 10.0


def _load_box() -> pd.DataFrame:
    if os.getenv("MONGODB_URI"):
        try:
            from .database import get_player_box
            df = get_player_box()
            if not df.empty:
                return df
        except Exception:
            pass
    frames = [pd.read_csv(p) for p in sorted(glob.glob(BOX_CSV_GLOB)) if os.path.exists(p)]
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not out.empty and "Date" in out.columns:
        out["Date"] = pd.to_datetime(out["Date"])
    return out


def _fetch_injuries() -> dict[str, list[dict]]:
    try:
        r = requests.get(INJURIES, headers=HEADERS, timeout=15)
        if r.status_code != 200:
            return {}
        data = r.json()
    except (requests.RequestException, ValueError):
        return {}
    out: dict[str, list[dict]] = {}
    for block in data.get("injuries", []):
        abbrev = TEAM_NAME_TO_ABBREV.get(block.get("displayName", ""))
        if not abbrev:
            continue
        players = [{"name": (i.get("athlete") or {}).get("displayName"),
                    "status": i.get("status")} for i in block.get("injuries", [])]
        if players:
            out[abbrev] = players
    return out


class MLBLineup:
    """Builds the per-team injury adjustment once (hitter Elo values + one ESPN
    fetch), then answers adj(home, away). Instantiate per prediction run.

    `results` is the predictor's completed-game frame (for Elo-per-run); omitted,
    it's loaded from disk so the provider stands alone."""

    def __init__(self, box: pd.DataFrame | None = None, results: pd.DataFrame | None = None):
        self._box = box
        self._results = results
        self._values: dict[str, dict[str, float]] = {}
        self._injuries: dict[str, list[dict]] = {}
        self._ready = False

    def _ensure(self) -> None:
        if self._ready:
            return
        box = self._box if self._box is not None else _load_box()
        results = self._results
        if results is None:
            try:
                from .predictor import _load_team_data
                results = elo.results_frame(_load_team_data(), score_cols=("R", "RA"))
            except Exception:
                results = pd.DataFrame()
        pv = player_value.player_values(box, results) if not box.empty else pd.DataFrame()
        for _, r in pv.iterrows():
            self._values.setdefault(str(r["Team"]), {})[str(r["Player"]).casefold()] = float(r["Elo"])
        self._injuries = _fetch_injuries()
        self._ready = True

    def _value_of(self, team: str, name: str | None) -> float:
        if not name:
            return 0.0
        roster = self._values.get(team, {})
        return max(roster.get(name.casefold(), 0.0), 0.0) if roster else 0.0

    def _team_adj(self, team: str) -> float:
        total = 0.0
        for inj in self._injuries.get(team, []):
            play_prob = PLAY_PROB.get(inj.get("status"), 1.0)
            if play_prob >= 1.0:
                continue
            total += self._value_of(team, inj.get("name")) * (1.0 - play_prob)
        return -total

    def adj(self, home: str, away: str) -> tuple[float, float]:
        self._ensure()
        return (self._team_adj(home), self._team_adj(away))

    def note(self, team: str) -> str | None:
        self._ensure()
        outs, gtd = [], []
        for inj in self._injuries.get(team, []):
            play_prob = PLAY_PROB.get(inj.get("status"), 1.0)
            if play_prob >= 1.0 or self._value_of(team, inj.get("name")) < MIN_NOTE_ELO:
                continue
            surname = (inj.get("name") or "").split()[-1]
            (outs if play_prob <= 0.0 else gtd).append(surname)
        parts = []
        if outs:
            parts.append(f"{', '.join(outs)} out")
        if gtd:
            parts.append(f"{', '.join(gtd)} GTD")
        return " · ".join(parts) if parts else None
