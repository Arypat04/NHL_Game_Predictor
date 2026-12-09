"""
NHL lineup provider — live injury/availability adjustment (skaters + goalies).

Turns the current ESPN injury report into the predict-time Elo-point delta the
lineup-aware predictor applies (via elo.py's home_adj/away_adj hook). Each
unavailable rotation player — skater OR goalie — subtracts his box-score-derived
Elo value (sports/nhl/player_value.py), weighted by how likely he is to miss. A
replacement plays at replacement level (0 Elo), so the player's own value IS the
deduction. An injured #1 goalie forced to a call-up is hockey's biggest single
swing, and it's handled exactly like a skater being out.

Runs only for upcoming games (the predictor guards past dates). Every failure
path falls back to 0.0 (team-only Elo), so a feed outage never breaks a
prediction.

Data: stored skater box scores + goalie starts (MongoDB first, CSV fallback) for
the value model + the public ESPN injuries endpoint (no key).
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

INJURIES = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
SKATER_BOX_GLOB = os.path.join(DATA_DIR, "nhl_skater_box_*.csv")
GOALIE_STARTS_CSV = os.path.join(DATA_DIR, "nhl_goalie_starts.csv")

PLAY_PROB = {
    "Out": 0.0, "Suspension": 0.0, "Injured Reserve": 0.0,
    "Doubtful": 0.2, "Day-To-Day": 0.6, "Game Time Decision": 0.5,
    "Questionable": 0.5, "Probable": 0.9, "Active": 1.0,
}
MIN_NOTE_ELO = 10.0

# Elo-point multiplier on the summed availability deduction. 1.0 = subtract a
# player's full value. Validated at 1.0 by the strict as-of walk-forward gate
# (held-out 2025, skaters only): the adjustment beats team-only Elo and 1.0 sits
# on the plateau (0.75–1.5). See the player-value-injury-model memory note.
ADJ_SCALE = 1.0

# Smallest |Elo| a single player's absence must move the number to be listed as
# a factor in the /explain breakdown — keeps negligible scratches out of the UI.
MIN_FACTOR_ELO = 1.0

_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def _match_key(name: str | None) -> str:
    """First-initial + surname key, so the boxscore's abbreviated name
    ('M. Houser') matches the injury feed's full name ('Michael Houser')."""
    if not name:
        return ""
    toks = [t for t in name.replace(".", " ").split() if t.casefold() not in _SUFFIXES]
    if not toks:
        return ""
    if len(toks) == 1:
        return toks[0].casefold()
    return f"{toks[0][0]}.{toks[-1]}".casefold()


def _load_skater_box() -> pd.DataFrame:
    """Per-skater box rows from every nhl_skater_box_*.csv on disk.

    Raw box scores live on disk, not in Atlas — only the small precomputed value
    template is stored in MongoDB (see compute_value_table / refresh_value_table)."""
    frames = [pd.read_csv(p) for p in sorted(glob.glob(SKATER_BOX_GLOB)) if os.path.exists(p)]
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not out.empty and "Date" in out.columns:
        out["Date"] = pd.to_datetime(out["Date"])
    return out


def _load_goalie_starts() -> pd.DataFrame:
    """Per-start goalie rows from nhl_goalie_starts.csv on disk (all seasons)."""
    try:
        df = pd.read_csv(GOALIE_STARTS_CSV)
        df["Date"] = pd.to_datetime(df["Date"])
        return df
    except Exception:
        return pd.DataFrame()


def compute_value_table(skater_box: pd.DataFrame | None = None,
                        goalie_starts: pd.DataFrame | None = None,
                        results: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build the per-player Elo value table (skaters + goalies) from raw box
    scores — columns Player, Team, GP, Elo, Pos. The expensive step; the refresh
    job runs it offline and stores the result, and it is the predict-time
    fallback when the stored template is missing."""
    skaters = skater_box if skater_box is not None else _load_skater_box()
    goalies = goalie_starts if goalie_starts is not None else _load_goalie_starts()
    if skaters.empty and goalies.empty:
        return pd.DataFrame(columns=["Player", "Team", "GP", "Elo", "Pos"])
    if results is None:
        try:
            from .predictor import _load_team_data
            results = elo.results_frame(_load_team_data(),
                                        score_cols=("GF", "GA"), with_rest=True)
        except Exception:
            results = pd.DataFrame()
    return player_value.player_values(skaters, goalies, results)


def _load_value_table() -> pd.DataFrame:
    """The precomputed value template (MongoDB) if present, else compute it from
    the raw box scores on the fly (graceful fallback)."""
    if os.getenv("MONGODB_URI"):
        try:
            from .database import get_player_values
            t = get_player_values()
            if not t.empty:
                return t
        except Exception:
            pass
    return compute_value_table()


def refresh_value_table() -> int:
    """Recompute the player-value template from raw box scores and store it in
    MongoDB. Called by the weekly refresh once the box scores are up to date."""
    from .database import upsert_player_values
    return upsert_player_values(compute_value_table())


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


class NHLLineup:
    """Builds the per-team injury adjustment once (player Elo values + one ESPN
    fetch), then answers adj(home, away). Instantiate per prediction run.

    `results` is the predictor's completed-game frame (for Elo-per-goal); omitted,
    it's loaded from disk so the provider stands alone."""

    def __init__(self, skater_box: pd.DataFrame | None = None,
                 goalie_starts: pd.DataFrame | None = None,
                 results: pd.DataFrame | None = None,
                 value_table: pd.DataFrame | None = None):
        self._skaters = skater_box
        self._goalies = goalie_starts
        self._results = results
        self._table = value_table
        self._values: dict[str, dict[str, float]] = {}
        self._injuries: dict[str, list[dict]] = {}
        self._ready = False

    def _ensure(self) -> None:
        if self._ready:
            return
        if self._skaters is not None or self._goalies is not None:   # explicit box
            pv = compute_value_table(self._skaters, self._goalies, self._results)
        elif self._table is not None:                                 # explicit table
            pv = self._table
        else:                                                          # template, else compute
            pv = _load_value_table()
        for _, r in pv.iterrows():
            self._values.setdefault(str(r["Team"]), {})[_match_key(str(r["Player"]))] = float(r["Elo"])
        self._injuries = _fetch_injuries()
        self._ready = True

    def _value_of(self, team: str, name: str | None) -> float:
        roster = self._values.get(team, {})
        key = _match_key(name)
        return max(roster.get(key, 0.0), 0.0) if (roster and key) else 0.0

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
        return (self._team_adj(home) * ADJ_SCALE, self._team_adj(away) * ADJ_SCALE)

    def factors(self, home: str, away: str) -> dict:
        """Itemized lineup factors for both teams (for the /explain breakdown).
        Each factor is {player, status, effect}; `effect` is the signed Elo
        contribution to that player's own team (− hurts, + helps)."""
        self._ensure()
        return {home: self._team_factors(home), away: self._team_factors(away)}

    def _team_factors(self, team: str) -> list[dict]:
        out = []
        for inj in self._injuries.get(team, []):
            play_prob = PLAY_PROB.get(inj.get("status"), 1.0)
            if play_prob >= 1.0:
                continue
            eff = -self._value_of(team, inj.get("name")) * (1.0 - play_prob) * ADJ_SCALE
            if abs(eff) < MIN_FACTOR_ELO:
                continue
            out.append({"player": inj.get("name"), "status": inj.get("status"), "effect": eff})
        out.sort(key=lambda f: f["effect"])   # most harmful first
        return out

    def note(self, team: str) -> str | None:
        if ADJ_SCALE <= 0.0:          # signal disabled → surface no injury note
            return None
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
