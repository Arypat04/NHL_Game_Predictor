"""
NBA lineup provider — live injury/availability adjustment.

Turns the current ESPN injury report into the predict-time Elo-point delta the
lineup-aware predictor applies (via elo.py's home_adj/away_adj hook). For each
team it asks: which rotation players are unavailable (Out / Suspension) or
doubtful (Day-To-Day)? Each missing player subtracts his box-score-derived Elo
value (sports/nba/player_value.py), weighted by how likely he is to miss — so a
star ruled out drops the team's effective rating and shifts the pick, exactly
the way an out QB does in the NFL. A replacement is assumed to play at
replacement level (0 Elo), so the player's own value IS the deduction.

Unlike the NFL (one position), the NBA sums every unavailable rotation player on
the team. It runs only for upcoming games (the predictor guards past dates) —
the injury feed describes the present, not history. Every failure path falls
back to 0.0 (team-only Elo), so a feed outage never breaks a prediction.

Data: stored per-player box scores (MongoDB first, CSV fallback — all seasons on
disk) for the value model + the public ESPN injuries endpoint (no key).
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

INJURIES = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
BOX_CSV_GLOB = os.path.join(DATA_DIR, "nba_player_box_*.csv")

# P(the listed player actually plays), by ESPN status. 1.0 => no deduction;
# 0.0 => fully out. Day-To-Day is a partial downgrade (often a game-time call).
PLAY_PROB = {
    "Out": 0.0,
    "Suspension": 0.0,
    "Injured Reserve": 0.0,
    "Doubtful": 0.2,
    "Day-To-Day": 0.6,
    "Game Time Decision": 0.5,
    "Questionable": 0.5,
    "Probable": 0.9,
    "Active": 1.0,
}

MIN_NOTE_ELO = 15.0        # only name reasonably valuable players in the UI note

# Elo-point multiplier on the summed availability deduction. 1.0 = subtract a
# player's full value. Validated at 1.0 by the strict as-of walk-forward gate
# (held-out 2026): the adjustment is the strongest of the three non-QB signals
# (AUC best at 1.0, plateau 0.5–1.0). See the player-value-injury-model memory note.
ADJ_SCALE = 1.0

# Smallest |Elo| a single player's absence must move the number to be listed as
# a factor in the /explain breakdown — keeps negligible injuries out of the UI.
MIN_FACTOR_ELO = 1.0


def _load_box() -> pd.DataFrame:
    """Per-player box rows from every nba_player_box_*.csv on disk (training +
    current season both count).

    Raw box scores live on disk, not in Atlas — only the small precomputed value
    template is stored in MongoDB (see compute_value_table / refresh_value_table).
    The refresh job rewrites the current-season CSV each run before recomputing."""
    frames = []
    for path in sorted(glob.glob(BOX_CSV_GLOB)):
        try:
            frames.append(pd.read_csv(path))
        except Exception:
            pass
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    if "Date" in out.columns:
        out["Date"] = pd.to_datetime(out["Date"])
    return out


def compute_value_table(box: pd.DataFrame | None = None,
                        results: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build the per-player Elo value table from raw box scores — columns
    Player, Team, GP, Elo. This is the expensive step (groupby over every
    box-score row); the refresh job runs it offline and stores the result, and
    it is also the predict-time fallback when the stored template is missing."""
    box = box if box is not None else _load_box()
    if box.empty:
        return pd.DataFrame(columns=["Player", "Team", "GP", "Elo"])
    if results is None:
        try:
            from .predictor import _load_team_data
            results = elo.results_frame(_load_team_data(),
                                        score_cols=("PTS", "PTS_OPP"), with_rest=True)
        except Exception:
            results = pd.DataFrame()
    return player_value.player_values(box, results)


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
    """{team_abbrev: [{name, status}]} for every listed player. {} on any
    failure (the provider then returns no adjustment)."""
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
        players = []
        for item in block.get("injuries", []):
            ath = item.get("athlete") or {}
            players.append({"name": ath.get("displayName"), "status": item.get("status")})
        if players:
            out[abbrev] = players
    return out


_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def _name_tokens(name: str) -> list[str]:
    return [t for t in name.split() if t.casefold().strip(".") not in _SUFFIXES]


def _surname(name: str) -> str:
    toks = _name_tokens(name)
    return toks[-1].casefold() if toks else ""


def _display_surname(name: str) -> str:
    """Last name in original case, with a Jr./II/III-style suffix dropped."""
    toks = _name_tokens(name)
    return toks[-1] if toks else name


class NBALineup:
    """Builds the per-team injury adjustment once (player Elo values + one
    injuries fetch), then answers adj(home, away) for a slate. Instantiate per
    prediction run; everything is cached on the instance.

    `results` is the predictor's completed-game frame (for the Elo-per-point
    calibration); omitted, it's loaded from disk so the provider stands alone."""

    def __init__(self, box: pd.DataFrame | None = None,
                 results: pd.DataFrame | None = None,
                 value_table: pd.DataFrame | None = None):
        self._box = box
        self._results = results
        self._table = value_table
        self._values: dict[str, dict[str, float]] = {}   # {team: {casefold name: Elo}}
        self._injuries: dict[str, list[dict]] = {}
        self._ready = False

    def _ensure(self) -> None:
        if self._ready:
            return
        if self._box is not None:                 # explicit raw box (tests / ad-hoc)
            pv = compute_value_table(self._box, self._results)
        elif self._table is not None:             # explicit value table (tests)
            pv = self._table
        else:                                      # template first, else compute
            pv = _load_value_table()
        for _, r in pv.iterrows():
            team = str(r["Team"])
            self._values.setdefault(team, {})[str(r["Player"]).casefold()] = float(r["Elo"])
        self._injuries = _fetch_injuries()
        self._ready = True

    def _value_of(self, team: str, name: str | None) -> float:
        """Elo value of `name` on `team` (exact casefold, then surname within the
        team's roster). Clamped at >= 0 so a below-replacement player being out
        never boosts the team. 0.0 if unknown."""
        if not name:
            return 0.0
        roster = self._values.get(team, {})
        if not roster:
            return 0.0
        key = name.casefold()
        if key in roster:
            return max(roster[key], 0.0)
        sn = _surname(name)
        if sn:
            hits = [v for n, v in roster.items() if _surname(n) == sn]
            if len(hits) == 1:
                return max(hits[0], 0.0)
        return 0.0

    def _team_adj(self, team: str) -> float:
        """Negative Elo-point deduction for `team`: sum over listed players of
        value * (1 - play_prob). 0.0 when no one impactful is out."""
        total = 0.0
        for inj in self._injuries.get(team, []):
            play_prob = PLAY_PROB.get(inj.get("status"), 1.0)
            if play_prob >= 1.0:
                continue
            total += self._value_of(team, inj.get("name")) * (1.0 - play_prob)
        return -total

    def adj(self, home: str, away: str) -> tuple[float, float]:
        """(home_pts, away_pts) Elo-point lineup adjustment. (0, 0) when nothing
        is known, so the caller falls back to team-only Elo."""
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
        """Short UI label for a team's injury situation, e.g. 'Jokić out' or
        'Murray GTD', naming only reasonably valuable players. None when nothing
        notable is out."""
        if ADJ_SCALE <= 0.0:          # signal disabled → surface no injury note
            return None
        self._ensure()
        outs, gtd = [], []
        for inj in self._injuries.get(team, []):
            status = inj.get("status")
            play_prob = PLAY_PROB.get(status, 1.0)
            if play_prob >= 1.0:
                continue
            name = inj.get("name")
            if self._value_of(team, name) < MIN_NOTE_ELO:
                continue
            (outs if play_prob <= 0.0 else gtd).append(_display_surname(name or ""))
        parts = []
        if outs:
            parts.append(f"{', '.join(outs)} out")
        if gtd:
            parts.append(f"{', '.join(gtd)} GTD")
        return " · ".join(parts) if parts else None
