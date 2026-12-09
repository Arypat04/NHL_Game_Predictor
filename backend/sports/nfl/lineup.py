"""
NFL lineup provider — live injury/availability adjustment (unified).

Turns the current ESPN injury report into the predict-time Elo-point delta the
lineup-aware predictor applies (via elo.py's home_adj/away_adj hook). One
provider now covers ALL injured players, with the quarterback folded into the
general injury model as a special case:

  * Quarterback  — valued by the walk-forward-VALIDATED QB model
                   (sports/nfl/qb_value.py): if a team's usual starter is out, the
                   downgrade to his backup/replacement is the deduction.
  * Other skill  — RB/WR/TE valued by the box-score model
                   (sports/nfl/player_value.py): value above replacement.

QB-position players are handled ONLY by the QB path and excluded from the general
skill path, so a quarterback is never deducted twice. Box scores can't see the OL
or defense, so non-QB NFL value is rough (flagged for later calibration).

Runs only for upcoming games (the predictor guards past dates). Every failure
path falls back to 0.0 (team-only Elo).

Data: stored QB starts + per-player box scores (MongoDB first, CSV fallback) for
the value models + the public ESPN injuries endpoint (no key).
"""
from __future__ import annotations

import glob
import os

import pandas as pd
import requests

import elo
from . import player_value, qb_value
from .teams import TEAM_NAME_TO_ABBREV
from paths import DATA_DIR

INJURIES = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
QB_STARTS_CSV = os.path.join(DATA_DIR, "nfl_qb_starts.csv")
PLAYER_BOX_GLOB = os.path.join(DATA_DIR, "nfl_player_box_*.csv")

# P(the listed player actually plays), by ESPN status.
PLAY_PROB = {
    "Active": 1.0, "Probable": 0.9, "Questionable": 0.5, "Doubtful": 0.25,
    "Out": 0.0, "Injured Reserve": 0.0, "Suspension": 0.0,
}
MIN_NOTE_ELO = 10.0

# Elo-point multiplier on the SKILL (non-QB) availability deduction only. The QB
# signal is validated separately and carries its own SCALE in qb_value.py — this
# knob must never scale it. Left at 1.0: the strict as-of gate found the non-QB
# skill signal inert (box scores can't see OL/defense, so only ~11 skill players
# carry any value; mean adjustment ~0.1 Elo, no measurable effect). Kept wired at
# 1.0 rather than disabled because it is harmless and improves once the skill
# value model does. See the player-value-injury-model memory note.
ADJ_SCALE = 1.0

# Smallest |Elo| a factor must move the number to be listed in the /explain
# breakdown — keeps negligible injuries out of the UI.
MIN_FACTOR_ELO = 1.0


def _load_qb_starts() -> pd.DataFrame:
    if os.getenv("MONGODB_URI"):
        try:
            from .database import get_qb_starts
            df = get_qb_starts()
            if not df.empty:
                return df
        except Exception:
            pass
    try:
        df = pd.read_csv(QB_STARTS_CSV)
        df["Date"] = pd.to_datetime(df["Date"])
        return df
    except Exception:
        return pd.DataFrame()


def _load_player_box() -> pd.DataFrame:
    """Per-player (non-QB skill) box rows from every nfl_player_box_*.csv on disk.

    Raw box scores live on disk, not in Atlas — only the small precomputed value
    template is stored in MongoDB (see compute_value_table / refresh_value_table).
    QB starts stay in MongoDB (small) and feed the separate validated QB model."""
    frames = [pd.read_csv(p) for p in sorted(glob.glob(PLAYER_BOX_GLOB)) if os.path.exists(p)]
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not out.empty and "Date" in out.columns:
        out["Date"] = pd.to_datetime(out["Date"])
    return out


def compute_value_table(player_box: pd.DataFrame | None = None,
                        results: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build the per-player (non-QB skill) Elo value table from raw box scores —
    columns Player, Team, GP, Elo. The expensive step; the refresh job runs it
    offline and stores the result, and it is the predict-time fallback when the
    stored template is missing. (QB value is computed separately from qb_starts.)"""
    box = player_box if player_box is not None else _load_player_box()
    if box.empty:
        return pd.DataFrame(columns=["Player", "Team", "GP", "Elo"])
    if results is None:
        try:
            from .predictor import _load_team_data
            results = elo.results_frame(_load_team_data(), score_cols=("PF", "PA"))
        except Exception:
            results = pd.DataFrame()
    return player_value.player_values(box, results)


def _load_value_table() -> pd.DataFrame:
    """The precomputed skill-value template (MongoDB) if present, else compute it
    from the raw box scores on the fly (graceful fallback)."""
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
    """Recompute the skill-value template from raw box scores and store it in
    MongoDB. Called by the weekly refresh once the box scores are up to date."""
    from .database import upsert_player_values
    return upsert_player_values(compute_value_table())


def _fetch_injuries() -> dict[str, list[dict]]:
    """{team_abbrev: [{name, position, status}]} for all listed players. {} on any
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
            players.append({"name": ath.get("displayName"),
                            "position": (ath.get("position") or {}).get("abbreviation"),
                            "status": item.get("status")})
        if players:
            out[abbrev] = players
    return out


_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def _surname(name: str) -> str:
    toks = [t for t in name.split() if t.casefold().strip(".") not in _SUFFIXES]
    return toks[-1].casefold() if toks else ""


def _same_player(a: str | None, b: str | None) -> bool:
    """Match two QB names. Exact (case-insensitive) first, then surname — enough
    to reconcile a 'Jr.'/'II' suffix mismatch within one team's QBs."""
    if not a or not b:
        return False
    if a.casefold() == b.casefold():
        return True
    sa = _surname(a)
    return sa != "" and sa == _surname(b)


def _display_surname(name: str) -> str:
    toks = [t for t in name.split() if t.casefold().strip(".") not in _SUFFIXES]
    return toks[-1] if toks else name


class NFLLineup:
    """Builds the per-team injury adjustment once (QB profiles + skill Elo values
    + one injuries fetch), then answers adj(home, away). Instantiate per
    prediction run; everything is cached on the instance.

    `results` is the predictor's completed-game frame (for the skill Elo-per-point
    calibration); omitted, it's loaded from disk so the provider stands alone."""

    def __init__(self, qb_starts: pd.DataFrame | None = None,
                 player_box: pd.DataFrame | None = None,
                 results: pd.DataFrame | None = None,
                 value_table: pd.DataFrame | None = None):
        self._qb = qb_starts
        self._box = player_box
        self._results = results
        self._table = value_table
        self._profiles: dict[str, dict] = {}
        self._values: dict[str, dict[str, float]] = {}   # {team: {casefold name: Elo}} (skill)
        self._injuries: dict[str, list[dict]] = {}
        self._ready = False

    def _ensure(self) -> None:
        if self._ready:
            return
        qb = self._qb if self._qb is not None else _load_qb_starts()
        self._profiles = qb_value.team_profiles(qb) if not qb.empty else {}

        if self._box is not None:                 # explicit raw box (tests / ad-hoc)
            pv = compute_value_table(self._box, self._results)
        elif self._table is not None:             # explicit value table (tests)
            pv = self._table
        else:                                      # template first, else compute
            pv = _load_value_table()
        for _, r in pv.iterrows():
            self._values.setdefault(str(r["Team"]), {})[str(r["Player"]).casefold()] = float(r["Elo"])

        self._injuries = _fetch_injuries()
        self._ready = True

    # -- QB path (validated model) -----------------------------------------
    def _qb_adj(self, team: str) -> float:
        prof = self._profiles.get(team)
        if not prof:
            return 0.0
        status = None
        for inj in self._injuries.get(team, []):
            if inj.get("position") == "QB" and _same_player(inj["name"], prof["primary"]):
                status = inj["status"]
                break
        if status is None:
            return 0.0
        play_prob = PLAY_PROB.get(status, 1.0)
        if play_prob >= 1.0:
            return 0.0
        delta = qb_value.starter_delta_rtg(prof, expected_starter=prof.get("last_starter"),
                                           out=(play_prob <= 0.0), play_prob=play_prob)
        return qb_value.delta_to_elo(delta)

    # -- skill path (general box-score model) ------------------------------
    def _value_of(self, team: str, name: str | None) -> float:
        if not name:
            return 0.0
        roster = self._values.get(team, {})
        return max(roster.get(name.casefold(), 0.0), 0.0) if roster else 0.0

    def _skill_adj(self, team: str) -> float:
        total = 0.0
        for inj in self._injuries.get(team, []):
            if inj.get("position") == "QB":
                continue                             # QBs go through the validated path
            play_prob = PLAY_PROB.get(inj.get("status"), 1.0)
            if play_prob >= 1.0:
                continue
            total += self._value_of(team, inj.get("name")) * (1.0 - play_prob)
        return -total

    def _team_adj(self, team: str) -> float:
        # QB unscaled (own validated SCALE); skill scaled by the outer knob.
        return self._qb_adj(team) + self._skill_adj(team) * ADJ_SCALE

    def adj(self, home: str, away: str) -> tuple[float, float]:
        """(home_pts, away_pts) Elo-point lineup adjustment. (0, 0) when nothing
        is known, so the caller falls back to team-only Elo."""
        self._ensure()
        return (self._team_adj(home), self._team_adj(away))

    def factors(self, home: str, away: str) -> dict:
        """Itemized lineup factors for both teams (for the /explain breakdown).
        Each factor is {player, status, effect}; `effect` is the signed Elo
        contribution to that player's own team (− hurts, + helps). The starting
        QB (validated path) and injured skill players both appear."""
        self._ensure()
        return {home: self._team_factors(home), away: self._team_factors(away)}

    def _team_factors(self, team: str) -> list[dict]:
        out = []
        qb_eff = self._qb_adj(team)                       # validated QB path
        if abs(qb_eff) >= MIN_FACTOR_ELO:
            prof = self._profiles.get(team) or {}
            player = prof.get("primary") or "Starting QB"
            status = "out"
            for inj in self._injuries.get(team, []):
                if inj.get("position") == "QB" and _same_player(inj["name"], prof.get("primary", "")):
                    player, status = inj["name"], inj["status"]
                    break
            out.append({"player": player, "status": status, "effect": qb_eff})
        for inj in self._injuries.get(team, []):          # general skill path
            if inj.get("position") == "QB":
                continue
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
        """Short UI label for a team's injury situation, e.g. 'QB Out' or
        'QB Out · Kelce out'. None when nothing notable is out."""
        self._ensure()
        prof = self._profiles.get(team)
        parts = []
        if prof:
            for inj in self._injuries.get(team, []):
                if inj.get("position") == "QB" and _same_player(inj["name"], prof["primary"]) \
                        and PLAY_PROB.get(inj["status"], 1.0) < 1.0:
                    parts.append(f"QB {inj['status']}")
                    break
        outs, gtd = [], []
        for inj in self._injuries.get(team, []):
            if inj.get("position") == "QB":
                continue
            play_prob = PLAY_PROB.get(inj.get("status"), 1.0)
            if play_prob >= 1.0 or self._value_of(team, inj.get("name")) < MIN_NOTE_ELO:
                continue
            (outs if play_prob <= 0.0 else gtd).append(_display_surname(inj.get("name") or ""))
        if outs:
            parts.append(f"{', '.join(outs)} out")
        if gtd:
            parts.append(f"{', '.join(gtd)} GTD")
        return " · ".join(parts) if parts else None
