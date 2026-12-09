"""
MLB lineup provider — predict-time Elo adjustment, two independent signals:

1. STARTING-PITCHER QUALITY (enabled). The game's probable starter is valued vs
   his team's trailing-average starter (sports/mlb/pitcher_value.py, FIP-style,
   as-of, no leakage) and the delta moves the team's effective rating via elo.py's
   home_adj/away_adj hook. An ace start lifts a team, a spot start drops it. This
   is the MLB signal that beat team-only Elo on both held-out seasons.

2. Hitter availability (DISABLED, ADJ_SCALE=0). The ESPN-injury hitter deduction
   is net-negative in the gates and kept only as dormant code — see ADJ_SCALE.

Runs only for upcoming games (the predictor guards past dates; the probable-starter
feed is current-only). Every failure path falls back to 0.0 (team-only Elo), so a
feed outage never breaks a prediction.

Data: starting-pitcher start log on disk (mlb_sp_starts_*.csv) for the pitcher
model + MLB StatsAPI probable pitchers (live, no key); batting box scores + ESPN
injuries for the dormant hitter signal.
"""
from __future__ import annotations

import glob
import os

import pandas as pd
import requests

import elo
from . import pitcher_value, player_value
from .teams import TEAM_NAME_TO_ABBREV
from paths import DATA_DIR

INJURIES = "https://site.api.espn.com/apis/site/v2/sports/baseball/mlb/injuries"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
BOX_CSV_GLOB = os.path.join(DATA_DIR, "mlb_batter_box_*.csv")
SP_CSV_GLOB = os.path.join(DATA_DIR, "mlb_sp_starts_*.csv")

# Outer multiplier on the pitcher-quality Elo delta (kill-switch; the validated
# SCALE=20 lives in pitcher_value.delta_to_elo, so this stays 1.0). Set 0 to
# disable the pitcher signal without ripping out the wiring.
PITCHER_ADJ_SCALE = 1.0
MIN_SP_NOTE_ELO = 8.0         # only surface a starter in the UI note if he moves the line this much

PLAY_PROB = {
    "Out": 0.0, "Suspension": 0.0, "Injured Reserve": 0.0, "60-Day-IL": 0.0,
    "10-Day-IL": 0.0, "15-Day-IL": 0.0, "Day-To-Day": 0.6, "Questionable": 0.5,
    "Game Time Decision": 0.5, "Probable": 0.9, "Active": 1.0,
}
MIN_NOTE_ELO = 10.0

# Elo-point multiplier on the summed availability deduction. DISABLED (0.0): the
# hitter-availability signal is net-NEGATIVE — it loses to team-only Elo on every
# metric in both the directional and strict as-of gates (held-out 2026: acc
# −0.8pp, AUC −0.9pp). Baseball sense: one bat in nine, and the dominant lever
# (the starting pitcher) is unvalued here (the SP rotation signal failed its own
# gate). Re-enable only once a pitcher-QUALITY value replaces it. Note is
# suppressed while disabled so the UI never implies an adjustment we don't apply.
# See the player-value-injury-model memory note.
ADJ_SCALE = 0.0


def _load_box() -> pd.DataFrame:
    """Per-batter box rows from every mlb_batter_box_*.csv on disk.

    Raw box scores live on disk, not in Atlas — only the small precomputed value
    template is stored in MongoDB (see compute_value_table / refresh_value_table).
    The refresh job rewrites the current-season CSV each run before recomputing."""
    frames = [pd.read_csv(p) for p in sorted(glob.glob(BOX_CSV_GLOB)) if os.path.exists(p)]
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not out.empty and "Date" in out.columns:
        out["Date"] = pd.to_datetime(out["Date"])
    return out


def compute_value_table(box: pd.DataFrame | None = None,
                        results: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build the per-hitter Elo value table from raw box scores — columns
    Player, Team, GP, Elo. The expensive step; the refresh job runs it offline
    and stores the result, and it is the predict-time fallback when the stored
    template is missing."""
    box = box if box is not None else _load_box()
    if box.empty:
        return pd.DataFrame(columns=["Player", "Team", "GP", "Elo"])
    if results is None:
        try:
            from .predictor import _load_team_data
            results = elo.results_frame(_load_team_data(), score_cols=("R", "RA"))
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


# -- starting-pitcher quality -------------------------------------------------

def _load_sp_starts() -> pd.DataFrame:
    """Every start row from the on-disk start logs (backfill + per-season). Small
    (~15k rows), so the pitcher profiles are computed straight from it — no Atlas
    template needed, unlike the large batting box."""
    frames = [pd.read_csv(p) for p in sorted(glob.glob(SP_CSV_GLOB)) if os.path.exists(p)]
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not out.empty and "Date" in out.columns:
        out["Date"] = pd.to_datetime(out["Date"])
    return out


def compute_pitcher_profiles(sp: pd.DataFrame | None = None) -> dict[str, dict]:
    """{team: {baseline, pitchers:{name: as-of quality}}} from the start log —
    the latest season's snapshot (quality is trailing over ALL prior starts, so
    cross-season history is included). Empty dict on missing/short input."""
    sp = sp if sp is not None else _load_sp_starts()
    if sp.empty:
        return {}
    return pitcher_value.team_profiles(sp)


def _fetch_probable_starters(date_str: str) -> dict[str, str]:
    """Live {team_abbrev: probable starter} for `date_str`; empty on any failure.
    Wrapped at module level so tests can monkeypatch it."""
    try:
        from .scraper import fetch_probable_starters
        return fetch_probable_starters(date_str)
    except Exception:
        return {}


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

    def __init__(self, box: pd.DataFrame | None = None, results: pd.DataFrame | None = None,
                 value_table: pd.DataFrame | None = None,
                 sp_starts: pd.DataFrame | None = None,
                 pitcher_profiles: dict[str, dict] | None = None):
        self._box = box
        self._results = results
        self._table = value_table
        self._sp = sp_starts
        self._profiles_in = pitcher_profiles
        self._values: dict[str, dict[str, float]] = {}
        self._injuries: dict[str, list[dict]] = {}
        self._profiles: dict[str, dict] = {}
        self._probable: dict[str, dict[str, str]] = {}   # date -> {team: starter}, cached per run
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
            self._values.setdefault(str(r["Team"]), {})[str(r["Player"]).casefold()] = float(r["Elo"])
        self._injuries = _fetch_injuries()
        # pitcher profiles: injected (tests) > explicit start log > on-disk logs
        if self._profiles_in is not None:
            self._profiles = self._profiles_in
        else:
            self._profiles = compute_pitcher_profiles(self._sp)
        self._ready = True

    # -- hitter availability (dormant; ADJ_SCALE=0) -------------------------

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

    # -- starting-pitcher quality (enabled) ---------------------------------

    def _probable_for(self, date: str | None) -> dict[str, str]:
        """{team: probable starter} for a date, fetched once per date per run."""
        if not date:
            return {}
        if date not in self._probable:
            self._probable[date] = _fetch_probable_starters(date)
        return self._probable[date]

    def _pitcher_elo(self, team: str, date: str | None) -> float:
        """Elo delta for a team's probable starter on `date` (0 if unknown)."""
        starter = self._probable_for(date).get(team)
        prof = self._profiles.get(team)
        if not starter or not prof:
            return 0.0
        return PITCHER_ADJ_SCALE * pitcher_value.delta_to_elo(
            pitcher_value.starter_delta(prof, starter))

    # -- public API ---------------------------------------------------------

    def adj(self, home: str, away: str, date: str | None = None) -> tuple[float, float]:
        """(home, away) Elo adjustment = pitcher-quality delta (+ the dormant
        hitter deduction × ADJ_SCALE, currently 0). `date` (YYYY-MM-DD) drives the
        probable-starter lookup; omit it and only the hitter term (if enabled)
        applies."""
        self._ensure()
        h = self._team_adj(home) * ADJ_SCALE + self._pitcher_elo(home, date)
        a = self._team_adj(away) * ADJ_SCALE + self._pitcher_elo(away, date)
        return (h, a)

    def factors(self, home: str, away: str, date: str | None = None) -> dict:
        """Itemized lineup factors for both teams (for the /explain breakdown).
        The probable starting pitcher is the headline factor and is listed
        whenever known (even near-neutral), since the pitching matchup is the
        story in baseball. Hitter availability is disabled (ADJ_SCALE=0)."""
        self._ensure()
        return {home: self._team_factors(home, date), away: self._team_factors(away, date)}

    def _team_factors(self, team: str, date: str | None) -> list[dict]:
        out = []
        starter = self._probable_for(date).get(team)
        if starter and self._profiles.get(team):
            out.append({"player": starter, "status": "starting pitcher",
                        "effect": self._pitcher_elo(team, date)})
        return out

    def note(self, team: str, date: str | None = None) -> str | None:
        """Short UI label for this team's lineup situation — the probable starter
        when he moves the line, plus any hitter outs while that signal is enabled.
        None when nothing notable."""
        self._ensure()
        parts: list[str] = []
        # starting pitcher
        starter = self._probable_for(date).get(team)
        if starter:
            e = self._pitcher_elo(team, date)
            if abs(e) >= MIN_SP_NOTE_ELO:
                parts.append(f"{starter.split()[-1]} SP{'+' if e > 0 else '−'}")
        # hitter outs (only while the hitter signal is enabled)
        if ADJ_SCALE > 0.0:
            outs, gtd = [], []
            for inj in self._injuries.get(team, []):
                play_prob = PLAY_PROB.get(inj.get("status"), 1.0)
                if play_prob >= 1.0 or self._value_of(team, inj.get("name")) < MIN_NOTE_ELO:
                    continue
                surname = (inj.get("name") or "").split()[-1]
                (outs if play_prob <= 0.0 else gtd).append(surname)
            if outs:
                parts.append(f"{', '.join(outs)} out")
            if gtd:
                parts.append(f"{', '.join(gtd)} GTD")
        return " · ".join(parts) if parts else None
