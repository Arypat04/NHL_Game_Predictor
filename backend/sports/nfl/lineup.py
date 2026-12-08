"""
NFL lineup provider — live starting-QB injury adjustment.

Turns the current ESPN injury report into the predict-time Elo-point delta the
lineup-aware predictor applies (via elo.py's home_adj/away_adj hook). For each
team it asks: is the usual starting QB on the injury report? If so, value the
downgrade to whoever replaces him with the walk-forward-validated QB model
(sports/nfl/qb_value.py) and weight it by how likely the starter is to miss.

This is the LIVE approximation of the signal that was validated offline with
known historical starters — it only ever runs for upcoming games (the predictor
guards past dates), because the injury feed describes the present, not history.
Every failure path falls back to 0.0 (team-only Elo), so a feed outage or an
unknown team never breaks a prediction.

Data: stored QB starts (MongoDB first, CSV fallback) for the quality model +
the public ESPN injuries endpoint (no key) for current status.
"""
from __future__ import annotations

import os

import pandas as pd
import requests

from . import qb_value
from .teams import TEAM_NAME_TO_ABBREV
from paths import DATA_DIR

INJURIES = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
QB_STARTS_CSV = os.path.join(DATA_DIR, "nfl_qb_starts.csv")

# P(the listed starter actually plays), by ESPN status. 1.0 => no deduction;
# 0.0 => fully out. Anything between weights the downgrade partially.
PLAY_PROB = {
    "Active": 1.0,
    "Probable": 0.9,
    "Questionable": 0.5,
    "Doubtful": 0.25,
    "Out": 0.0,
    "Injured Reserve": 0.0,
    "Suspension": 0.0,
}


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


def _fetch_injuries() -> dict[str, list[dict]]:
    """{team_abbrev: [{name, status}]} for QB-position players only. {} on any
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
        qbs = []
        for item in block.get("injuries", []):
            ath = item.get("athlete") or {}
            if (ath.get("position") or {}).get("abbreviation") != "QB":
                continue
            qbs.append({"name": ath.get("displayName"), "status": item.get("status")})
        if qbs:
            out[abbrev] = qbs
    return out


_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def _surname(name: str) -> str:
    toks = [t for t in name.split() if t.casefold().strip(".") not in _SUFFIXES]
    return toks[-1].casefold() if toks else ""


def _same_player(a: str | None, b: str | None) -> bool:
    """Match two QB names. Exact (case-insensitive) first, then surname — enough
    to reconcile a 'Jr.'/'II' suffix mismatch between the stored start and the
    injury feed, since we only ever compare within one team's QBs."""
    if not a or not b:
        return False
    if a.casefold() == b.casefold():
        return True
    sa = _surname(a)
    return sa != "" and sa == _surname(b)


class NFLLineup:
    """Builds the per-team QB adjustment once (quality profiles + one injuries
    fetch), then answers adj(home, away) for a slate. Instantiate per prediction
    run; everything is cached on the instance."""

    def __init__(self, qb_starts: pd.DataFrame | None = None):
        self._qb = qb_starts
        self._profiles: dict[str, dict] = {}
        self._injuries: dict[str, list[dict]] = {}
        self._ready = False

    def _ensure(self) -> None:
        if self._ready:
            return
        qb = self._qb if self._qb is not None else _load_qb_starts()
        self._profiles = qb_value.team_profiles(qb) if not qb.empty else {}
        self._injuries = _fetch_injuries()
        self._ready = True

    def _team_adj(self, team: str) -> float:
        prof = self._profiles.get(team)
        if not prof:
            return 0.0
        status = None
        for qb in self._injuries.get(team, []):
            if _same_player(qb["name"], prof["primary"]):
                status = qb["status"]
                break
        if status is None:
            return 0.0                       # usual starter not listed → he plays
        play_prob = PLAY_PROB.get(status, 1.0)
        if play_prob >= 1.0:
            return 0.0
        delta = qb_value.starter_delta_rtg(
            prof, expected_starter=prof.get("last_starter"),
            out=(play_prob <= 0.0), play_prob=play_prob)
        return qb_value.delta_to_elo(delta)

    def adj(self, home: str, away: str) -> tuple[float, float]:
        """(home_pts, away_pts) Elo-point lineup adjustment. (0, 0) when nothing
        is known, so the caller falls back to team-only Elo."""
        self._ensure()
        return (self._team_adj(home), self._team_adj(away))

    def note(self, team: str) -> str | None:
        """Short UI label for a team's QB situation this slate, e.g.
        'QB Questionable', or None when the usual starter is good to go."""
        self._ensure()
        prof = self._profiles.get(team)
        if not prof:
            return None
        for qb in self._injuries.get(team, []):
            if _same_player(qb["name"], prof["primary"]) and PLAY_PROB.get(qb["status"], 1.0) < 1.0:
                return f"QB {qb['status']}"
        return None
