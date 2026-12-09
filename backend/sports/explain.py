"""Shared builder for the per-game "why" breakdown served by ``/explain``.

Turns the model's *base* win probability (team strength on form alone) and its
*final* win probability (after today's lineup), plus the itemized lineup factors
each sport's provider exposes, into a payload a casual reader can follow. All
user-facing wording lives here so every sport reads the same in the UI.

A provider factor is a plain dict ``{player, status, effect}`` where ``effect``
is the signed Elo contribution to that player's *own* team: positive helps the
team, negative hurts it. Providers emit only material factors; this module does
the casual phrasing (direction, size, sentence) and never the model math.
"""
from __future__ import annotations

# |Elo effect| thresholds → how big a deal one factor is, in plain words.
_MAJOR = 15.0
_NOTABLE = 6.0

# ESPN-style injury statuses → casual phrasing. A string already casual (e.g. a
# pitcher role a provider supplies) falls through unchanged.
_STATUS_CASUAL = {
    "out": "out",
    "injured reserve": "out (IR)",
    "ir": "out (IR)",
    "suspension": "suspended",
    "doubtful": "doubtful",
    "questionable": "game-time decision",
    "game time decision": "game-time decision",
    "day-to-day": "day-to-day",
    "day to day": "day-to-day",
}


def _impact(effect: float) -> str:
    a = abs(effect)
    if a >= _MAJOR:
        return "major"
    if a >= _NOTABLE:
        return "notable"
    return "slight"


def casual_status(status: str | None) -> str:
    if not status:
        return "out"
    return _STATUS_CASUAL.get(status.strip().casefold(), status)


def _factor_view(f: dict) -> dict:
    """One provider factor → the display shape the UI renders."""
    eff = float(f.get("effect", 0.0) or 0.0)
    direction = "helps" if eff > 0.5 else "hurts" if eff < -0.5 else "even"
    return {
        "player": f.get("player"),
        "status": casual_status(f.get("status")),
        "direction": direction,
        "impact": _impact(eff),
        "effect_elo": round(eff, 1),   # internal/debug; the UI need not show it
    }


def _summary(home: str, away: str, base_home_p: float, final_home_p: float,
             n_factors: int) -> str:
    """One plain sentence: who the model leans, and whether who's playing moved it."""
    fav = home if final_home_p >= 0.5 else away
    pct = round(max(final_home_p, 1.0 - final_home_p) * 100)
    shift = round((final_home_p - base_home_p) * 100)
    lead = f"The model leans {fav} ({pct}%)."
    if n_factors == 0:
        return f"{lead} No major lineup changes — this is the model on form alone."
    if abs(shift) < 1:
        return f"{lead} Today's lineup barely changes the matchup."
    toward = home if shift > 0 else away
    s = "s" if abs(shift) != 1 else ""
    return f"{lead} Who's playing today shifts it about {abs(shift)} point{s} toward {toward}."


def build_game_explain(*, home: str, away: str, time: str,
                       base_home_p: float, final_home_p: float,
                       factors: dict) -> dict:
    """Assemble the per-game explain payload.

    ``factors`` is ``{team_code: [provider_factor, ...]}`` for home and away.
    """
    fh = [_factor_view(x) for x in factors.get(home, [])]
    fa = [_factor_view(x) for x in factors.get(away, [])]
    n = len(fh) + len(fa)
    return {
        "Home": home,
        "Away": away,
        "Time": time,
        "base_home_prob": round(float(base_home_p), 4),
        "final_home_prob": round(float(final_home_p), 4),
        "home_factors": fh,
        "away_factors": fa,
        "summary": _summary(home, away, base_home_p, final_home_p, n),
    }
