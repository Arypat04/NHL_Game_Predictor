"""
MongoDB database layer for NFL.

Thin configuration over BaseDatabase (all real logic lives there). NFL's Elo
baseline only needs scores, so the schema is minimal: points-for / points-against
and the game context. Mirrors the other sports' database.py so main.py and
the weekly refresh treat every sport the same way.

Collections: games, schedule, results, predictions, edges, qb_starts.
"""

import pandas as pd
from pymongo import UpdateOne

from base_database import BaseDatabase

COLLECTIONS = {
    "games":       "games",
    "schedule":    "schedule",
    "results":     "results",
    "predictions": "predictions",
    "edges":       "edges",
}

# Raw per-game starting-QB rows (Date/Season/Team/QB/ATT/YDS/RTG) for the
# lineup-aware predictor. The web app reads these on startup instead of
# re-collecting from ESPN; the scraper / weekly refresh writes them.
QB_STARTS_COLLECTION = "nfl_qb_starts"

# Per-player per-game offensive box scores (RB/WR/TE/QB) for the general
# injury/availability adjustment (QB itself routes through the validated QB model).
PLAYER_BOX_COLLECTION = "nfl_player_box"

# Precomputed per-player (non-QB skill) Elo value table — the small "template"
# the web app reads at predict time instead of recomputing from the raw box
# scores. The QB value path stays computed from nfl_qb_starts.
PLAYER_VALUES_COLLECTION = "nfl_player_values"

# Stat columns stored as numbers, not strings.
NUMERIC_COLS = {"pf", "pa", "season", "gp"}

TRAINING_RENAME = {
    "date": "Date", "home_away": "Home_Away", "opp": "Opp",
    "rslt": "Rslt", "pf": "PF", "pa": "PA",
    "season": "Season", "team": "Team",
}

SCHEDULE_RENAME = {
    "date": "Date", "time": "Time", "home_away": "Home_Away",
    "opponent": "Opponent", "season": "Season", "team": "Team",
    "gp": "GP", "rslt": "Rslt", "pf": "PF", "pa": "PA",
}

db = BaseDatabase(
    db_name="nfl_predictor",
    collections=COLLECTIONS,
    numeric_cols=NUMERIC_COLS,
    training_rename=TRAINING_RENAME,
    schedule_rename=SCHEDULE_RENAME,
)

# -- module-level API (function-style access, not db.method) ----------
def get_game_keys() -> set[tuple[str, str]]:
    """Every stored ("YYYY-MM-DD", TEAM) pair in the games collection, so the
    weekly refresh (ephemeral CI runner, no on-disk cache) only fetches games
    MongoDB doesn't already have."""
    import pandas as pd

    conn = db.get_db()
    if conn is None:
        return set()
    keys = set()
    for doc in conn[COLLECTIONS["games"]].find({}, {"_id": 0, "date": 1, "team": 1}):
        date, team = doc.get("date"), doc.get("team")
        if date is None or team is None:
            continue
        try:
            keys.add((str(pd.to_datetime(date).date()), str(team)))
        except Exception:
            continue
    return keys


def upsert_qb_starts(df: pd.DataFrame) -> int:
    """Upsert raw starting-QB rows, keyed by (date, team) — one starter per team
    per game."""
    conn = db.get_db()
    if conn is None or df.empty:
        return 0
    ops = []
    for _, row in df.iterrows():
        doc = {k: (None if pd.isna(v) else v) for k, v in row.items()}
        if doc.get("Date") is not None:
            doc["Date"] = pd.to_datetime(doc["Date"])
        ops.append(UpdateOne({"Date": doc.get("Date"), "Team": doc.get("Team")},
                             {"$set": doc}, upsert=True))
    return db._bulk_write_chunks(QB_STARTS_COLLECTION, ops)


def qb_start_counts() -> dict[int, int]:
    """{season: rows stored} for nfl_qb_starts — lets the weekly refresh skip
    completed seasons, whose starts are immutable once the season ends."""
    conn = db.get_db()
    if conn is None:
        return {}
    out = {}
    for season in conn[QB_STARTS_COLLECTION].distinct("Season"):
        try:
            out[int(season)] = conn[QB_STARTS_COLLECTION].count_documents({"Season": season})
        except (TypeError, ValueError):
            continue
    return out


def get_qb_starts() -> pd.DataFrame:
    """All raw starting-QB rows from MongoDB."""
    conn = db.get_db()
    if conn is None:
        return pd.DataFrame()
    rows = pd.DataFrame(list(conn[QB_STARTS_COLLECTION].find({}, {"_id": 0})))
    if not rows.empty and "Date" in rows.columns:
        rows["Date"] = pd.to_datetime(rows["Date"])
    return rows


def upsert_player_box(df: pd.DataFrame) -> int:
    """Upsert per-player per-game box rows, keyed by (Date, Team, Player)."""
    conn = db.get_db()
    if conn is None or df.empty:
        return 0
    ops = []
    for _, row in df.iterrows():
        doc = {k: (None if pd.isna(v) else v) for k, v in row.items()}
        if doc.get("Date") is not None:
            doc["Date"] = pd.to_datetime(doc["Date"])
        ops.append(UpdateOne({"Date": doc.get("Date"), "Team": doc.get("Team"),
                              "Player": doc.get("Player")}, {"$set": doc}, upsert=True))
    return db._bulk_write_chunks(PLAYER_BOX_COLLECTION, ops)


def player_box_counts() -> dict[int, int]:
    conn = db.get_db()
    if conn is None:
        return {}
    out = {}
    for season in conn[PLAYER_BOX_COLLECTION].distinct("Season"):
        try:
            out[int(season)] = conn[PLAYER_BOX_COLLECTION].count_documents({"Season": season})
        except (TypeError, ValueError):
            continue
    return out


def get_player_box() -> pd.DataFrame:
    conn = db.get_db()
    if conn is None:
        return pd.DataFrame()
    rows = pd.DataFrame(list(conn[PLAYER_BOX_COLLECTION].find({}, {"_id": 0})))
    if not rows.empty and "Date" in rows.columns:
        rows["Date"] = pd.to_datetime(rows["Date"])
    return rows


def upsert_player_values(df: pd.DataFrame) -> int:
    """Replace the precomputed player-value table (keyed by Player, Team)."""
    return db.replace_values(PLAYER_VALUES_COLLECTION, df, ["Player", "Team"])


def get_player_values() -> pd.DataFrame:
    """Read the precomputed player-value table. Empty frame if unavailable."""
    return db.get_values(PLAYER_VALUES_COLLECTION)


get_db            = db.get_db
upsert_games      = db.upsert_games
upsert_schedule   = db.upsert_schedule
get_training_data = db.get_training_data
get_schedule_df   = db.get_schedule_df
log_predictions   = db.log_predictions
log_results       = db.log_results
log_edges         = db.log_edges
get_season_stats  = db.get_season_stats
set_refresh_time  = db.set_refresh_time
get_refresh_time  = db.get_refresh_time
_clean_doc        = db._clean_doc
