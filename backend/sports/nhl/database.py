"""
MongoDB database layer for NHL.

Thin configuration over BaseDatabase. All real logic lives in base_database.py;
this file only declares NHL's collection names, numeric columns and rename maps,
then re-exports the operations as module-level functions for backwards
compatibility with existing imports.

Collections:
  games       — all scraped game logs across all seasons
  schedule    — current season games (with Rslt for completed games)
  predictions — predictions served to users
  results     — actual outcomes vs predictions
  edges       — edge opportunities surfaced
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

# Per-player per-game box scores + per-team starting-goalie rows, for the
# injury/availability adjustment (the web app reads these to build player Elo
# values; the scraper/refresh writes them).
PLAYER_BOX_COLLECTION = "nhl_player_box"
GOALIE_STARTS_COLLECTION = "nhl_goalie_starts"

# Precomputed per-player Elo value table (skaters + goalies) — the small
# "template" the web app reads at predict time instead of recomputing from the
# raw box scores. Columns: Player, Team, GP, Elo, Pos.
PLAYER_VALUES_COLLECTION = "nhl_player_values"

# Stat columns that must be stored as floats, not strings
NUMERIC_COLS = {
    "gf", "ga", "sog", "pim", "ppg", "ppo", "shg",
    "sog_opp", "pim_opp", "ppg_opp", "ppo_opp", "shg_opp",
    "fow", "fol", "fopct", "cf", "ca", "cfpct",
    "ff", "fa", "ffpct", "ozspct", "pdo",
    "season", "gp",
}

TRAINING_RENAME = {
    "date": "Date", "home_away": "Home_Away", "opp": "Opp",
    "rslt": "Rslt", "gf": "GF", "ga": "GA", "ot": "OT",
    "sog": "SOG", "pim": "PIM", "ppg": "PPG", "ppo": "PPO", "shg": "SHG",
    "sog_opp": "SOG_OPP", "pim_opp": "PIM_OPP", "ppg_opp": "PPG_OPP",
    "ppo_opp": "PPO_OPP", "shg_opp": "SHG_OPP",
    "fow": "FOW", "fol": "FOL", "fopct": "FO%",
    "cf": "CF", "ca": "CA", "cfpct": "CF%",
    "ff": "FF", "fa": "FA", "ffpct": "FF%",
    "ozspct": "oZS%", "pdo": "PDO",
    "season": "Season", "team": "Team",
}

SCHEDULE_RENAME = {
    "date": "Date", "time": "Time", "home_away": "Home_Away",
    "opponent": "Opponent", "season": "Season", "team": "Team",
    "gp": "GP", "rslt": "Rslt", "gf": "GF", "ga": "GA",
}

db = BaseDatabase(
    db_name="nhl_predictor",
    collections=COLLECTIONS,
    numeric_cols=NUMERIC_COLS,
    training_rename=TRAINING_RENAME,
    schedule_rename=SCHEDULE_RENAME,
)

# -- module-level API (function-style access, not db.method) ----------
def get_game_keys() -> set[tuple[str, str]]:
    """Every stored ("YYYY-MM-DD", TEAM) pair in the games collection.

    The weekly refresh runs on an ephemeral CI runner, so the NHL scraper's on-disk
    cache is always empty and it would re-reconstruct the entire season (~2 API
    calls per game) every run. Seeding the skip-list from MongoDB instead makes
    the refresh incremental. Deliberately unfiltered by season: the collection
    holds both 4-digit and 8-digit season formats, and (date, team) is
    unambiguous regardless.
    """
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


def upsert_player_box(df: pd.DataFrame) -> int:
    """Upsert per-skater per-game box rows, keyed by (Date, Team, Player)."""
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


def upsert_goalie_starts(df: pd.DataFrame) -> int:
    """Upsert per-team starting-goalie rows, keyed by (Date, Team)."""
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
    return db._bulk_write_chunks(GOALIE_STARTS_COLLECTION, ops)


def get_goalie_starts() -> pd.DataFrame:
    conn = db.get_db()
    if conn is None:
        return pd.DataFrame()
    rows = pd.DataFrame(list(conn[GOALIE_STARTS_COLLECTION].find({}, {"_id": 0})))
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
