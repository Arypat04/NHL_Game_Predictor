"""
MongoDB database layer for NBA.

Thin configuration over BaseDatabase. NBA's Elo baseline only needs scores, so
the schema is minimal: points-for / points-against and the game context. Mirrors
the other sports so main.py and the weekly refresh treat them identically.

Collections: games, schedule, results, predictions, edges.
"""

from base_database import BaseDatabase

COLLECTIONS = {
    "games":       "games",
    "schedule":    "schedule",
    "results":     "results",
    "predictions": "predictions",
    "edges":       "edges",
}

NUMERIC_COLS = {"pts", "pts_opp", "season", "gp"}

TRAINING_RENAME = {
    "date": "Date", "home_away": "Home_Away", "opp": "Opp",
    "rslt": "Rslt", "pts": "PTS", "pts_opp": "PTS_OPP",
    "season": "Season", "team": "Team",
}

SCHEDULE_RENAME = {
    "date": "Date", "time": "Time", "home_away": "Home_Away",
    "opponent": "Opponent", "season": "Season", "team": "Team",
    "gp": "GP", "rslt": "Rslt", "pts": "PTS", "pts_opp": "PTS_OPP",
}

db = BaseDatabase(
    db_name="nba_predictor",
    collections=COLLECTIONS,
    numeric_cols=NUMERIC_COLS,
    training_rename=TRAINING_RENAME,
    schedule_rename=SCHEDULE_RENAME,
)

# -- module-level API (preserves `from nba_database import ...`) --------------
def get_game_keys() -> set[tuple[str, str]]:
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
