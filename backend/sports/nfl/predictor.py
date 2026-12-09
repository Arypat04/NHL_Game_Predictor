"""
NFL Game Predictor — Elo rating model.

Predicts P(home win) from team Elo ratings (home-field bump + margin-of-victory
multiplier), the same engine the NHL and MLB predictors use (see elo.py). NFL is
the sport Elo was originally made famous on (FiveThirtyEight), and it fits the
free-tier constraints perfectly: a dict of floats rebuilt in one cheap pass over
completed games — no training, no model file, no Mongo model cache.

Scores are points (PF/PA). The margin-of-victory multiplier is on; the rest
adjustment is OFF for the baseline — NFL's weekly cadence (with Thursday games
and byes) doesn't fit the NHL days-of-rest formula, so a proper NFL rest/bye
term is a later tuning pass, not a baseline guess.

Ratings are rebuilt as-of each prediction date (only games strictly before it),
so a prediction never sees its own result. Output schema matches the other
sports, so main.py, /results, /edges and the frontend are unaffected.

Data: MongoDB first, CSV fallback.
"""

import os
import warnings

import pandas as pd

import elo
from .. import explain
from .teams import TEAM_NAME_TO_ABBREV
from seasons import TRAIN_WINDOW
from paths import DATA_DIR

warnings.filterwarnings("ignore")

TRAIN_CSV    = os.path.join(DATA_DIR, "nfl_matches_train.csv")
SCHEDULE_CSV = os.path.join(DATA_DIR, "nfl_matches_current.csv")


# ---------------------------------------------------------------------------
# Data loading (MongoDB first, CSV fallback)
# ---------------------------------------------------------------------------

def _load_team_data() -> pd.DataFrame:
    df = None
    if os.getenv("MONGODB_URI"):
        try:
            from .database import get_training_data
            loaded = get_training_data()
            if not loaded.empty:
                print(f"  Loaded {len(loaded):,} team-game rows from MongoDB")
                df = loaded
        except Exception as e:
            print(f"  ⚠ MongoDB load failed: {e} — falling back to CSV")
    if df is None:
        print("  Loading team-game data from CSV...")
        df = pd.read_csv(TRAIN_CSV)
        df["Date"] = pd.to_datetime(df["Date"])
        try:
            cur = pd.read_csv(SCHEDULE_CSV)
            cur["Date"] = pd.to_datetime(cur["Date"])
            cur = cur.dropna(subset=["Rslt"])
            if not cur.empty:
                df = pd.concat([df, cur], ignore_index=True)
        except Exception:
            pass

    df = df.copy()
    df["Season"] = df["Season"].apply(elo.normalize_season)
    before = len(df)
    df = df.sort_values(["Team", "Date"]).drop_duplicates(subset=["Team", "Date"], keep="first")
    if before != len(df):
        print(f"  Dropped {before - len(df):,} duplicate team-game rows")

    cur = int(df["Season"].max())
    return df[df["Season"].between(cur - TRAIN_WINDOW, cur)].copy()


def _load_schedule_data() -> pd.DataFrame:
    if os.getenv("MONGODB_URI"):
        try:
            from .database import get_schedule_df
            df = get_schedule_df()
            if not df.empty:
                return df
        except Exception:
            pass
    df = pd.read_csv(SCHEDULE_CSV)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


# ---------------------------------------------------------------------------
# NFLPredictor
# ---------------------------------------------------------------------------

class NFLPredictor:
    def __init__(self):
        self._results: pd.DataFrame  = pd.DataFrame()
        self._schedule: pd.DataFrame = pd.DataFrame()
        self._lineup = None            # live QB-injury provider, built on demand
        self._load()

    def _lineup_provider(self):
        """Lazily build the live starting-QB injury provider (one ESPN fetch +
        the QB-value profiles). Built only when a future slate needs it, so the
        historical result backfill never touches the live feed."""
        if self._lineup is None:
            from .lineup import NFLLineup
            self._lineup = NFLLineup(results=self._results)
        return self._lineup

    def _lineup_adj(self, home: str, away: str, target: pd.Timestamp) -> tuple[float, float]:
        """QB lineup adjustment in Elo points for (home, away) on `target`.
        Applies ONLY to today/future games — the injury feed describes the
        present, so applying it to a past date would be both wrong and leaky.
        Falls back to (0, 0) on any missing data (team-only Elo)."""
        if target.normalize() < pd.Timestamp.now().normalize():
            return (0.0, 0.0)
        try:
            return self._lineup_provider().adj(home, away)
        except Exception:
            return (0.0, 0.0)

    def _lineup_factors(self, home: str, away: str, target: pd.Timestamp) -> dict:
        """Itemized lineup factors for the /explain breakdown. Future games only
        (same current-only reason as _lineup_adj); {} otherwise. Never raises."""
        if target.normalize() < pd.Timestamp.now().normalize():
            return {}
        try:
            return self._lineup_provider().factors(home, away)
        except Exception:
            return {}

    def explain_date(self, date_str: str) -> list[dict] | None:
        """Per-game 'why' breakdown: base (form-only) vs final (lineup-adjusted)
        win probability plus the itemized lineup factors. Mirrors predict_date's
        as-of, no-leakage model fit."""
        try:
            target = (pd.Timestamp.now().normalize() if date_str.lower() == "today"
                      else pd.to_datetime(date_str))
        except Exception:
            return None

        games = self._schedule[(self._schedule["Date"] == target) &
                               (self._schedule["Home_Away"] == "Home")].copy()
        if games.empty:
            return None

        model = elo.Elo.for_sport("nfl").fit(self._results[self._results["Date"] < target])

        rows = []
        for _, g in games.iterrows():
            home = g["Team"]
            away = g.get("Opp_abbrev") or TEAM_NAME_TO_ABBREV.get(g.get("Opp", ""))
            if not away:
                continue
            base = model.prob_home(home, away, home_adj=0.0, away_adj=0.0)
            adj_home, adj_away = self._lineup_adj(home, away, target)
            final = model.prob_home(home, away, home_adj=adj_home, away_adj=adj_away)
            rows.append(explain.build_game_explain(
                home=home, away=away, time=g.get("Time", ""),
                base_home_p=base, final_home_p=final,
                factors=self._lineup_factors(home, away, target)))

        rows.sort(key=lambda r: r.get("Time") or "")
        return rows or None

    def _lineup_note(self, home: str, away: str, target: pd.Timestamp) -> str | None:
        """UI note about a QB situation in this game, e.g. 'PHI: QB Out', or None.
        Future games only (same reason as _lineup_adj)."""
        if target.normalize() < pd.Timestamp.now().normalize():
            return None
        try:
            prov = self._lineup_provider()
            parts = [f"{t}: {n}" for t, n in ((home, prov.note(home)), (away, prov.note(away))) if n]
            return "  ".join(parts) if parts else None
        except Exception:
            return None

    def _load(self) -> None:
        team = _load_team_data()
        self._results = elo.results_frame(team, score_cols=("PF", "PA"))
        print(f"✓ Elo ready - {len(self._results):,} completed games "
              f"(seasons {self._results['Season'].min()}-{self._results['Season'].max()}).\n")
        self._load_schedule()

    def _load_schedule(self) -> None:
        schedule = _load_schedule_data()
        schedule["Date"] = pd.to_datetime(schedule["Date"])
        opp_col = "Opponent" if "Opponent" in schedule.columns else "Opp"
        schedule["Opp_abbrev"] = schedule[opp_col].map(TEAM_NAME_TO_ABBREV)
        self._schedule = schedule

    # -- prediction ---------------------------------------------------------

    def predict_date(self, date_str: str) -> pd.DataFrame | None:
        if date_str.lower() == "today":
            target = pd.Timestamp.now().normalize()
        else:
            try:
                target = pd.to_datetime(date_str)
            except Exception:
                print(f"Invalid date format '{date_str}'.")
                return None

        games = self._schedule[(self._schedule["Date"] == target) &
                               (self._schedule["Home_Away"] == "Home")].copy()
        if games.empty:
            print(f"No games scheduled for {target.date()}.")
            return None

        model = elo.Elo.for_sport("nfl").fit(self._results[self._results["Date"] < target])

        rows = []
        for _, g in games.iterrows():
            home = g["Team"]
            away = g.get("Opp_abbrev") or TEAM_NAME_TO_ABBREV.get(g.get("Opp", ""))
            if not away:
                continue
            adj_home, adj_away = self._lineup_adj(home, away, target)
            p = model.prob_home(home, away, home_adj=adj_home, away_adj=adj_away)
            note = self._lineup_note(home, away, target)
            rows.append({
                "Time":             g.get("Time", ""),
                "Away":             away,
                "Home":             home,
                "Predicted_Winner": home if p > 0.5 else away,
                "Home_Win_Prob":    p,
                "Away_Win_Prob":    1 - p,
                "Confidence":       max(p, 1 - p),
                "Lineup_Note":      note,
            })

        if not rows:
            return None
        out = pd.DataFrame(rows).sort_values("Time").reset_index(drop=True)
        # Lineup_Note is None when nothing is flagged; an all-None column is coerced
        # to float NaN, which is not JSON-compliant and 500s the API response. Keep
        # it as object/None so it serializes to null.
        if "Lineup_Note" in out.columns:
            out["Lineup_Note"] = out["Lineup_Note"].astype(object).where(
                out["Lineup_Note"].notna(), None)
        return out


def predict_games(date: str = "today") -> pd.DataFrame | None:
    return NFLPredictor().predict_date(date)


if __name__ == "__main__":
    predict_games("today")
