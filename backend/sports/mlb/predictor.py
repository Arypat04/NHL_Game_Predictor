"""
MLB Game Predictor — Elo rating model (clean core, no pitchers).

Predicts P(home win) from team Elo ratings (home-field bump included). This
replaced the RandomForest model (team offense rolling + both starting pitchers'
form): an out-of-sample test showed a plain team Elo already ties that stack —
even though the old model had the starting-pitcher signal and Elo has no features
at all. So we start from a clean team-only Elo and can add a starting-pitcher
rating adjustment back on top later, measuring whether it actually helps.

Like the NHL predictor, this is structurally cheap: Elo is a dict of floats
rebuilt in one pass over completed games, so there's no training, no pickled
model, no MongoDB model cache, and — unlike the old MLB model — no startup
collection of thousands of starting-pitcher API calls. Warmup just loads game
results and the schedule.

Ratings are rebuilt as-of each prediction date (only games strictly before it).
Output schema is unchanged. See elo.py for the engine.

Data: MongoDB first, CSV fallback.
"""

import os
import warnings

import pandas as pd

import elo
from .. import explain
from seasons import TRAIN_WINDOW
from paths import DATA_DIR

warnings.filterwarnings("ignore")

TRAIN_CSV    = os.path.join(DATA_DIR, "mlb_matches_train.csv")
SCHEDULE_CSV = os.path.join(DATA_DIR, "mlb_matches_current.csv")


def _load_team_data() -> pd.DataFrame:
    """All team-game logs (training seasons + current-season completed games),
    trimmed to the rolling window — the source for building Elo ratings."""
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
        # include current-season completed games for up-to-date ratings
        try:
            cur = pd.read_csv(SCHEDULE_CSV)
            cur["Date"] = pd.to_datetime(cur["Date"])
            cur = cur.dropna(subset=["Rslt"])
            if not cur.empty:
                df = pd.concat([df, cur], ignore_index=True)
        except Exception:
            pass

    # One row per (Team, Date) — MongoDB accumulated the same game under two
    # season formats, so dedup after normalizing the label.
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
# MLBPredictor
# ---------------------------------------------------------------------------

class MLBPredictor:
    def __init__(self):
        self._results: pd.DataFrame  = pd.DataFrame()
        self._schedule: pd.DataFrame = pd.DataFrame()
        self._lineup = None            # live injury/availability provider, built on demand
        self._load()

    def _lineup_provider(self):
        """Lazily build the live injury provider (hitter Elo values + one ESPN
        fetch). Built only when a future slate needs it, so the historical result
        backfill never touches the live feed."""
        if self._lineup is None:
            from .lineup import MLBLineup
            self._lineup = MLBLineup(results=self._results)
        return self._lineup

    def _lineup_adj(self, home: str, away: str, target: pd.Timestamp) -> tuple[float, float]:
        """Lineup adjustment in Elo points for (home, away) on `target` — the
        probable starting-pitcher quality delta (+ dormant hitter term). Applies
        ONLY to today/future games (the probable-starter feed is current-only).
        Falls back to (0, 0) on any missing data (team-only Elo)."""
        if target.normalize() < pd.Timestamp.now().normalize():
            return (0.0, 0.0)
        try:
            return self._lineup_provider().adj(home, away, target.strftime("%Y-%m-%d"))
        except Exception:
            return (0.0, 0.0)

    def _lineup_factors(self, home: str, away: str, target: pd.Timestamp) -> dict:
        """Itemized lineup factors for the /explain breakdown. Future games only
        (same current-only reason as _lineup_adj); {} otherwise. Never raises."""
        if target.normalize() < pd.Timestamp.now().normalize():
            return {}
        try:
            return self._lineup_provider().factors(home, away, target.strftime("%Y-%m-%d"))
        except Exception:
            return {}

    def explain_date(self, date_str: str) -> list[dict] | None:
        """Per-game 'why' breakdown: base (form-only) vs final (lineup-adjusted)
        win probability plus the itemized lineup factors (the probable starting
        pitchers). Mirrors predict_date's as-of, no-leakage model fit."""
        try:
            target = (pd.Timestamp.now().normalize() if date_str.lower() == "today"
                      else pd.to_datetime(date_str))
        except Exception:
            return None

        games = self._schedule[(self._schedule["Date"] == target) &
                               (self._schedule["Home_Away"] == "Home")].copy()
        if games.empty:
            return None

        model = elo.Elo.for_sport("mlb").fit(self._results[self._results["Date"] < target])

        rows = []
        for _, g in games.iterrows():
            home, away = g["Team"], g["Opp"]
            if not home or not away:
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
        """UI note about this game's lineup, e.g. 'LAD: Skubal SP+', or None.
        Future games only (same reason as _lineup_adj)."""
        if target.normalize() < pd.Timestamp.now().normalize():
            return None
        try:
            prov = self._lineup_provider()
            d = target.strftime("%Y-%m-%d")
            parts = [f"{t}: {n}" for t, n in
                     ((home, prov.note(home, d)), (away, prov.note(away, d))) if n]
            return "  ".join(parts) if parts else None
        except Exception:
            return None

    def _load(self) -> None:
        team = _load_team_data()
        self._results = elo.results_frame(team, score_cols=("R", "RA"))
        print(f"✓ Elo ready - {len(self._results):,} completed games "
              f"(seasons {self._results['Season'].min()}-{self._results['Season'].max()}).\n")
        self._load_schedule()

    def _load_schedule(self) -> None:
        schedule = _load_schedule_data()
        schedule["Date"] = pd.to_datetime(schedule["Date"])
        self._schedule = schedule

    # -- prediction ---------------------------------------------------------

    def predict_date(self, date_str: str) -> pd.DataFrame | None:
        if date_str.lower() == "today":
            target = pd.Timestamp.now().normalize()
        else:
            try:
                target = pd.to_datetime(date_str)
            except Exception:
                print(f"Invalid date: {date_str}")
                return None

        games = self._schedule[(self._schedule["Date"] == target) &
                               (self._schedule["Home_Away"] == "Home")].copy()
        if games.empty:
            print(f"No games scheduled for {target.date()}.")
            return None

        # ratings from games strictly before the target date (no leakage)
        model = elo.Elo.for_sport("mlb").fit(self._results[self._results["Date"] < target])

        rows = []
        for _, g in games.iterrows():
            home, away = g["Team"], g["Opp"]
            if not home or not away:
                continue
            adj_home, adj_away = self._lineup_adj(home, away, target)
            p = model.prob_home(home, away, home_adj=adj_home, away_adj=adj_away)
            rows.append({
                "Time":             g.get("Time", ""),
                "Away":             away,
                "Home":             home,
                "Predicted_Winner": home if p >= 0.5 else away,
                "Home_Win_Prob":    p,
                "Away_Win_Prob":    1 - p,
                "Confidence":       max(p, 1 - p),
                "Lineup_Note":      self._lineup_note(home, away, target),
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
    return MLBPredictor().predict_date(date)


if __name__ == "__main__":
    predict_games("today")
