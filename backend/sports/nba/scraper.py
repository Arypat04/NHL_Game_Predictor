"""
NBA Scraper (ESPN public JSON)
------------------------------
Collects NBA data from ESPN's public scoreboard API — no scraping, no key. Same
two CSVs / MongoDB collections as the other sports:

  - nba_matches_train.csv    (training window: Date/Team/Opp/PTS/PTS_OPP/Rslt/Season)
  - nba_matches_current.csv  (current season schedule + results)

The NBA feed has no "weeks", so a season is enumerated from the scoreboard's own
`leagues[0].calendar` (every game-date of the season), then one scoreboard call
per date. `seasontype` 2 = regular season, 3 = playoffs; preseason (type 1) is
never requested, so exhibition games are excluded. Querying a date with
seasontype=2 returns only that date's regular-season games (empty on playoff /
preseason dates), so the two passes never double-count.

NBA season label = the END year (the 2023-24 season = label 2024), matching
seasons.py. Tip-off timestamps are UTC (evening ET → next UTC day), so they're
localized to US/Eastern before the game date is assigned.
"""

import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from dotenv import load_dotenv

from nba_teams import ABBREV_TO_NAME, RELOCATION_MAP, VALID_ABBREVS
from seasons import current_season, training_seasons

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "../data")
TRAIN_CSV   = os.path.join(DATA_DIR, "nba_matches_train.csv")
CURRENT_CSV = os.path.join(DATA_DIR, "nba_matches_current.csv")
load_dotenv(os.path.join(BASE_DIR, "../.env"))

SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
ET = ZoneInfo("America/New_York")

REG, POST = 2, 3           # ESPN seasontype values (preseason = 1, never requested)
HTTP_RETRIES = 3

TRAINING_SEASONS = training_seasons("nba")
CURRENT_SEASON   = current_season("nba")


# ---------------------------------------------------------------------------
# HTTP + parsing helpers
# ---------------------------------------------------------------------------

def api_get(params: dict) -> dict | None:
    for attempt in range(HTTP_RETRIES):
        try:
            r = requests.get(SCOREBOARD, params=params, headers=HEADERS, timeout=15)
            if r.status_code == 200:
                return r.json()
            print(f"  ⚠ {r.status_code}: {params}")
        except requests.RequestException as e:
            if attempt == HTTP_RETRIES - 1:
                print(f"  ⚠ request error {params}: {e}")
        time.sleep(1.5 * (attempt + 1))
    return None


def norm(abbrev: str) -> str:
    return RELOCATION_MAP.get(abbrev, abbrev)


def et_date_time(iso_utc: str) -> tuple[str, str]:
    if not iso_utc:
        return "", ""
    for fmt in ("%Y-%m-%dT%H:%MZ", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            dt = datetime.strptime(iso_utc, fmt).replace(tzinfo=ZoneInfo("UTC")).astimezone(ET)
            return dt.strftime("%Y-%m-%d"), dt.strftime("%I:%M %p").lstrip("0")
        except ValueError:
            continue
    return "", ""


def _to_int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def _parse_event(ev: dict) -> dict | None:
    # Keep only regular-season (2) and playoff (3) games — drop preseason (1) and
    # all-star (other). ESPN ignores the seasontype request param on date queries,
    # so each event's own season.type is the reliable filter.
    if ev.get("season", {}).get("type") not in (REG, POST):
        return None
    comp = ev["competitions"][0]
    status = comp["status"]["type"]
    teams = {c["homeAway"]: c for c in comp["competitors"]}
    home, away = teams.get("home"), teams.get("away")
    if not (home and away):
        return None
    home_ab = norm(home["team"]["abbreviation"])
    away_ab = norm(away["team"]["abbreviation"])
    if home_ab not in VALID_ABBREVS or away_ab not in VALID_ABBREVS:
        return None   # all-star / non-NBA event

    date_et, time_et = et_date_time(ev.get("date", ""))
    return {
        "date": date_et, "time": time_et,
        "home": home_ab, "away": away_ab,
        "home_score": _to_int(home.get("score")),
        "away_score": _to_int(away.get("score")),
        "completed": bool(status.get("completed")), "state": status.get("state", ""),
    }


def _result(gf, ga) -> str | None:
    if gf is None or ga is None:
        return None
    return "W" if gf > ga else "L"   # basketball has no ties


# ---------------------------------------------------------------------------
# Season enumeration (via the scoreboard calendar)
# ---------------------------------------------------------------------------

def _calendar(label: int) -> list[str]:
    """Every game-date (YYYYMMDD) of a season — from the scoreboard's own
    calendar (one call), seeded with a mid-November date in that season."""
    js = api_get({"dates": f"{label - 1}1115"})
    if not js:
        return []
    cal = js.get("leagues", [{}])[0].get("calendar") or []
    out = []
    for entry in cal:
        s = entry if isinstance(entry, str) else entry.get("startDate", "")
        if len(s) >= 10:
            out.append(s[:10].replace("-", ""))
    return sorted(set(out))


def enumerate_games(label: int) -> list[dict]:
    """Every regular-season + playoff game of a season as flat dicts. One
    scoreboard call per calendar date; preseason is filtered in _parse_event."""
    games: list[dict] = []
    seen: set[tuple] = set()
    for d in _calendar(label):
        js = api_get({"dates": d})
        if not js:
            continue
        for ev in js.get("events", []):
            g = _parse_event(ev)
            if not g:
                continue
            key = (g["date"], g["home"], g["away"])
            if key in seen:
                continue
            seen.add(key)
            games.append(g)
    return games


def _two_rows(g: dict, label: int) -> list[dict]:
    played = g["completed"] and g["home_score"] is not None and g["away_score"] is not None
    rows = []
    for team, opp, ha, pf, pa in (
        (g["home"], g["away"], "Home", g["home_score"], g["away_score"]),
        (g["away"], g["home"], "Away", g["away_score"], g["home_score"]),
    ):
        rows.append({
            "Date": g["date"], "Time": g["time"], "Home_Away": ha,
            "Team": team, "Opp": opp, "Opponent": ABBREV_TO_NAME.get(opp, opp),
            "Season": label,
            "Rslt": _result(pf, pa) if played else None,
            "PTS": pf if played else None,
            "PTS_OPP": pa if played else None,
        })
    return rows


def scrape_season_gamelogs(label: int) -> pd.DataFrame:
    rows = []
    for g in enumerate_games(label):
        if g["completed"] and g["home_score"] is not None:
            rows.extend(_two_rows(g, label))
    df = pd.DataFrame(rows)
    if not df.empty:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values(["Team", "Date"]).reset_index(drop=True)
    return df


def scrape_training_seasons(years: list[int] = TRAINING_SEASONS) -> pd.DataFrame:
    frames = []
    for year in years:
        print(f"\nScraping {year}...")
        df = scrape_season_gamelogs(year)
        if not df.empty:
            frames.append(df)
            print(f"  ✓ {year}: {len(df)} rows ({len(df) // 2} games), {df['Team'].nunique()} teams")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_current_season(label: int = CURRENT_SEASON) -> pd.DataFrame:
    rows = []
    for g in enumerate_games(label):
        rows.extend(_two_rows(g, label))
    df = pd.DataFrame(rows)
    if not df.empty:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values(["Team", "Date"]).reset_index(drop=True)
        df.insert(0, "GP", df.groupby("Team").cumcount() + 1)
    return df


build_schedule_df = build_current_season


# ---------------------------------------------------------------------------
# Result generation (predictions vs actual outcomes → MongoDB)
# ---------------------------------------------------------------------------

def generate_results(current_df: pd.DataFrame) -> None:
    if not os.getenv("MONGODB_URI"):
        return
    try:
        from nba_database import log_results, get_db
        if get_db() is None:
            return
    except Exception as e:
        print(f"  ⚠ Could not connect to MongoDB for results: {e}")
        return
    try:
        from nba_predictor import NBAPredictor
        predictor = NBAPredictor()
    except Exception as e:
        print(f"  ⚠ Could not load predictor: {e}")
        return

    completed = current_df.dropna(subset=["Rslt"]).copy()
    completed = completed[completed["Home_Away"] == "Home"]
    completed["Date"] = pd.to_datetime(completed["Date"])
    completed["PTS"] = pd.to_numeric(completed["PTS"], errors="coerce")
    completed["PTS_OPP"] = pd.to_numeric(completed["PTS_OPP"], errors="coerce")

    dates = sorted(completed["Date"].dt.strftime("%Y-%m-%d").unique().tolist())
    print(f"\n  Generating results for {len(dates)} completed game dates...")
    total_games = total_correct = 0

    for date_str in dates:
        predictions_df = predictor.predict_date(date_str)
        if predictions_df is None:
            continue
        pred_lookup = {"_".join(sorted([r["Home"], r["Away"]])): r
                       for _, r in predictions_df.iterrows()}
        results = []
        for _, g in completed[completed["Date"].dt.strftime("%Y-%m-%d") == date_str].iterrows():
            home, away, rslt = g["Team"], g["Opp"], g["Rslt"]
            if rslt not in ("W", "L"):
                continue
            pred = pred_lookup.get("_".join(sorted([home, away])))
            if pred is None:
                continue
            actual_winner = home if rslt == "W" else away
            correct = actual_winner == pred["Predicted_Winner"]
            results.append({
                "Time":             pred["Time"],
                "Status":           "Final",
                "Away":             away,
                "Home":             home,
                "Away_Score":       int(g["PTS_OPP"]) if pd.notna(g["PTS_OPP"]) else 0,
                "Home_Score":       int(g["PTS"]) if pd.notna(g["PTS"]) else 0,
                "Actual_Winner":    actual_winner,
                "Predicted_Winner": pred["Predicted_Winner"],
                "Home_Win_Prob":    pred["Home_Win_Prob"],
                "Away_Win_Prob":    pred["Away_Win_Prob"],
                "Correct":          correct,
            })
            total_games += 1
            total_correct += int(correct)
        if results:
            log_results(date_str, results)

    if total_games:
        print(f"  ✓ Results stored: {total_games:,} games, {total_correct / total_games:.1%} accuracy")
    else:
        print("  ⚠ No results could be generated")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)

    print(f"=== Scraping NBA training seasons {TRAINING_SEASONS[0]}–{TRAINING_SEASONS[-1]} (ESPN) ===")
    training_df = scrape_training_seasons()
    if not training_df.empty:
        training_df.to_csv(TRAIN_CSV, index=False)
        print(f"\n✓ Saved {TRAIN_CSV} ({len(training_df):,} rows, {training_df['Team'].nunique()} teams)")
        if os.getenv("MONGODB_URI"):
            try:
                from nba_database import upsert_games
                print(f"  ✓ MongoDB games: {upsert_games(training_df):,} rows upserted")
            except Exception as e:
                print(f"  ⚠ MongoDB write failed: {e}")

    print(f"\n=== Scraping current season ({CURRENT_SEASON}) (ESPN) ===")
    current_df = build_current_season()
    if not current_df.empty:
        current_df.to_csv(CURRENT_CSV, index=False)
        completed = current_df["Rslt"].notna().sum()
        print(f"✓ Saved {CURRENT_CSV} ({len(current_df):,} rows, {completed} completed)")
        if os.getenv("MONGODB_URI"):
            try:
                from nba_database import upsert_games, upsert_schedule
                done = current_df[current_df["Rslt"].notna()]
                if not done.empty:
                    print(f"  ✓ MongoDB games (current): {upsert_games(done):,} rows upserted")
                print(f"  ✓ MongoDB schedule: {upsert_schedule(current_df):,} rows upserted")
            except Exception as e:
                print(f"  ⚠ MongoDB write failed: {e}")
        S_results = current_df
        print("\n=== Generating results ===")
        try:
            generate_results(S_results)
        except Exception as e:
            print(f"  ⚠ Result generation skipped: {e}")

    print("\n=== Done ===")


if __name__ == "__main__":
    main()
