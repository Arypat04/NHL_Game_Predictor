"""
NFL Scraper (ESPN public JSON)
------------------------------
Collects NFL data from ESPN's public scoreboard API — no website scraping, no
key. Produces two CSVs / MongoDB collections, same shape as the other sports:

  - nfl_matches_train.csv    (training window: Date/Team/Opp/PF/PA/Rslt/Season)
  - nfl_matches_current.csv  (current season schedule + results)

Data source (free, no key):
  - site.api.espn.com/.../football/nfl/scoreboard?dates=<season>&seasontype=<t>&week=<n>
    → one call returns every game of that week: teams, final scores, kickoff
      time (UTC), and a status (pre / in / post + a `completed` flag).

The Elo baseline only needs final scores (+ margin for the MOV multiplier) and
dates (for scheduling / future rest tuning), so there is no play-by-play to
reconstruct — each week is a single request. `seasontype` 2 = regular season
(up to 18 weeks), 3 = playoffs. Non-NFL teams (the Pro Bowl's AFC/NFC rosters)
are dropped automatically because their abbreviations aren't in VALID_ABBREVS.

NFL season label = the START year (the 2023 season = label 2023), matching
seasons.py. Kickoff timestamps are UTC; they're localized to US/Eastern before
the game date is assigned, so a late Monday-night game stays on its real date.
"""

import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from dotenv import load_dotenv

from .teams import ABBREV_TO_NAME, RELOCATION_MAP, VALID_ABBREVS
from seasons import current_season, training_seasons
from paths import DATA_DIR, ENV_PATH

TRAIN_CSV   = os.path.join(DATA_DIR, "nfl_matches_train.csv")
CURRENT_CSV = os.path.join(DATA_DIR, "nfl_matches_current.csv")
load_dotenv(ENV_PATH)

SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
ET = ZoneInfo("America/New_York")

REG, POST = 2, 3           # ESPN seasontype values
REG_WEEKS, POST_WEEKS = 18, 5
HTTP_RETRIES = 3

TRAINING_SEASONS = training_seasons("nfl")
CURRENT_SEASON   = current_season("nfl")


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
    """ESPN UTC timestamp → (YYYY-MM-DD, '7:30 PM') in US/Eastern."""
    if not iso_utc:
        return "", ""
    for fmt in ("%Y-%m-%dT%H:%MZ", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            dt = datetime.strptime(iso_utc, fmt).replace(tzinfo=ZoneInfo("UTC")).astimezone(ET)
            return dt.strftime("%Y-%m-%d"), dt.strftime("%I:%M %p").lstrip("0")
        except ValueError:
            continue
    return "", ""


def _parse_event(ev: dict) -> dict | None:
    """One ESPN event → a flat game dict, or None if it isn't a real NFL game
    (e.g. the Pro Bowl, whose teams aren't in VALID_ABBREVS)."""
    comp = ev["competitions"][0]
    status = comp["status"]["type"]
    teams = {c["homeAway"]: c for c in comp["competitors"]}
    home, away = teams.get("home"), teams.get("away")
    if not (home and away):
        return None
    home_ab = norm(home["team"]["abbreviation"])
    away_ab = norm(away["team"]["abbreviation"])
    if home_ab not in VALID_ABBREVS or away_ab not in VALID_ABBREVS:
        return None   # Pro Bowl / all-star / non-NFL event

    date_et, time_et = et_date_time(ev.get("date", ""))
    hs = _to_int(home.get("score"))
    as_ = _to_int(away.get("score"))
    completed = bool(status.get("completed"))
    return {
        "event_id": ev.get("id"),
        "date": date_et, "time": time_et,
        "home": home_ab, "away": away_ab,
        "home_score": hs, "away_score": as_,
        "completed": completed, "state": status.get("state", ""),
    }


def _to_int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def _result(gf, ga) -> str | None:
    if gf is None or ga is None:
        return None
    return "W" if gf > ga else ("L" if gf < ga else "T")


# ---------------------------------------------------------------------------
# Season enumeration
# ---------------------------------------------------------------------------

def enumerate_games(label: int) -> list[dict]:
    """Every NFL game of a season (regular + playoffs) as flat dicts."""
    games: list[dict] = []
    for stype, nweeks in ((REG, REG_WEEKS), (POST, POST_WEEKS)):
        for wk in range(1, nweeks + 1):
            js = api_get({"dates": label, "seasontype": stype, "week": wk})
            if not js:
                continue
            for ev in js.get("events", []):
                g = _parse_event(ev)
                if g:
                    games.append(g)
    return games


def _two_rows(g: dict, label: int, schedule_only: bool = False) -> list[dict]:
    """A game dict → one row per team (training/schedule schema). When a game is
    played, each row carries that team's points-for/against and W/L/T."""
    played = g["completed"] and g["home_score"] is not None and g["away_score"] is not None
    rows = []
    for team, opp, ha, pf, pa in (
        (g["home"], g["away"], "Home", g["home_score"], g["away_score"]),
        (g["away"], g["home"], "Away", g["away_score"], g["home_score"]),
    ):
        row = {
            "Date": g["date"], "Time": g["time"], "Home_Away": ha,
            "Team": team, "Opp": opp, "Opponent": ABBREV_TO_NAME.get(opp, opp),
            "Season": label,
            "Rslt": _result(pf, pa) if played else None,
            "PF": pf if played else None,
            "PA": pa if played else None,
        }
        rows.append(row)
    return rows


def scrape_season_gamelogs(label: int) -> pd.DataFrame:
    """Completed games of a season, training schema (two rows per game)."""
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
    """Current season: completed games (with scores) + schedule-only rows for
    upcoming games (for the prediction game list)."""
    rows = []
    for g in enumerate_games(label):
        rows.extend(_two_rows(g, label))
    df = pd.DataFrame(rows)
    if not df.empty:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values(["Team", "Date"]).reset_index(drop=True)
        df.insert(0, "GP", df.groupby("Team").cumcount() + 1)
    return df


# build_schedule_df is an alias: the current-season frame already carries both
# the schedule (future rows, Rslt=None) and results (completed rows).
build_schedule_df = build_current_season


# ---------------------------------------------------------------------------
# Starting-QB capture (for the lineup-aware predictor, sports/nfl/qb_value.py)
# ---------------------------------------------------------------------------
# Each completed game's boxscore passing leader (first athlete = most attempts =
# the de-facto starter) + that game's passer rating. One /summary call per game,
# so a full backfill is ~1 call/game — the weekly refresh only fetches the few
# new games of the current season. Falls back silently (QB stays unknown → the
# predictor uses team-only Elo for that game).

SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary"
QB_STARTS_CSV = os.path.join(DATA_DIR, "nfl_qb_starts.csv")
QB_WORKERS = 8


def _summary_get(event_id: str) -> dict | None:
    for attempt in range(HTTP_RETRIES):
        try:
            r = requests.get(SUMMARY, params={"event": event_id},
                             headers=HEADERS, timeout=20)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(1.0 * (attempt + 1))
    return None


def _pass_attempts(c_att) -> int:
    try:
        return int(str(c_att).split("/")[1])
    except (IndexError, ValueError):
        return 0


def starting_qbs(event_id: str, date_et: str, season: int,
                 summary: dict | None = None) -> list[dict]:
    """[{Date, Season, Team, QB, ATT, YDS, RTG}] — the starting QB per team for
    one completed game (first passing athlete = starter). `summary` may be passed
    in to avoid a re-fetch; otherwise it's fetched."""
    s = summary if summary is not None else _summary_get(event_id)
    rows = []
    for tp in (s or {}).get("boxscore", {}).get("players", []):
        team = norm(tp.get("team", {}).get("abbreviation", ""))
        if team not in VALID_ABBREVS:
            continue
        for stat in tp.get("statistics", []):
            if stat.get("name") != "passing":
                continue
            athletes = stat.get("athletes", [])
            if not athletes:
                continue
            labels = stat.get("labels", [])
            vals = dict(zip(labels, athletes[0].get("stats", [])))
            rows.append({
                "Date": date_et, "Season": season, "Team": team,
                "QB": athletes[0].get("athlete", {}).get("displayName"),
                "ATT": _pass_attempts(vals.get("C/ATT", "")),
                "YDS": _to_int(vals.get("YDS")),
                "RTG": vals.get("RTG"),
            })
    return rows


def scrape_qb_starts(seasons: list[int], max_workers: int = QB_WORKERS) -> pd.DataFrame:
    """Starting QB + passer rating per team-game across `seasons`. Enumerates the
    scoreboard (keeping event ids), then fetches each completed game's summary
    concurrently. Returns a DataFrame (Date/Season/Team/QB/ATT/YDS/RTG)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    events = []
    for label in seasons:
        season_events = [(g["event_id"], g["date"], label)
                         for g in enumerate_games(label)
                         if g["completed"] and g["event_id"]]
        print(f"  {label}: {len(season_events)} completed games")
        events += season_events

    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(starting_qbs, eid, date, season): eid
                for eid, date, season in events}
        for done, fut in enumerate(as_completed(futs), 1):
            rows += fut.result()
            if done % 200 == 0:
                print(f"    {done}/{len(events)} games")

    df = pd.DataFrame(rows)
    if not df.empty:
        df["Date"] = pd.to_datetime(df["Date"])
        df["RTG"] = pd.to_numeric(df["RTG"], errors="coerce")
        df = df.sort_values(["Date", "Team"]).reset_index(drop=True)
    return df


def refresh_qb_starts(seasons: list[int] | None = None) -> pd.DataFrame:
    """Scrape QB starts for `seasons` (default: all training + current), write the
    CSV, and upsert to MongoDB when configured. Returns the DataFrame."""
    if seasons is None:
        seasons = list(TRAINING_SEASONS) + [CURRENT_SEASON]
    print(f"=== Capturing NFL starting QBs {seasons[0]}–{seasons[-1]} (ESPN) ===")
    df = scrape_qb_starts(seasons)
    if df.empty:
        print("  ⚠ No QB starts captured")
        return df
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(QB_STARTS_CSV, index=False)
    print(f"✓ Saved {QB_STARTS_CSV} ({len(df):,} team-game rows, {df['QB'].nunique()} QBs)")
    if os.getenv("MONGODB_URI"):
        try:
            from .database import upsert_qb_starts
            print(f"  ✓ MongoDB qb_starts: {upsert_qb_starts(df):,} rows upserted")
        except Exception as e:
            print(f"  ⚠ MongoDB QB write failed: {e}")
    return df


# ---------------------------------------------------------------------------
# Per-player offensive box scores (for the general injury/availability adjustment)
# ---------------------------------------------------------------------------

def _box_num(v) -> float:
    try:
        return float(str(v).replace(",", ""))
    except (TypeError, ValueError):
        return 0.0


def _box_c_att(v) -> tuple[float, float]:
    try:
        a, b = str(v).split("/")
        return _box_num(a), _box_num(b)
    except (ValueError, AttributeError):
        return 0.0, 0.0


def box_players(event_id: str, date_et: str, season: int,
                summary: dict | None = None) -> list[dict]:
    """One row per offensive player (passing/rushing/receiving) for a game."""
    from collections import defaultdict

    s = summary if summary is not None else _summary_get(event_id)
    acc: dict[str, dict] = defaultdict(lambda: defaultdict(float))
    meta: dict[str, tuple] = {}
    for tp in (s or {}).get("boxscore", {}).get("players", []):
        team = norm(tp.get("team", {}).get("abbreviation", ""))
        if team not in VALID_ABBREVS:
            continue
        for st in tp.get("statistics", []):
            cat, labels = st.get("name"), st.get("labels", [])
            for a in st.get("athletes", []):
                nm = a.get("athlete", {}).get("displayName")
                if not nm:
                    continue
                v = dict(zip(labels, a.get("stats", [])))
                meta[nm] = (team, date_et, season)
                if cat == "passing":
                    acc[nm]["pass_yds"] += _box_num(v.get("YDS"))
                    acc[nm]["pass_td"] += _box_num(v.get("TD"))
                    acc[nm]["pass_int"] += _box_num(v.get("INT"))
                    acc[nm]["pass_att"] += _box_c_att(v.get("C/ATT"))[1]
                elif cat == "rushing":
                    acc[nm]["rush_yds"] += _box_num(v.get("YDS"))
                    acc[nm]["rush_td"] += _box_num(v.get("TD"))
                    acc[nm]["rush_car"] += _box_num(v.get("CAR"))
                elif cat == "receiving":
                    acc[nm]["rec_yds"] += _box_num(v.get("YDS"))
                    acc[nm]["rec_td"] += _box_num(v.get("TD"))
                    acc[nm]["rec"] += _box_num(v.get("REC"))
    return [{"Date": meta[nm][1], "Season": meta[nm][2], "Team": meta[nm][0],
             "Player": nm, **stats} for nm, stats in acc.items()]


def scrape_player_box(seasons: list[int], max_workers: int = QB_WORKERS) -> pd.DataFrame:
    """Per-player offensive box scores across `seasons` (one DataFrame)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    events = []
    for label in seasons:
        se = [(g["event_id"], g["date"], label)
              for g in enumerate_games(label) if g["completed"] and g["event_id"]]
        print(f"  {label}: {len(se)} completed games")
        events += se
    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(box_players, eid, date, season) for eid, date, season in events]
        for done, fut in enumerate(as_completed(futs), 1):
            rows += fut.result()
            if done % 200 == 0:
                print(f"    {done}/{len(events)} games")
    df = pd.DataFrame(rows).fillna(0)
    if not df.empty:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values(["Date", "Team", "Player"]).reset_index(drop=True)
    return df


def refresh_player_box(seasons: list[int] | None = None) -> pd.DataFrame:
    """Scrape per-player box scores for `seasons` (default: current), write the
    per-season CSV, and upsert to MongoDB. Returns the combined frame."""
    seasons = seasons or [CURRENT_SEASON]
    print(f"=== Capturing NFL player box {seasons[0]}–{seasons[-1]} (ESPN) ===")
    frames = []
    for label in seasons:
        df = scrape_player_box([label])
        if df.empty:
            continue
        out_csv = os.path.join(DATA_DIR, f"nfl_player_box_{label}.csv")
        df.to_csv(out_csv, index=False)
        print(f"✓ Saved {out_csv} ({len(df):,} rows, {df['Player'].nunique()} players)")
        if os.getenv("MONGODB_URI"):
            try:
                from .database import upsert_player_box
                print(f"  ✓ MongoDB nfl_player_box: {upsert_player_box(df):,} rows upserted")
            except Exception as e:
                print(f"  ⚠ MongoDB player-box write failed: {e}")
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------------------
# Result generation (predictions vs actual outcomes → MongoDB)
# ---------------------------------------------------------------------------

def generate_results(current_df: pd.DataFrame) -> None:
    """Backfill the results collection (season accuracy on /status) for every
    completed game in the current season — predictions vs actual outcomes."""
    if not os.getenv("MONGODB_URI"):
        return
    try:
        from .database import log_results, get_db
        if get_db() is None:
            return
    except Exception as e:
        print(f"  ⚠ Could not connect to MongoDB for results: {e}")
        return
    try:
        from .predictor import NFLPredictor
        predictor = NFLPredictor()
    except Exception as e:
        print(f"  ⚠ Could not load predictor: {e}")
        return

    completed = current_df.dropna(subset=["Rslt"]).copy()
    completed = completed[completed["Home_Away"] == "Home"]   # one row per game
    completed["Date"] = pd.to_datetime(completed["Date"])
    completed["PF"] = pd.to_numeric(completed["PF"], errors="coerce")
    completed["PA"] = pd.to_numeric(completed["PA"], errors="coerce")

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
            if rslt not in ("W", "L"):      # skip the rare tie (no moneyline win)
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
                "Away_Score":       int(g["PA"]) if pd.notna(g["PA"]) else 0,
                "Home_Score":       int(g["PF"]) if pd.notna(g["PF"]) else 0,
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

    print(f"=== Scraping NFL training seasons {TRAINING_SEASONS[0]}–{TRAINING_SEASONS[-1]} (ESPN) ===")
    training_df = scrape_training_seasons()
    if not training_df.empty:
        training_df.to_csv(TRAIN_CSV, index=False)
        print(f"\n✓ Saved {TRAIN_CSV} ({len(training_df):,} rows, {training_df['Team'].nunique()} teams)")
        if os.getenv("MONGODB_URI"):
            try:
                from .database import upsert_games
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
                from .database import upsert_games, upsert_schedule
                done = current_df[current_df["Rslt"].notna()]
                if not done.empty:
                    print(f"  ✓ MongoDB games (current): {upsert_games(done):,} rows upserted")
                print(f"  ✓ MongoDB schedule: {upsert_schedule(current_df):,} rows upserted")
            except Exception as e:
                print(f"  ⚠ MongoDB write failed: {e}")

    print("\n=== Done ===")


if __name__ == "__main__":
    main()
