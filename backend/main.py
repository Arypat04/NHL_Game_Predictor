import math
import os
import threading
from contextlib import asynccontextmanager
from importlib import import_module

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from sports.nhl.predictor import NHLPredictor
from sports.mlb.predictor import MLBPredictor
from sports.nfl.predictor import NFLPredictor
from sports.nba.predictor import NBAPredictor
from sports.nhl.teams import TEAM_NAME_TO_ABBREV as NHL_TEAM_NAME_TO_ABBREV
from sports.mlb.teams import (
    TEAM_NAME_TO_ABBREV as MLB_TEAM_NAME_TO_ABBREV,
    TEAM_ID_TO_ABBREV as MLB_TEAM_ID_TO_ABBREV,
)
from sports.nfl.teams import (
    TEAM_NAME_TO_ABBREV as NFL_TEAM_NAME_TO_ABBREV,
    RELOCATION_MAP as NFL_RELOCATION_MAP,
    VALID_ABBREVS as NFL_VALID_ABBREVS,
)
from sports.nba.teams import (
    TEAM_NAME_TO_ABBREV as NBA_TEAM_NAME_TO_ABBREV,
    RELOCATION_MAP as NBA_RELOCATION_MAP,
    VALID_ABBREVS as NBA_VALID_ABBREVS,
)

load_dotenv()

# One row per sport — everything sport-specific lives here so the routes stay
# generic. `predictor` is the class loaded at warmup; `results` names the handler
# that builds the live /results view from that league's API.
SPORTS = {
    "nhl": {
        "odds_sport":    "icehockey_nhl",
        "team_name_map": NHL_TEAM_NAME_TO_ABBREV,
        "predictor":     NHLPredictor,
        "results":       "nhl",
        "active":        True,
    },
    "mlb": {
        "odds_sport":    "baseball_mlb",
        "team_name_map": MLB_TEAM_NAME_TO_ABBREV,
        "predictor":     MLBPredictor,
        "results":       "mlb",
        "active":        True,
    },
    "nfl": {
        "odds_sport":    "americanfootball_nfl",
        "team_name_map": NFL_TEAM_NAME_TO_ABBREV,
        "predictor":     NFLPredictor,
        "results":       "nfl",
        "active":        True,
    },
    "nba": {
        "odds_sport":    "basketball_nba",
        "team_name_map": NBA_TEAM_NAME_TO_ABBREV,
        "predictor":     NBAPredictor,
        "results":       "nba",
        "active":        True,
    },
}

# NHL gameState progression: FUT/PRE → LIVE → CRIT → OVER → FINAL → OFF. A game
# is "over" (final score set) at OVER/FINAL, well before it becomes OFF (box
# score officially confirmed), so those must count as Final or a just-ended game
# disappears from results until it goes official.
STATE_MAP = {
    "OFF": "Final", "FINAL": "Final", "OVER": "Final",
    "LIVE": "Live", "PRG": "Live", "CRIT": "Live",
    "FUT": "Scheduled", "PRE": "Scheduled",
}

ODDS_API_BASE = "https://api.the-odds-api.com/v4"
NHL_API_BASE  = "https://api-web.nhle.com/v1"
MLB_API_BASE  = "https://statsapi.mlb.com/api/v1"
NFL_API_BASE  = "https://site.api.espn.com/apis/site/v2/sports/football/nfl"
NBA_API_BASE  = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def normalize_team_name(name: str) -> str:
    return name.replace("é", "e").replace("É", "E").replace("è", "e")


def american_to_implied(odds: int) -> float:
    if odds > 0:
        return 100 / (odds + 100)
    return abs(odds) / (abs(odds) + 100)


def get_predictor(request: Request, sport: str):
    sport = sport.lower()
    if sport not in SPORTS:
        raise HTTPException(status_code=400,
                            detail=f"Unknown sport '{sport}'. Use one of {list(SPORTS)}.")
    predictor = getattr(request.app.state, f"{sport}_predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is still warming up — try again shortly.")
    return predictor


def get_mlb_postponed_games(date: str) -> set:
    """
    Live-check the MLB Stats API for any postponed games on a given date.
    Returns a set of matchup keys (e.g. "ATH_HOU") so we can filter them
    from predictions and edges without needing a scraper re-run.

    Only marks a game as postponed if it has NO matching Final entry for the
    same gamePk — same-day rainouts played later will have a Final entry and
    should still show.
    """
    try:
        resp = requests.get(
            f"{MLB_API_BASE}/schedule",
            params={"sportId": 1, "date": date, "gameType": "R"},
            timeout=5,
        )
        if resp.status_code != 200:
            return set()

        data = resp.json()

        # Build a lookup of gamePk → all statuses on this date
        pk_statuses: dict[int, list[str]] = {}
        for date_entry in data.get("dates", []):
            for game in date_entry.get("games", []):
                if game.get("officialDate") != date:
                    continue
                pk = game.get("gamePk")
                coded = game.get("status", {}).get("codedGameState", "")
                pk_statuses.setdefault(pk, []).append(coded)

        postponed = set()
        for date_entry in data.get("dates", []):
            for game in date_entry.get("games", []):
                if game.get("officialDate") != date:
                    continue
                coded    = game.get("status", {}).get("codedGameState", "")
                detailed = game.get("status", {}).get("detailedState", "")

                if coded != "D" and detailed != "Postponed":
                    continue

                pk = game.get("gamePk")
                # Only filter if there's no Final for this same gamePk
                has_final = "F" in pk_statuses.get(pk, [])
                if has_final:
                    continue

                away_id = game["teams"]["away"]["team"]["id"]
                home_id = game["teams"]["home"]["team"]["id"]
                away    = MLB_TEAM_ID_TO_ABBREV.get(away_id)
                home    = MLB_TEAM_ID_TO_ABBREV.get(home_id)
                if away and home:
                    postponed.add("_".join(sorted([away, home])))

        return postponed
    except Exception:
        return set()  # fail silently — never block predictions


def calculate_season_accuracy(sport: str) -> dict:
    """Season accuracy from MongoDB results, with a clean zero fallback."""
    if os.getenv("MONGODB_URI"):
        try:
            stats = import_module(f"sports.{sport}.database").get_season_stats()
            if stats and stats["total_predictions"] > 0:
                return {"accuracy": stats["season_accuracy"], "total": stats["total_predictions"]}
        except Exception as e:
            print(f"  ⚠ MongoDB stats failed ({sport}): {e}")

    return {"accuracy": 0.0, "total": 0}


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

def _warmup(app: FastAPI) -> None:
    """Load predictors + season stats. Runs in a background thread so the web
    server can bind its port immediately — loading the models (and, on a cold
    cache, collecting MLB starting-pitcher data) can take minutes, which would
    otherwise blow past Render's startup port-scan timeout.

    Each stage is isolated: a sport that loads slowly or fails must not stop the
    others from coming up. (A single shared try-block previously meant one slow
    MLB load left season accuracy permanently at 0.0%.)"""
    # Season stats read straight from MongoDB and don't need the predictors, so
    # do them first — the cards populate even if a model is still loading.
    for sport in SPORTS:
        try:
            stats = calculate_season_accuracy(sport)
            setattr(app.state, f"{sport}_accuracy", stats["accuracy"])
            setattr(app.state, f"{sport}_total", stats["total"])
            print(f"✓ {sport.upper()} accuracy: {stats['accuracy']:.1%} over {stats['total']} games")
        except Exception as e:
            print(f"⚠ {sport.upper()} season accuracy failed: {e}")

    for sport, cfg in SPORTS.items():
        try:
            print(f"Loading {sport.upper()} predictor...")
            setattr(app.state, f"{sport}_predictor", cfg["predictor"]())
            print(f"✓ {sport.upper()} predictor ready")
        except Exception as e:
            print(f"⚠ {sport.upper()} predictor failed to load: {e}")

    print("✓ Warmup complete\n")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # sensible defaults so routes respond (503 for predictions) before warmup finishes
    for sport in SPORTS:
        setattr(app.state, f"{sport}_predictor", None)
        setattr(app.state, f"{sport}_accuracy", 0.0)
        setattr(app.state, f"{sport}_total", 0)

    threading.Thread(target=_warmup, args=(app,), daemon=True).start()
    yield


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(lifespan=lifespan)

_origins = ["http://localhost:5173", "http://localhost:8000"]
if os.getenv("FRONTEND_URL"):
    _origins.append(os.getenv("FRONTEND_URL"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
def root():
    return {"status": "Line Lab API is running", "sports": list(SPORTS)}


@app.get("/predictions")
def get_predictions(request: Request, date: str, sport: str = "nhl"):
    predictor = get_predictor(request, sport)
    results   = predictor.predict_date(date)
    if results is None:
        return []

    payload = results.to_dict(orient="records")

    # Guard: a NaN (e.g. an all-empty optional column pandas coerced to float) is
    # not JSON-compliant and would 500 the response render. Coerce NaN -> null.
    payload = [
        {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in rec.items()}
        for rec in payload
    ]

    # MLB: live-check for postponements so predictions stay accurate
    # even if the scraper hasn't been re-run since the postponement was announced
    if sport == "mlb":
        postponed = get_mlb_postponed_games(date)
        if postponed:
            before = len(payload)
            payload = [
                g for g in payload
                if "_".join(sorted([g["Away"], g["Home"]])) not in postponed
            ]
            removed = before - len(payload)
            if removed:
                print(f"  Filtered {removed} postponed game(s) from predictions for {date}")

    if os.getenv("MONGODB_URI"):
        try:
            import_module(f"sports.{sport}.database").log_predictions(date, payload)
        except Exception:
            pass

    return payload


@app.get("/explain")
def get_explain(request: Request, date: str, sport: str = "nhl"):
    """Per-game 'why' breakdown for a date: the model's base (team form only)
    vs final (today's lineup) win probability, the itemized lineup factors
    (named players, their status, and how each moves the number), and a plain
    one-line summary. Powers the lineup hover and the 'how the model decides'
    card. Lineup detail is only populated for today/future dates (the injury
    and probable-starter feeds are current-only)."""
    predictor = get_predictor(request, sport)
    rows = predictor.explain_date(date)
    return rows or []


@app.get("/status")
def get_status(request: Request, sport: str = "nhl"):
    sport = sport.lower()
    if sport not in SPORTS:
        raise HTTPException(status_code=400, detail=f"Unknown sport '{sport}'")

    accuracy = getattr(request.app.state, f"{sport}_accuracy", 0.0)
    total    = getattr(request.app.state, f"{sport}_total", 0)
    # read fresh (tiny single-doc lookup on the cached connection) so a weekly
    # refresh shows up without waiting for the next cold start
    try:
        updated = import_module(f"sports.{sport}.database").get_refresh_time()
    except Exception:
        updated = None

    return {
        "status":              "ok",
        "sport":               sport,
        "data_updated":        updated,      # last weekly refresh (see weekly_refresh.py)
        "total_predictions":   total,
        "season_accuracy":     accuracy,
        "odds_api_configured": bool(os.getenv("ODDS_API_KEY")),
    }


@app.get("/results")
def get_results(request: Request, date: str, sport: str = "nhl"):
    sport     = sport.lower()
    predictor = get_predictor(request, sport)
    handler = {"nhl": _nhl_results, "mlb": _mlb_results,
               "nfl": _nfl_results, "nba": _nba_results}.get(sport)
    if handler is None:
        raise HTTPException(status_code=400, detail=f"No results handler for sport '{sport}'")
    return handler(date, predictor)


def _nhl_results(date: str, predictor) -> list:
    resp = requests.get(f"{NHL_API_BASE}/score/{date}")
    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail="NHL API error")

    games = resp.json().get("games", [])
    if not games:
        return []

    predictions_df = predictor.predict_date(date)
    if predictions_df is None:
        return []

    pred_lookup = {
        "_".join(sorted([r["Home"], r["Away"]])): r
        for _, r in predictions_df.iterrows()
    }

    results = []
    for game in games:
        state = game.get("gameState", "")
        if state not in ("OFF", "FINAL", "OVER", "LIVE", "PRG", "CRIT"):
            continue

        away = game["awayTeam"]["abbrev"]
        home = game["homeTeam"]["abbrev"]
        away = "VGK" if away == "VEG" else away
        home = "VGK" if home == "VEG" else home
        away_score = game["awayTeam"].get("score", 0)
        home_score = game["homeTeam"].get("score", 0)

        actual_winner = home if home_score > away_score else away
        pred = pred_lookup.get("_".join(sorted([home, away])))
        if pred is None:
            continue

        results.append({
            "Time":             pred["Time"],
            "Status":           STATE_MAP.get(state, "Unknown"),
            "Away":             away,
            "Home":             home,
            "Away_Score":       away_score,
            "Home_Score":       home_score,
            "Actual_Winner":    actual_winner,
            "Predicted_Winner": pred["Predicted_Winner"],
            "Home_Win_Prob":    pred["Home_Win_Prob"],
            "Away_Win_Prob":    pred["Away_Win_Prob"],
            "Correct":          actual_winner == pred["Predicted_Winner"],
        })

    if os.getenv("MONGODB_URI") and results:
        try:
            from sports.nhl.database import log_results
            log_results(date, results)
        except Exception:
            pass

    return results


def _mlb_results(date: str, predictor) -> list:
    resp = requests.get(
        f"{MLB_API_BASE}/schedule",
        params={"sportId": 1, "date": date, "gameType": "R"},
        timeout=10,
    )
    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail="MLB API error")

    dates = resp.json().get("dates", [])
    if not dates:
        return []

    predictions_df = predictor.predict_date(date)
    if predictions_df is None:
        return []

    pred_lookup = {
        "_".join(sorted([r["Home"], r["Away"]])): r
        for _, r in predictions_df.iterrows()
    }

    results       = []
    seen_matchups = set()

    for game in dates[0].get("games", []):
        if game.get("officialDate") != date:
            continue

        coded    = game.get("status", {}).get("codedGameState", "")
        detailed = game.get("status", {}).get("detailedState", "")
        abstract = game.get("status", {}).get("abstractGameState", "")

        # Skip postponed — same-day rainouts played later keep their Final entry
        if coded == "D" or detailed == "Postponed":
            continue

        if abstract not in ("Final", "Live"):
            continue

        away_id = game["teams"]["away"]["team"]["id"]
        home_id = game["teams"]["home"]["team"]["id"]
        away    = MLB_TEAM_ID_TO_ABBREV.get(away_id)
        home    = MLB_TEAM_ID_TO_ABBREV.get(home_id)
        if not away or not home:
            continue

        matchup_key = "_".join(sorted([home, away]))

        # Deduplicate — prefer Final over Live when both appear
        if matchup_key in seen_matchups:
            if abstract == "Final":
                results = [r for r in results if "_".join(sorted([r["Home"], r["Away"]])) != matchup_key]
            else:
                continue

        seen_matchups.add(matchup_key)

        away_score    = game["teams"]["away"].get("score", 0) or 0
        home_score    = game["teams"]["home"].get("score", 0) or 0
        status        = "Final" if abstract == "Final" else "Live"
        actual_winner = home if home_score > away_score else away

        pred = pred_lookup.get(matchup_key)
        if pred is None:
            continue

        results.append({
            "Time":             pred["Time"],
            "Status":           status,
            "Away":             away,
            "Home":             home,
            "Away_Score":       away_score,
            "Home_Score":       home_score,
            "Actual_Winner":    actual_winner,
            "Predicted_Winner": pred["Predicted_Winner"],
            "Home_Win_Prob":    pred["Home_Win_Prob"],
            "Away_Win_Prob":    pred["Away_Win_Prob"],
            "Correct":          actual_winner == pred["Predicted_Winner"],
        })

    if os.getenv("MONGODB_URI") and results:
        try:
            from sports.mlb.database import log_results
            log_results(date, results)
        except Exception:
            pass

    return results


def _espn_results(date: str, predictor, sport: str, base: str,
                  relocation: dict, valid: set) -> list:
    """Live /results from an ESPN scoreboard (dates=YYYYMMDD) — shared by NFL and
    NBA. ESPN groups games by their US broadcast day, which matches the Eastern
    dates the scrapers write, so the matchup-key join to predictions lines up.
    State: post/completed → Final, in → Live, pre → skipped. Non-league events
    (Pro Bowl, All-Star) and preseason are dropped via valid-abbrev + season.type."""
    resp = requests.get(f"{base}/scoreboard", params={"dates": date.replace("-", "")}, timeout=10)
    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=f"{sport.upper()} API error")

    events = resp.json().get("events", [])
    if not events:
        return []

    predictions_df = predictor.predict_date(date)
    if predictions_df is None:
        return []

    pred_lookup = {
        "_".join(sorted([r["Home"], r["Away"]])): r
        for _, r in predictions_df.iterrows()
    }

    results = []
    for ev in events:
        if ev.get("season", {}).get("type") not in (2, 3):   # drop preseason/all-star
            continue
        comp   = ev["competitions"][0]
        status = comp["status"]["type"]
        if status.get("state", "") == "pre":                 # not started → no result yet
            continue
        teams = {c["homeAway"]: c for c in comp["competitors"]}
        home_c, away_c = teams.get("home"), teams.get("away")
        if not (home_c and away_c):
            continue
        home = relocation.get(home_c["team"]["abbreviation"], home_c["team"]["abbreviation"])
        away = relocation.get(away_c["team"]["abbreviation"], away_c["team"]["abbreviation"])
        if home not in valid or away not in valid:
            continue

        try:
            home_score = int(float(home_c.get("score", 0)))
            away_score = int(float(away_c.get("score", 0)))
        except (TypeError, ValueError):
            home_score = away_score = 0

        pred = pred_lookup.get("_".join(sorted([home, away])))
        if pred is None:
            continue

        actual_winner = home if home_score > away_score else away
        results.append({
            "Time":             pred["Time"],
            "Status":           "Final" if status.get("completed") else "Live",
            "Away":             away,
            "Home":             home,
            "Away_Score":       away_score,
            "Home_Score":       home_score,
            "Actual_Winner":    actual_winner,
            "Predicted_Winner": pred["Predicted_Winner"],
            "Home_Win_Prob":    pred["Home_Win_Prob"],
            "Away_Win_Prob":    pred["Away_Win_Prob"],
            "Correct":          actual_winner == pred["Predicted_Winner"],
        })

    if os.getenv("MONGODB_URI") and results:
        try:
            import_module(f"sports.{sport}.database").log_results(date, results)
        except Exception:
            pass

    return results


def _nfl_results(date: str, predictor) -> list:
    return _espn_results(date, predictor, "nfl", NFL_API_BASE,
                         NFL_RELOCATION_MAP, NFL_VALID_ABBREVS)


def _nba_results(date: str, predictor) -> list:
    return _espn_results(date, predictor, "nba", NBA_API_BASE,
                         NBA_RELOCATION_MAP, NBA_VALID_ABBREVS)


@app.get("/edges")
def get_edges(request: Request, date: str, sport: str = "nhl"):
    sport   = sport.lower()
    api_key = os.getenv("ODDS_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="ODDS_API_KEY not configured")
    if sport not in SPORTS:
        raise HTTPException(status_code=400, detail=f"Unknown sport '{sport}'")

    odds_sport    = SPORTS[sport]["odds_sport"]
    team_name_map = SPORTS[sport]["team_name_map"]
    predictor     = get_predictor(request, sport)

    resp = requests.get(
        f"{ODDS_API_BASE}/sports/{odds_sport}/odds",
        params={
            "apiKey":     api_key,
            "regions":    "us",
            "markets":    "h2h",
            "oddsFormat": "american",
            "dateFormat": "iso",
        },
    )
    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail="Odds API error")

    games_on_date = [
        g for g in resp.json()
        if g.get("commence_time", "")[:10] == date
    ]
    if not games_on_date:
        return []

    predictions_df = predictor.predict_date(date)
    if predictions_df is None:
        return []

    pred_lookup = {
        "_".join(sorted([r["Home"], r["Away"]])): r
        for _, r in predictions_df.iterrows()
    }

    # MLB: filter postponed games from edges too
    postponed = get_mlb_postponed_games(date) if sport == "mlb" else set()

    edges = []
    for game in games_on_date:
        home_full = normalize_team_name(game["home_team"])
        away_full = normalize_team_name(game["away_team"])
        home      = team_name_map.get(home_full)
        away      = team_name_map.get(away_full)
        if not home or not away:
            continue

        if "_".join(sorted([away, home])) in postponed:
            continue

        best_home_odds = best_away_odds = best_bookmaker = None
        for bookmaker in game.get("bookmakers", []):
            for market in bookmaker.get("markets", []):
                if market["key"] != "h2h":
                    continue
                for outcome in market["outcomes"]:
                    name = normalize_team_name(outcome["name"])
                    if name == home_full:
                        if best_home_odds is None or outcome["price"] > best_home_odds:
                            best_home_odds = outcome["price"]
                            best_bookmaker = bookmaker["title"]
                    elif name == away_full:
                        if best_away_odds is None or outcome["price"] > best_away_odds:
                            best_away_odds = outcome["price"]

        if best_home_odds is None or best_away_odds is None:
            continue

        home_implied = american_to_implied(best_home_odds)
        away_implied = american_to_implied(best_away_odds)

        # Remove the bookmaker margin (vig): raw implied probabilities sum to
        # >1 (the house's overround), so an edge measured against raw implied is
        # systematically understated. Normalize the two sides to a fair
        # probability that sums to 1, and measure the edge against THAT — it's
        # the market's true estimate with the margin stripped out.
        overround = home_implied + away_implied
        home_fair = home_implied / overround if overround else home_implied
        away_fair = away_implied / overround if overround else away_implied

        pred = pred_lookup.get("_".join(sorted([home, away])))
        if pred is None:
            continue

        home_model = pred["Home_Win_Prob"]
        away_model = pred["Away_Win_Prob"]
        home_edge  = home_model - home_fair
        away_edge  = away_model - away_fair

        edges.append({
            "Time":              pred["Time"],
            "Away":              away,
            "Home":              home,
            "Home_Win_Prob":     round(home_model, 4),
            "Away_Win_Prob":     round(away_model, 4),
            "Home_Odds":         best_home_odds,
            "Away_Odds":         best_away_odds,
            "Home_Implied_Prob": round(home_implied, 4),   # raw (with vig)
            "Away_Implied_Prob": round(away_implied, 4),
            "Home_Fair_Prob":    round(home_fair, 4),      # no-vig, edge basis
            "Away_Fair_Prob":    round(away_fair, 4),
            "Home_Edge":         round(home_edge, 4),
            "Away_Edge":         round(away_edge, 4),
            "Best_Edge":         round(max(home_edge, away_edge), 4),
            "Best_Bet":          "Home" if home_edge > away_edge else "Away",
            "Bookmaker":         best_bookmaker,
        })

    edges.sort(key=lambda x: x["Best_Edge"], reverse=True)

    if os.getenv("MONGODB_URI") and edges:
        try:
            import_module(f"sports.{sport}.database").log_edges(date, edges)
        except Exception:
            pass

    return edges
