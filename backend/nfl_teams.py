"""
NFL team constants — single source of truth.

Imported by nfl_predictor.py, nfl_scraper.py and main.py so a team abbreviation
only ever needs to change in one place. Abbreviations follow ESPN's scheme (the
data source); the full names match what The Odds API returns for moneyline
odds, so /edges can map odds-team → abbrev.
"""

# Full team name (ESPN / The Odds API) → abbreviation.
TEAM_NAME_TO_ABBREV: dict[str, str] = {
    "Arizona Cardinals":       "ARI",
    "Atlanta Falcons":         "ATL",
    "Baltimore Ravens":        "BAL",
    "Buffalo Bills":           "BUF",
    "Carolina Panthers":       "CAR",
    "Chicago Bears":           "CHI",
    "Cincinnati Bengals":      "CIN",
    "Cleveland Browns":        "CLE",
    "Dallas Cowboys":          "DAL",
    "Denver Broncos":          "DEN",
    "Detroit Lions":           "DET",
    "Green Bay Packers":       "GB",
    "Houston Texans":          "HOU",
    "Indianapolis Colts":      "IND",
    "Jacksonville Jaguars":    "JAX",
    "Kansas City Chiefs":      "KC",
    "Las Vegas Raiders":       "LV",
    "Los Angeles Chargers":    "LAC",
    "Los Angeles Rams":        "LAR",
    "Miami Dolphins":          "MIA",
    "Minnesota Vikings":       "MIN",
    "New England Patriots":    "NE",
    "New Orleans Saints":      "NO",
    "New York Giants":         "NYG",
    "New York Jets":           "NYJ",
    "Philadelphia Eagles":     "PHI",
    "Pittsburgh Steelers":     "PIT",
    "San Francisco 49ers":     "SF",
    "Seattle Seahawks":        "SEA",
    "Tampa Bay Buccaneers":    "TB",
    "Tennessee Titans":        "TEN",
    "Washington Commanders":   "WSH",
    # Recent names that map to the same current abbreviation.
    "Washington Football Team": "WSH",
    "Washington Redskins":      "WSH",
    "Oakland Raiders":          "LV",
    "San Diego Chargers":       "LAC",
    "St. Louis Rams":           "LAR",
}

# ESPN occasionally still serves a relocated team under an old abbreviation
# (Oakland → Las Vegas 2020; San Diego → LA 2017; St. Louis → LA 2016).
# Normalize any such abbrev to the current one so a franchise stays one team.
RELOCATION_MAP: dict[str, str] = {
    "OAK": "LV",
    "SD":  "LAC",
    "SDG": "LAC",
    "STL": "LAR",
    "LA":  "LAR",   # ESPN briefly used bare "LA" for the Rams
    "WAS": "WSH",
}

VALID_ABBREVS: set[str] = set(TEAM_NAME_TO_ABBREV.values())

# Reverse map (abbrev → a canonical full name). Used by the scraper to write the
# schedule's "Opponent" column with a name that maps back via TEAM_NAME_TO_ABBREV.
ABBREV_TO_NAME: dict[str, str] = {}
for _name, _abbrev in TEAM_NAME_TO_ABBREV.items():
    ABBREV_TO_NAME.setdefault(_abbrev, _name)
