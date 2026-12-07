"""
NBA team constants — single source of truth.

Imported by nba_predictor.py, nba_scraper.py and main.py. Abbreviations follow
ESPN's scheme (the data source), which is non-standard for several teams
(NY not NYK, SA not SAS, GS not GSW, NO not NOP, PHX, UTAH, BKN). The full names
match what The Odds API returns, so /edges can map odds-team → abbrev.
"""

# Full team name (ESPN / The Odds API) → ESPN abbreviation.
TEAM_NAME_TO_ABBREV: dict[str, str] = {
    "Atlanta Hawks":          "ATL",
    "Boston Celtics":         "BOS",
    "Brooklyn Nets":          "BKN",
    "Charlotte Hornets":      "CHA",
    "Chicago Bulls":          "CHI",
    "Cleveland Cavaliers":    "CLE",
    "Dallas Mavericks":       "DAL",
    "Denver Nuggets":         "DEN",
    "Detroit Pistons":        "DET",
    "Golden State Warriors":  "GS",
    "Houston Rockets":        "HOU",
    "Indiana Pacers":         "IND",
    "LA Clippers":            "LAC",
    "Los Angeles Clippers":   "LAC",
    "Los Angeles Lakers":     "LAL",
    "Memphis Grizzlies":      "MEM",
    "Miami Heat":             "MIA",
    "Milwaukee Bucks":        "MIL",
    "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans":   "NO",
    "New York Knicks":        "NY",
    "Oklahoma City Thunder":  "OKC",
    "Orlando Magic":          "ORL",
    "Philadelphia 76ers":     "PHI",
    "Phoenix Suns":           "PHX",
    "Portland Trail Blazers": "POR",
    "Sacramento Kings":       "SAC",
    "San Antonio Spurs":      "SA",
    "Toronto Raptors":        "TOR",
    "Utah Jazz":              "UTAH",
    "Washington Wizards":     "WSH",
}

# Normalize common alternate abbreviations (standard three-letter forms, or an
# occasional ESPN variant) to the canonical ESPN abbrev used above, so a team is
# always one franchise regardless of which form a feed returns.
RELOCATION_MAP: dict[str, str] = {
    "NYK": "NY", "SAS": "SA", "GSW": "GS", "NOP": "NO", "NOH": "NO",
    "PHO": "PHX", "BRK": "BKN", "BKN": "BKN", "UTA": "UTAH", "WAS": "WSH",
    "CHO": "CHA",
}

VALID_ABBREVS: set[str] = set(TEAM_NAME_TO_ABBREV.values())

# Reverse map (abbrev → a canonical full name). Used by the scraper to write the
# schedule's "Opponent" column with a name that maps back via TEAM_NAME_TO_ABBREV.
ABBREV_TO_NAME: dict[str, str] = {}
for _name, _abbrev in TEAM_NAME_TO_ABBREV.items():
    ABBREV_TO_NAME.setdefault(_abbrev, _name)
