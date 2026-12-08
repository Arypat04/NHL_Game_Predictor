"""NBA predictor, team-constant and database tests."""

import pandas as pd
import pytest

from sports.nba import database as nba_database
from sports.nba import player_value
from sports.nba.lineup import NBALineup, _surname
from conftest import PUBLIC_PREDICTION_COLS, first_date_with_games
from sports.nba.predictor import NBAPredictor, SCHEDULE_CSV
from sports.nba.teams import RELOCATION_MAP, TEAM_NAME_TO_ABBREV, VALID_ABBREVS


@pytest.fixture(scope="module")
def predictor():
    return NBAPredictor()


@pytest.fixture(scope="module")
def predictions(predictor):
    date = first_date_with_games(predictor, SCHEDULE_CSV)
    return predictor.predict_date(date)


# -- predictions --------------------------------------------------------------

def test_predict_date_returns_public_columns(predictions):
    assert list(predictions.columns) == PUBLIC_PREDICTION_COLS


def test_no_internal_columns_leak(predictions):
    assert not [c for c in predictions.columns if c.startswith("_")]


def test_probabilities_are_complementary(predictions):
    for _, row in predictions.iterrows():
        assert row["Home_Win_Prob"] + row["Away_Win_Prob"] == pytest.approx(1.0)
        assert 0.0 <= row["Home_Win_Prob"] <= 1.0
        assert row["Confidence"] == pytest.approx(
            max(row["Home_Win_Prob"], row["Away_Win_Prob"])
        )


def test_predicted_winner_is_a_participant(predictions):
    for _, row in predictions.iterrows():
        assert row["Predicted_Winner"] in (row["Home"], row["Away"])


def test_predicted_winner_uses_strict_half_threshold(predictions):
    for _, row in predictions.iterrows():
        assert (row["Predicted_Winner"] == row["Home"]) == (row["Home_Win_Prob"] > 0.5)


def test_one_row_per_matchup(predictions):
    keys = ["_".join(sorted([r["Home"], r["Away"]])) for _, r in predictions.iterrows()]
    assert len(keys) == len(set(keys))


def test_unknown_date_returns_none(predictor):
    assert predictor.predict_date("1990-06-15") is None


# -- team constants -----------------------------------------------------------

def test_known_team_mappings():
    assert TEAM_NAME_TO_ABBREV["Boston Celtics"] == "BOS"
    assert TEAM_NAME_TO_ABBREV["Golden State Warriors"] == "GS"
    assert TEAM_NAME_TO_ABBREV["New York Knicks"] == "NY"


def test_clipper_name_variants_and_relocation_map():
    # both Clippers name forms (ESPN vs Odds API) map to the same abbrev
    assert TEAM_NAME_TO_ABBREV["LA Clippers"] == "LAC"
    assert TEAM_NAME_TO_ABBREV["Los Angeles Clippers"] == "LAC"
    # standard three-letter forms normalize to ESPN's abbrevs
    assert RELOCATION_MAP["NYK"] == "NY"
    assert RELOCATION_MAP["SAS"] == "SA"
    assert RELOCATION_MAP["GSW"] == "GS"


def test_abbrevs_are_clean():
    assert None not in VALID_ABBREVS
    assert all(a.isupper() and 2 <= len(a) <= 4 for a in VALID_ABBREVS)
    assert len(VALID_ABBREVS) == 30


# -- database document cleaning (pure, no Mongo) ------------------------------

def test_clean_doc_normalizes_and_coerces():
    doc = nba_database._clean_doc({
        "PTS": "118", "PTS_OPP": "104", "Unnamed: 7": "junk", "Team": "BOS", "Rslt": "W",
    })
    assert "unnamed" not in str(doc)
    assert doc["pts"] == 118.0 and isinstance(doc["pts"], float)
    assert doc["pts_opp"] == 104.0
    assert doc["team"] == "BOS"
    assert doc["rslt"] == "W"


# -- player-value model (pure) ------------------------------------------------

def test_game_score_formula():
    row = pd.DataFrame([{
        "PTS": 20, "FGM": 8, "FGA": 15, "FTM": 4, "FTA": 5, "OREB": 2, "DREB": 6,
        "STL": 1, "AST": 5, "BLK": 1, "PF": 3, "TO": 2,
    }])
    assert float(player_value.game_score(row).iloc[0]) == pytest.approx(17.5)


def test_player_values_safe_on_empty():
    assert player_value.player_values(pd.DataFrame(), pd.DataFrame()).empty
    assert player_value.value_map(pd.DataFrame(), pd.DataFrame()) == {}


# -- live lineup provider (pure, injected state — no network) -----------------

def _provider():
    lu = NBALineup(box=pd.DataFrame())           # empty → no CSV/Mongo load
    lu._values = {"DEN": {"nikola jokić": 190.0, "jamal murray": 60.0, "bench guy": 5.0}}
    lu._injuries = {}
    lu._ready = True
    return lu


def test_star_out_lowers_rating():
    lu = _provider()
    lu._injuries = {"DEN": [{"name": "Nikola Jokić", "status": "Out"}]}
    assert lu._team_adj("DEN") == pytest.approx(-190.0)
    assert lu.adj("DEN", "LAL") == (lu._team_adj("DEN"), 0.0)
    assert lu.note("DEN") == "Jokić out"


def test_day_to_day_is_partial():
    out, dtd = _provider(), _provider()
    out._injuries = {"DEN": [{"name": "Jamal Murray", "status": "Out"}]}
    dtd._injuries = {"DEN": [{"name": "Jamal Murray", "status": "Day-To-Day"}]}
    assert dtd._team_adj("DEN") < 0
    assert abs(dtd._team_adj("DEN")) < abs(out._team_adj("DEN"))
    assert dtd.note("DEN") == "Murray GTD"


def test_multiple_outs_sum():
    lu = _provider()
    lu._injuries = {"DEN": [{"name": "Nikola Jokić", "status": "Out"},
                            {"name": "Jamal Murray", "status": "Out"}]}
    assert lu._team_adj("DEN") == pytest.approx(-250.0)


def test_healthy_or_unknown_no_adjustment():
    lu = _provider()
    lu._injuries = {"DEN": [{"name": "Nikola Jokić", "status": "Active"}]}
    assert lu._team_adj("DEN") == 0.0
    lu._injuries = {}                                   # not on the report → plays
    assert lu._team_adj("DEN") == 0.0
    assert lu._team_adj("ZZZ") == 0.0                   # unknown team
    assert lu.note("DEN") is None


def test_bench_player_out_absent_from_note():
    lu = _provider()
    lu._injuries = {"DEN": [{"name": "Bench Guy", "status": "Out"}]}
    assert lu._team_adj("DEN") == pytest.approx(-5.0)   # small deduction still applies
    assert lu.note("DEN") is None                       # but below MIN_NOTE_ELO → unnamed


def test_surname_strips_suffix():
    assert _surname("Jaren Jackson Jr.") == "jackson"
    assert _surname("Nikola Jokić") == "jokić"


# -- precomputed value template (predict-time reads this, not raw box) --------

def test_compute_value_table_empty_safe():
    import sports.nba.lineup as L
    assert L.compute_value_table(pd.DataFrame(), pd.DataFrame()).empty


def test_load_value_table_prefers_stored_template(monkeypatch):
    import sports.nba.lineup as L
    from sports.nba import database as D
    table = pd.DataFrame({"Player": ["Sentinel"], "Team": ["DEN"],
                          "GP": [40], "Elo": [50.0]})
    monkeypatch.setenv("MONGODB_URI", "mongodb://stub")
    monkeypatch.setattr(D, "get_player_values", lambda: table)
    out = L._load_value_table()                 # uses the template, never recomputes
    assert list(out["Player"]) == ["Sentinel"]


def test_value_table_feeds_injury_adjustment(monkeypatch):
    import sports.nba.lineup as L
    table = pd.DataFrame({"Player": ["Nikola Jokic", "Bench Guy"],
                          "Team": ["DEN", "DEN"], "GP": [60, 50], "Elo": [120.0, 3.0]})
    monkeypatch.setattr(L, "_fetch_injuries",
                        lambda: {"DEN": [{"name": "Nikola Jokic", "status": "Out"}]})
    lu = L.NBALineup(value_table=table)         # predict-time path: template, not box
    lu._ensure()
    assert lu._team_adj("DEN") == pytest.approx(-120.0)
    assert lu.adj("DEN", "LAL") == (-120.0, 0.0)


def test_predictions_payload_is_json_serializable(predictions):
    # an all-None optional column (e.g. Lineup_Note with nothing flagged) must not
    # become NaN — FastAPI's response render rejects NaN (allow_nan=False) -> 500
    from fastapi.encoders import jsonable_encoder
    from starlette.responses import JSONResponse
    payload = jsonable_encoder(predictions.to_dict(orient="records"))
    JSONResponse(payload).render(payload)                       # raises on NaN
    assert all(r["Lineup_Note"] is None or isinstance(r["Lineup_Note"], str)
               for r in payload)
