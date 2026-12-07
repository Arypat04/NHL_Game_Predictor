"""NBA predictor, team-constant and database tests."""

import pytest

from sports.nba import database as nba_database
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
