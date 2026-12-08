"""NHL predictor, team-constant and database tests."""

import pytest

from sports.nhl import database as nhl_database
from conftest import PUBLIC_PREDICTION_COLS, first_date_with_games
from sports.nhl.predictor import NHLPredictor, SCHEDULE_CSV
from sports.nhl.teams import RELOCATION_MAP, TEAM_NAME_TO_ABBREV, VALID_ABBREVS


@pytest.fixture(scope="module")
def predictor():
    return NHLPredictor()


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
    # NHL picks the home team only when Home_Win_Prob > 0.5
    for _, row in predictions.iterrows():
        assert (row["Predicted_Winner"] == row["Home"]) == (row["Home_Win_Prob"] > 0.5)


def test_one_row_per_matchup(predictions):
    keys = ["_".join(sorted([r["Home"], r["Away"]])) for _, r in predictions.iterrows()]
    assert len(keys) == len(set(keys))


def test_unknown_date_returns_none(predictor):
    assert predictor.predict_date("1990-06-15") is None


# -- team constants -----------------------------------------------------------

def test_known_team_mappings():
    assert TEAM_NAME_TO_ABBREV["Vegas Golden Knights"] == "VGK"
    assert TEAM_NAME_TO_ABBREV["Toronto Maple Leafs"] == "TOR"


def test_montreal_accent_normalization():
    assert TEAM_NAME_TO_ABBREV["Montréal Canadiens"] == "MTL"
    assert TEAM_NAME_TO_ABBREV["Montreal Canadiens"] == "MTL"


def test_relocation_map():
    assert RELOCATION_MAP["VEG"] == "VGK"
    assert RELOCATION_MAP["ARI"] == "UTA"


def test_abbrevs_are_clean():
    assert None not in VALID_ABBREVS
    assert all(a.isupper() and len(a) == 3 for a in VALID_ABBREVS)


# -- database document cleaning (pure, no Mongo) ------------------------------

def test_clean_doc_normalizes_and_coerces():
    doc = nhl_database._clean_doc({
        "FO%": "55.1", "oZS%": "48.2", "GF": "3", "Unnamed: 7": "junk", "Team": "BOS",
    })
    assert "unnamed" not in str(doc)
    assert doc["fopct"] == 55.1
    assert doc["ozspct"] == 48.2
    assert doc["gf"] == 3.0 and isinstance(doc["gf"], float)
    assert doc["team"] == "BOS"


# -- player-value model + live lineup provider (pure, injected state) ---------

import pandas as pd  # noqa: E402
from sports.nhl import player_value  # noqa: E402
from sports.nhl.lineup import NHLLineup, _match_key  # noqa: E402


def test_player_values_safe_on_empty():
    assert player_value.player_values(pd.DataFrame(), pd.DataFrame(), pd.DataFrame()).empty
    assert player_value.value_map(pd.DataFrame(), pd.DataFrame(), pd.DataFrame()) == {}


def test_match_key_bridges_abbreviated_and_full_names():
    # boxscore "M. Houser" and injury-feed "Michael Houser" must collapse together
    assert _match_key("M. Houser") == _match_key("Michael Houser") == "m.houser"
    assert _match_key("Auston Matthews") == "a.matthews"


def _provider():
    # value map is keyed by first-initial + surname (box names are abbreviated)
    lu = NHLLineup(skater_box=pd.DataFrame(), goalie_starts=pd.DataFrame())
    lu._values = {"TOR": {"a.matthews": 55.0, "s.goalie": 90.0, "n.scrub": 4.0}}
    lu._injuries = {}
    lu._ready = True
    return lu


def test_skater_or_goalie_out_lowers_rating():
    lu = _provider()
    lu._injuries = {"TOR": [{"name": "Starter Goalie", "status": "Out"}]}
    assert lu._team_adj("TOR") == pytest.approx(-90.0)        # injured #1 goalie is huge
    assert lu.adj("TOR", "MTL") == (lu._team_adj("TOR"), 0.0)
    assert lu.note("TOR") == "Goalie out"


def test_day_to_day_is_partial():
    out, dtd = _provider(), _provider()
    out._injuries = {"TOR": [{"name": "Auston Matthews", "status": "Out"}]}
    dtd._injuries = {"TOR": [{"name": "Auston Matthews", "status": "Day-To-Day"}]}
    assert dtd._team_adj("TOR") < 0
    assert abs(dtd._team_adj("TOR")) < abs(out._team_adj("TOR"))


def test_healthy_or_unknown_no_adjustment():
    lu = _provider()
    lu._injuries = {"TOR": [{"name": "Auston Matthews", "status": "Active"}]}
    assert lu._team_adj("TOR") == 0.0
    lu._injuries = {}
    assert lu._team_adj("TOR") == 0.0
    assert lu._team_adj("ZZZ") == 0.0
    assert lu.note("TOR") is None


# -- precomputed value template (predict-time reads this, not raw box) --------

def test_compute_value_table_empty_safe():
    import sports.nhl.lineup as L
    assert L.compute_value_table(pd.DataFrame(), pd.DataFrame(), pd.DataFrame()).empty


def test_load_value_table_prefers_stored_template(monkeypatch):
    import sports.nhl.lineup as L
    from sports.nhl import database as D
    table = pd.DataFrame({"Player": ["Sentinel Skater"], "Team": ["TOR"],
                          "GP": [40], "Elo": [55.0], "Pos": ["S"]})
    monkeypatch.setenv("MONGODB_URI", "mongodb://stub")
    monkeypatch.setattr(D, "get_player_values", lambda: table)
    assert list(L._load_value_table()["Player"]) == ["Sentinel Skater"]


def test_value_table_feeds_injury_adjustment(monkeypatch):
    import sports.nhl.lineup as L
    # template stores full names; _match_key bridges to the injury feed
    table = pd.DataFrame({"Player": ["Auston Matthews", "Nth Scrub"],
                          "Team": ["TOR", "TOR"], "GP": [50, 30],
                          "Elo": [55.0, 4.0], "Pos": ["S", "S"]})
    monkeypatch.setattr(L, "_fetch_injuries",
                        lambda: {"TOR": [{"name": "Auston Matthews", "status": "Out"}]})
    lu = L.NHLLineup(value_table=table)
    lu._ensure()
    assert lu._team_adj("TOR") == pytest.approx(-55.0)
    assert lu.adj("TOR", "MTL") == (-55.0, 0.0)


def test_predictions_payload_is_json_serializable(predictions):
    # an all-None optional column (e.g. Lineup_Note with nothing flagged) must not
    # become NaN — FastAPI's response render rejects NaN (allow_nan=False) -> 500
    from fastapi.encoders import jsonable_encoder
    from starlette.responses import JSONResponse
    payload = jsonable_encoder(predictions.to_dict(orient="records"))
    JSONResponse(payload).render(payload)                       # raises on NaN
    assert all(r["Lineup_Note"] is None or isinstance(r["Lineup_Note"], str)
               for r in payload)
