"""NFL predictor, team-constant and database tests."""

import pandas as pd
import pytest

from sports.nfl import database as nfl_database
from sports.nfl import qb_value
from sports.nfl.lineup import NFLLineup, _same_player
from conftest import PUBLIC_PREDICTION_COLS, first_date_with_games
from sports.nfl.predictor import NFLPredictor, SCHEDULE_CSV
from sports.nfl.teams import RELOCATION_MAP, TEAM_NAME_TO_ABBREV, VALID_ABBREVS


@pytest.fixture(scope="module")
def predictor():
    return NFLPredictor()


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
    assert TEAM_NAME_TO_ABBREV["Kansas City Chiefs"] == "KC"
    assert TEAM_NAME_TO_ABBREV["San Francisco 49ers"] == "SF"


def test_relocation_and_rename_mappings():
    # relocations collapse to the current franchise abbrev
    assert RELOCATION_MAP["OAK"] == "LV"
    assert RELOCATION_MAP["SD"] == "LAC"
    # recent team names map to the current abbrev
    assert TEAM_NAME_TO_ABBREV["Washington Football Team"] == "WSH"
    assert TEAM_NAME_TO_ABBREV["Oakland Raiders"] == "LV"


def test_abbrevs_are_clean():
    assert None not in VALID_ABBREVS
    # NFL abbreviations are 2–3 uppercase letters (GB, KC, WSH, ...)
    assert all(a.isupper() and 2 <= len(a) <= 3 for a in VALID_ABBREVS)
    assert len(VALID_ABBREVS) == 32


# -- database document cleaning (pure, no Mongo) ------------------------------

def test_clean_doc_normalizes_and_coerces():
    doc = nfl_database._clean_doc({
        "PF": "27", "PA": "20", "Unnamed: 7": "junk", "Team": "KC", "Rslt": "W",
    })
    assert "unnamed" not in str(doc)
    assert doc["pf"] == 27.0 and isinstance(doc["pf"], float)
    assert doc["pa"] == 20.0
    assert doc["team"] == "KC"
    assert doc["rslt"] == "W"


# -- QB value model (pure, no network) ----------------------------------------

def _qb_frame():
    """Star QB starts weeks 1-6 (high RTG), a weak backup starts week 7."""
    rows = [("2024-09-0%d" % d, 2024, "AAA", "Star QB", 110.0) for d in range(1, 7)]
    rows.append(("2024-10-15", 2024, "AAA", "Backup Guy", 55.0))
    return pd.DataFrame(rows, columns=["Date", "Season", "Team", "QB", "RTG"])


def test_qb_quality_has_no_outcome_leakage():
    q = qb_value.as_of_quality(_qb_frame())
    first = q[q["QB"] == "Star QB"].sort_values("Date").iloc[0]
    # a QB's first start is valued at league average, never his own game RTG
    assert first["quality"] == pytest.approx(qb_value.LEAGUE_AVG_RTG)


def test_usual_starter_has_zero_delta():
    q = qb_value.as_of_quality(_qb_frame())
    assert (q[q["QB"] == "Star QB"]["delta_rtg"].abs() < 1e-9).all()


def test_weaker_backup_gets_negative_delta():
    q = qb_value.as_of_quality(_qb_frame())
    backup = q[q["QB"] == "Backup Guy"].iloc[0]
    assert backup["delta_rtg"] < 0
    assert qb_value.delta_to_elo(backup["delta_rtg"]) < 0


def test_as_of_quality_safe_on_empty():
    assert qb_value.as_of_quality(pd.DataFrame()).empty


# -- live lineup provider (pure, injected state — no network) -----------------

def _provider():
    lu = NFLLineup(qb_starts=pd.DataFrame())     # empty → no CSV/Mongo load
    lu._profiles = {"AAA": {"primary": "Star QB", "primary_quality": 110.0,
                            "last_starter": "Star QB", "last_quality": 110.0}}
    lu._values = {"AAA": {"justin jefferson": 40.0, "bench back": 3.0}}
    lu._ready = True
    return lu


def test_lineup_starter_out_lowers_rating():
    lu = _provider()
    lu._injuries = {"AAA": [{"name": "Star QB", "position": "QB", "status": "Out"}]}
    assert lu._team_adj("AAA") < 0
    assert lu.adj("AAA", "BBB") == (lu._team_adj("AAA"), 0.0)
    assert lu.note("AAA") == "QB Out"


def test_lineup_questionable_is_partial():
    out, ques = _provider(), _provider()
    out._injuries = {"AAA": [{"name": "Star QB", "position": "QB", "status": "Out"}]}
    ques._injuries = {"AAA": [{"name": "Star QB", "position": "QB", "status": "Questionable"}]}
    # a questionable starter is a smaller deduction than a ruled-out one
    assert ques._team_adj("AAA") < 0
    assert abs(ques._team_adj("AAA")) < abs(out._team_adj("AAA"))


def test_lineup_healthy_or_absent_starter_no_adjustment():
    lu = _provider()
    lu._injuries = {"AAA": [{"name": "Star QB", "position": "QB", "status": "Active"}]}
    assert lu._team_adj("AAA") == 0.0
    lu._injuries = {}                                   # not on the report → plays
    assert lu._team_adj("AAA") == 0.0
    assert lu._team_adj("ZZZ") == 0.0                   # unknown team
    assert lu.note("AAA") is None


def test_lineup_skill_player_out_deducts_and_qb_not_double_counted():
    lu = _provider()
    # a QB listed Out routes through the validated QB model; a WR Out deducts his
    # box-score value; a bench RB is below the note threshold.
    lu._injuries = {"AAA": [
        {"name": "Star QB", "position": "QB", "status": "Out"},
        {"name": "Justin Jefferson", "position": "WR", "status": "Out"},
        {"name": "Bench Back", "position": "RB", "status": "Out"},
    ]}
    qb_only = lu._qb_adj("AAA")
    assert qb_only < 0
    assert lu._skill_adj("AAA") == pytest.approx(-43.0)       # WR 40 + RB 3
    assert lu._team_adj("AAA") == pytest.approx(qb_only - 43.0)
    note = lu.note("AAA")
    assert "QB Out" in note and "Jefferson out" in note and "Back" not in note


def test_same_player_matching():
    assert _same_player("Patrick Mahomes", "patrick mahomes")
    assert _same_player("Gardner Minshew II", "Gardner Minshew")
    assert not _same_player("Josh Allen", "Kyler Murray")


# -- precomputed skill-value template (predict-time reads this, not raw box) --

def test_compute_value_table_empty_safe():
    import sports.nfl.lineup as L
    assert L.compute_value_table(pd.DataFrame(), pd.DataFrame()).empty


def test_load_value_table_prefers_stored_template(monkeypatch):
    import sports.nfl.lineup as L
    from sports.nfl import database as D
    table = pd.DataFrame({"Player": ["Sentinel"], "Team": ["AAA"],
                          "GP": [16], "Elo": [40.0]})
    monkeypatch.setenv("MONGODB_URI", "mongodb://stub")
    monkeypatch.setattr(D, "get_player_values", lambda: table)
    assert list(L._load_value_table()["Player"]) == ["Sentinel"]


def test_value_table_feeds_skill_injury_adjustment(monkeypatch):
    import sports.nfl.lineup as L
    # skill values come from the template; QB value stays computed from qb_starts
    table = pd.DataFrame({"Player": ["Justin Jefferson", "Bench Back"],
                          "Team": ["AAA", "AAA"], "GP": [16, 16], "Elo": [40.0, 3.0]})
    monkeypatch.setattr(L, "_fetch_injuries",
                        lambda: {"AAA": [{"name": "Justin Jefferson",
                                          "position": "WR", "status": "Out"}]})
    lu = L.NFLLineup(qb_starts=pd.DataFrame(), value_table=table)
    lu._ensure()
    assert lu._skill_adj("AAA") == pytest.approx(-40.0)
    assert lu._team_adj("AAA") == pytest.approx(-40.0)   # no QB out; profiles empty


def test_predictions_payload_is_json_serializable(predictions):
    # an all-None optional column (e.g. Lineup_Note with nothing flagged) must not
    # become NaN — FastAPI's response render rejects NaN (allow_nan=False) -> 500
    from fastapi.encoders import jsonable_encoder
    from starlette.responses import JSONResponse
    payload = jsonable_encoder(predictions.to_dict(orient="records"))
    JSONResponse(payload).render(payload)                       # raises on NaN
    assert all(r["Lineup_Note"] is None or isinstance(r["Lineup_Note"], str)
               for r in payload)
