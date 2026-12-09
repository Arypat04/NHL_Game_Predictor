"""MLB predictor, team-constant and database tests."""

import pytest

from sports.mlb import database as mlb_database
from conftest import PUBLIC_PREDICTION_COLS, first_date_with_games
from sports.mlb.predictor import MLBPredictor, SCHEDULE_CSV
from sports.mlb.teams import TEAM_ID_TO_ABBREV, VALID_ABBREVS, VALID_TEAM_IDS


@pytest.fixture(scope="module")
def predictor():
    return MLBPredictor()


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


def test_predicted_winner_uses_inclusive_half_threshold(predictions):
    # MLB picks the home team when Home_Win_Prob >= 0.5
    for _, row in predictions.iterrows():
        assert (row["Predicted_Winner"] == row["Home"]) == (row["Home_Win_Prob"] >= 0.5)


def test_one_row_per_matchup(predictions):
    keys = ["_".join(sorted([r["Home"], r["Away"]])) for _, r in predictions.iterrows()]
    assert len(keys) == len(set(keys))


def test_unknown_date_returns_none(predictor):
    assert predictor.predict_date("1990-06-15") is None


# -- team constants -----------------------------------------------------------

def test_athletics_is_ath_not_oak():
    assert TEAM_ID_TO_ABBREV[133] == "ATH"
    assert "OAK" not in VALID_ABBREVS


def test_t_prefixed_teams_are_valid():
    # Guard against the startswith("T") filter bug that dropped these.
    assert {"TOR", "TBR", "TEX"}.issubset(VALID_ABBREVS)


def test_thirty_teams():
    assert len(VALID_TEAM_IDS) == 30
    assert len(VALID_ABBREVS) == 30


# -- database document cleaning (pure, no Mongo) ------------------------------

def test_clean_doc_handles_slash_keys_and_coercion():
    doc = mlb_database._clean_doc({
        "P_K/BB": "2.5", "HR": "1", "OBP": "0.340", "Unnamed: 0": "junk", "Team": "NYY",
    })
    assert "unnamed" not in str(doc)
    assert doc["p_k_bb"] == 2.5            # "/" normalized to "_"
    assert doc["hr"] == 1.0 and isinstance(doc["hr"], float)
    assert doc["obp"] == 0.340
    assert doc["team"] == "NYY"


# -- player-value model + live lineup provider (pure, injected state) ---------

import pandas as pd  # noqa: E402
from sports.mlb import pitcher_value  # noqa: E402
from sports.mlb import player_value  # noqa: E402
from sports.mlb.lineup import MLBLineup  # noqa: E402


def test_player_values_safe_on_empty():
    assert player_value.player_values(pd.DataFrame(), pd.DataFrame()).empty
    assert player_value.value_map(pd.DataFrame(), pd.DataFrame()) == {}


def _provider():
    lu = MLBLineup(box=pd.DataFrame())
    lu._values = {"LAD": {"shohei ohtani": 35.0, "mookie betts": 30.0, "utility guy": 3.0}}
    lu._injuries = {}
    lu._ready = True
    return lu


def test_hitter_out_lowers_rating():
    import sports.mlb.lineup as L
    lu = _provider()
    lu._injuries = {"LAD": [{"name": "Shohei Ohtani", "status": "Out"}]}
    # the raw per-player value model still computes the deduction ...
    assert lu._team_adj("LAD") == pytest.approx(-35.0)
    # ... but the hitter-availability signal is DISABLED in production
    # (ADJ_SCALE=0 — net-negative vs team-only Elo in both lineup gates), so the
    # applied adjustment and the UI note are suppressed.
    assert L.ADJ_SCALE == 0.0
    assert lu.adj("LAD", "SF") == (0.0, 0.0)
    assert lu.note("LAD") is None


def test_multiple_outs_sum():
    lu = _provider()
    lu._injuries = {"LAD": [{"name": "Shohei Ohtani", "status": "Out"},
                            {"name": "Mookie Betts", "status": "Out"}]}
    assert lu._team_adj("LAD") == pytest.approx(-65.0)


def test_pitcher_or_unknown_name_ignored():
    lu = _provider()
    # a pitcher isn't in the hitter value map → no deduction
    lu._injuries = {"LAD": [{"name": "Some Pitcher", "status": "Out"}]}
    assert lu._team_adj("LAD") == 0.0
    assert lu._team_adj("ZZZ") == 0.0
    assert lu.note("LAD") is None


# -- precomputed value template (predict-time reads this, not raw box) --------

def test_compute_value_table_empty_safe():
    import sports.mlb.lineup as L
    assert L.compute_value_table(pd.DataFrame(), pd.DataFrame()).empty


def test_load_value_table_prefers_stored_template(monkeypatch):
    import sports.mlb.lineup as L
    from sports.mlb import database as D
    table = pd.DataFrame({"Player": ["Sentinel"], "Team": ["LAD"],
                          "GP": [120], "Elo": [25.0]})
    monkeypatch.setenv("MONGODB_URI", "mongodb://stub")
    monkeypatch.setattr(D, "get_player_values", lambda: table)
    assert list(L._load_value_table()["Player"]) == ["Sentinel"]


def test_value_table_feeds_injury_adjustment(monkeypatch):
    import sports.mlb.lineup as L
    table = pd.DataFrame({"Player": ["Shohei Ohtani", "Utility Guy"],
                          "Team": ["LAD", "LAD"], "GP": [150, 80], "Elo": [35.0, 3.0]})
    monkeypatch.setattr(L, "_fetch_injuries",
                        lambda: {"LAD": [{"name": "Shohei Ohtani", "status": "Out"}]})
    lu = L.MLBLineup(value_table=table)
    lu._ensure()
    # the template feeds the raw value model (deduction computed) ...
    assert lu._team_adj("LAD") == pytest.approx(-35.0)
    # ... but the applied adjustment is zeroed while the signal is disabled.
    assert lu.adj("LAD", "SF") == (0.0, 0.0)


# -- starting-pitcher quality model (pure, no network) ------------------------

def _sp_frame():
    """One team, three starters cycled across a season: an ace (K-heavy, few BB),
    a mid-rotation arm, and a weak spot-starter (BB-heavy, few K)."""
    specs = {"Ace": (6.0, 1, 10, 1), "Mid": (5.0, 2, 5, 3), "Spot": (4.0, 4, 2, 5)}
    seq = ["Ace", "Mid", "Spot"] * 9          # 27 starts, 9 each (> MIN_PRIOR)
    base = pd.Timestamp("2024-04-01")
    rows = [(base + pd.Timedelta(days=2 * i), 2024, "LAD", name, *specs[name])
            for i, name in enumerate(seq)]
    return pd.DataFrame(rows, columns=["Date", "Season", "Team", "Pitcher",
                                       "IP", "ER", "K", "BB"])


def test_pitcher_quality_safe_on_empty():
    assert pitcher_value.as_of_quality(pd.DataFrame()).empty
    assert pitcher_value.historical_deltas(pd.DataFrame()) == {}
    assert pitcher_value.pitcher_quality_table(pd.DataFrame()).empty
    assert pitcher_value.team_profiles(pd.DataFrame()) == {}


def test_pitcher_quality_has_no_outcome_leakage():
    q = pitcher_value.as_of_quality(_sp_frame()).sort_values("Date")
    ace = q[q["Pitcher"] == "Ace"].sort_values("Date")
    # the ace's FIRST start is valued near league average, never his own dominance
    assert ace.iloc[0]["quality"] < 1.0
    # once he has a track record his as-of quality climbs toward his true level
    # (shrinkage keeps it below the raw ~2.8, but well above the league start)
    assert ace.iloc[-1]["quality"] > 1.5
    assert ace.iloc[-1]["quality"] > ace.iloc[0]["quality"] + 1.0


def test_ace_positive_delta_spot_negative():
    q = pitcher_value.as_of_quality(_sp_frame())
    ace_last = q[q["Pitcher"] == "Ace"].sort_values("Date").iloc[-1]
    spot_last = q[q["Pitcher"] == "Spot"].sort_values("Date").iloc[-1]
    assert ace_last["delta"] > 0                       # ace lifts the team above its typical starter
    assert spot_last["delta"] < 0                      # spot-starter drops it below
    assert pitcher_value.delta_to_elo(ace_last["delta"]) > 0
    assert pitcher_value.delta_to_elo(spot_last["delta"]) < 0


def test_team_profiles_and_starter_delta():
    prof = pitcher_value.team_profiles(_sp_frame(), 2024)
    assert "LAD" in prof and "Ace" in prof["LAD"]["pitchers"]
    assert pitcher_value.starter_delta(prof["LAD"], "Ace") > 0
    assert pitcher_value.starter_delta(prof["LAD"], "Spot") < 0
    # an unknown probable starter yields no adjustment (never a guess)
    assert pitcher_value.starter_delta(prof["LAD"], "Nobody McNoone") == 0.0
    assert pitcher_value.starter_delta({}, "Ace") == 0.0


# -- pitcher-quality signal wired into the lineup provider --------------------

def _pitcher_profiles():
    """Both teams rate an ace at +2.0 and a spot-starter at −2.0 vs a 0 baseline."""
    pit = {"Ace Pitcher": 2.0, "Spot Guy": -2.0}
    return {"LAD": {"baseline": 0.0, "pitchers": pit},
            "SF": {"baseline": 0.0, "pitchers": pit}}


def _empty_value_table():
    return pd.DataFrame(columns=["Player", "Team", "GP", "Elo"])


def test_compute_pitcher_profiles_empty_safe():
    import sports.mlb.lineup as L
    assert L.compute_pitcher_profiles(pd.DataFrame()) == {}


def test_probable_ace_lifts_team_spot_drops(monkeypatch):
    import sports.mlb.lineup as L
    monkeypatch.setattr(L, "_fetch_injuries", lambda: {})
    monkeypatch.setattr(L, "_fetch_probable_starters",
                        lambda d: {"LAD": "Ace Pitcher", "SF": "Spot Guy"})
    lu = L.MLBLineup(value_table=_empty_value_table(), pitcher_profiles=_pitcher_profiles())
    h, a = lu.adj("LAD", "SF", "2025-06-15")
    assert h == pytest.approx(L.pitcher_value.delta_to_elo(2.0))    # ace: +SCALE*2
    assert a == pytest.approx(L.pitcher_value.delta_to_elo(-2.0))   # spot: −SCALE*2
    assert h > 0 and a < 0


def test_unknown_probable_starter_no_adjustment(monkeypatch):
    import sports.mlb.lineup as L
    monkeypatch.setattr(L, "_fetch_injuries", lambda: {})
    monkeypatch.setattr(L, "_fetch_probable_starters", lambda d: {"LAD": "Nobody McNoone"})
    lu = L.MLBLineup(value_table=_empty_value_table(), pitcher_profiles=_pitcher_profiles())
    assert lu.adj("LAD", "SF", "2025-06-15") == (0.0, 0.0)


def test_no_date_means_no_pitcher_fetch_or_adj(monkeypatch):
    import sports.mlb.lineup as L
    monkeypatch.setattr(L, "_fetch_injuries", lambda: {})
    calls = {"n": 0}

    def spy(d):
        calls["n"] += 1
        return {"LAD": "Ace Pitcher"}
    monkeypatch.setattr(L, "_fetch_probable_starters", spy)
    lu = L.MLBLineup(value_table=_empty_value_table(), pitcher_profiles=_pitcher_profiles())
    # hitter signal disabled + no date → team-only Elo, and the feed isn't touched
    assert lu.adj("LAD", "SF") == (0.0, 0.0)
    assert calls["n"] == 0


def test_pitcher_note_names_the_starter(monkeypatch):
    import sports.mlb.lineup as L
    monkeypatch.setattr(L, "_fetch_injuries", lambda: {})
    monkeypatch.setattr(L, "_fetch_probable_starters", lambda d: {"LAD": "Ace Pitcher"})
    lu = L.MLBLineup(value_table=_empty_value_table(), pitcher_profiles=_pitcher_profiles())
    note = lu.note("LAD", "2025-06-15")
    assert note is not None and "Pitcher" in note and "SP+" in note


# -- /explain breakdown -------------------------------------------------------

def test_factors_name_probable_starters(monkeypatch):
    import sports.mlb.lineup as L
    monkeypatch.setattr(L, "_fetch_injuries", lambda: {})
    monkeypatch.setattr(L, "_fetch_probable_starters",
                        lambda d: {"LAD": "Ace Pitcher", "SF": "Spot Guy"})
    lu = L.MLBLineup(value_table=_empty_value_table(), pitcher_profiles=_pitcher_profiles())
    f = lu.factors("LAD", "SF", "2025-06-15")
    assert [x["player"] for x in f["LAD"]] == ["Ace Pitcher"]
    assert f["LAD"][0]["status"] == "starting pitcher"
    assert f["LAD"][0]["effect"] > 0 and f["SF"][0]["effect"] < 0   # ace helps, spot hurts


def test_explain_date_has_per_game_breakdown(predictor):
    date = first_date_with_games(predictor, SCHEDULE_CSV)
    rows = predictor.explain_date(date)
    assert rows and isinstance(rows, list)
    r = rows[0]
    for key in ("Home", "Away", "base_home_prob", "final_home_prob",
                "home_factors", "away_factors", "summary"):
        assert key in r
    assert 0.0 <= r["base_home_prob"] <= 1.0 and 0.0 <= r["final_home_prob"] <= 1.0


def test_predictions_payload_is_json_serializable(predictions):
    # an all-None optional column (e.g. Lineup_Note with nothing flagged) must not
    # become NaN — FastAPI's response render rejects NaN (allow_nan=False) -> 500
    from fastapi.encoders import jsonable_encoder
    from starlette.responses import JSONResponse
    payload = jsonable_encoder(predictions.to_dict(orient="records"))
    JSONResponse(payload).render(payload)                       # raises on NaN
    assert all(r["Lineup_Note"] is None or isinstance(r["Lineup_Note"], str)
               for r in payload)
