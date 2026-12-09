"""The shared /explain payload builder (sports/explain.py).

Pure formatting tests — no data load. The per-sport factor sourcing is tested in
each sport's suite; here we pin the casual wording and the base→final contract.
"""

from sports import explain


def test_factor_direction_impact_and_casual_status():
    out = explain.build_game_explain(
        home="LAD", away="SF", time="7:00 PM",
        base_home_p=0.55, final_home_p=0.60,
        factors={"LAD": [{"player": "Ace", "status": "starting pitcher", "effect": 20.0}],
                 "SF":  [{"player": "Star", "status": "Out", "effect": -18.0}]})
    h, a = out["home_factors"][0], out["away_factors"][0]
    assert h["direction"] == "helps" and h["impact"] == "major"
    assert a["direction"] == "hurts" and a["impact"] == "major"
    assert a["status"] == "out"                 # ESPN "Out" → casual "out"
    assert out["base_home_prob"] == 0.55 and out["final_home_prob"] == 0.60


def test_summary_names_favorite_and_shift_direction():
    out = explain.build_game_explain(
        home="A", away="B", time="",
        base_home_p=0.50, final_home_p=0.56,
        factors={"A": [{"player": "x", "status": "Out", "effect": 6.0}], "B": []})
    assert "leans A" in out["summary"]          # final ≥ 0.5 → home favored
    assert "toward A" in out["summary"]         # +6pt shift toward home


def test_no_factors_reads_as_form_only():
    out = explain.build_game_explain(home="A", away="B", time="",
                                     base_home_p=0.70, final_home_p=0.70, factors={})
    assert "form alone" in out["summary"]
    assert out["home_factors"] == [] and out["away_factors"] == []


def test_tiny_effect_reads_as_even():
    out = explain.build_game_explain(
        home="A", away="B", time="",
        base_home_p=0.50, final_home_p=0.50,
        factors={"A": [{"player": "neutral SP", "status": "starting pitcher", "effect": 0.1}],
                 "B": []})
    assert out["home_factors"][0]["direction"] == "even"
    assert out["home_factors"][0]["impact"] == "slight"


def test_questionable_status_is_game_time_decision():
    out = explain.build_game_explain(
        home="A", away="B", time="",
        base_home_p=0.5, final_home_p=0.48,
        factors={"A": [{"player": "x", "status": "Questionable", "effect": -3.0}], "B": []})
    assert out["home_factors"][0]["status"] == "game-time decision"
