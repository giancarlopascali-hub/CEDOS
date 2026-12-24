"""Regression checks for the same fixed scores in CEDOS trends, estimates and analysis."""

import numpy as np
import pandas as pd
import pytest

from src.core.success import prediction_scores, score_reference, success_values


@pytest.fixture
def example():
    # Same mixed goals, small ranges and incomplete rows as the Auto/JS test.
    goals = [
        dict(name="yield", type="maximize", importance=50),
        dict(name="cost", type="minimize", importance=30),
        dict(name="pH", type="target", target="0", importance=20),
    ]
    rows = pd.DataFrame([
        [0.2, 0.5, -0.4], [0.4, 0.3, 0.1], [20, -8, ""],
        [0.6, 0.2, 0], [0.2, 0.9, 1], ["", 0, 0],
    ], columns=["yield", "cost", "pH"])
    ref = score_reference(rows.iloc[:3], goals)
    return rows, goals, ref


def test_fixed_reference_matches_browser_and_ignores_partial_outliers(example):
    frame, goals, reference = example
    assert reference["baselineRowCount"] == 2
    assert [(v["worst"], v["best"]) for v in reference["objectives"]] == [
        (0.2, 0.4), (-0.5, -0.3), (-0.4, 0)
    ]
    scores = success_values(frame, goals, reference)
    np.testing.assert_allclose(scores["global_success"], [0, 0.95, np.nan, 1.65, -0.9, np.nan])
    assert scores.loc[2, "yield"] == pytest.approx(99)
    tweaks = {"score_reference": reference}
    for i in (0, 1, 3, 4):
        _, global_percent = prediction_scores(frame, goals, frame.iloc[i].to_dict(), tweaks)
        assert global_percent == pytest.approx(100 * scores.loc[i, "global_success"])
    assert prediction_scores(frame, goals, frame.iloc[2].to_dict(), tweaks)[1] is None
    assert score_reference(frame, goals)["baselineRowCount"] == 4
    goals[0]["importance"] = 10
    assert prediction_scores(frame, goals, frame.iloc[3].to_dict(), tweaks)[1] == 141.67
    for goal in goals:
        goal["importance"] = 0
    assert prediction_scores(frame, goals, frame.iloc[3].to_dict(), tweaks)[1] == 150


def test_stale_goals_and_bad_bounds_are_rejected(example):
    frame, goals, reference = example
    tweaks = {"score_reference": reference}
    goals[2]["target"] = "5"
    with pytest.raises(ValueError, match="reference"):
        score_reference(frame, goals, tweaks)
    goals[2]["target"] = 0
    reference["objectives"][0]["best"] = float("inf")
    with pytest.raises(ValueError, match="reference"):
        score_reference(frame, goals, tweaks)


def test_no_joint_reference_never_fabricates_global_success(example):
    frame, goals, _ = example
    for partial in (frame.iloc[[2, 5]], frame.iloc[:1]):
        reference = score_reference(partial, goals)
        assert reference["status"] == "pending"
        assert "global_success" not in success_values(partial, goals, reference)
        assert prediction_scores(partial, goals, frame.iloc[0].to_dict(), {})[1] is None


def test_sa_uses_complete_experiments_for_global_model_and_preserves_group_gaps(example):
    from src.core.sa import run_sa

    frame, goals, reference = example
    frame["group"] = ["A", "A", "B", "A", "B", "B"]
    frame["level"] = ["X", "Y", "Z", "X", "Y", "Z"]
    features = [dict(name=name, type="categorical") for name in ("group", "level")]
    _, interactions, _, _, _, names, meta = run_sa(
        frame, features, goals, {"score_reference": reference})
    assert names[-1] == "global_success"
    assert meta["complete_scored_rows"] == 4
    assert meta["score_reference"]["baselineRowCount"] == 2
    grid = interactions["group vs level"]["global_success"]
    row = grid["z"][grid["y"].index("B")]
    assert np.isnan(row[grid["x"].index("Z")])
    assert row[grid["x"].index("Y")] == pytest.approx(-0.9)
    assert grid["z"][grid["y"].index("A")][grid["x"].index("X")] == pytest.approx(1.65)


def test_sa_estimator_numeric_strings_and_constraints_are_separate_from_success():
    from src.core.sa import estimate_sa

    frame = pd.DataFrame({"x": [0, 1, 2, 3], "a": ["10", "20", "", "40"], "b": [9, 8, 7, 6]})
    features = [dict(name="x", type="continuous")]
    goals = [dict(name="a", type="maximize"), dict(name="b", type="minimize")]
    reference = score_reference(frame.iloc[:2], goals)
    predictions, _, per_goal, score, violations = estimate_sa(
        frame, {"x": 2}, features, goals, "linear", {},
        {"score_reference": reference,
         "objective_constraints": [{"objective": "a", "operator": ">=", "value": 35}]})
    assert predictions == {"a": 30, "b": 7}
    assert violations[0]["objective"] == "a"
    assert per_goal == {"a": 200, "b": 200}
    assert score == 200
