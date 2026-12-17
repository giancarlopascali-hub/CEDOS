import math

import pytest

from src.api.transfer_performance import normalize_transfer_performance


def partial_fit(actual, predicted):
    # These are the statistics emitted when the engine includes an unmeasured row.
    return {'actual': actual, 'predicted': predicted, 'r2': 1.0, 'mse': math.nan}


def test_multiobjective_partial_measurements_use_paired_predictions_for_each_objective():
    first = partial_fit([1, math.nan, 5], [2, 100, 4])
    second = partial_fit([None, 3, 5], [math.nan, 4, 2])
    repaired = normalize_transfer_performance({'first': first, 'second': second})
    assert (repaired['first']['mse'], repaired['first']['r2']) == (1.0, 0.75)
    assert (repaired['second']['mse'], repaired['second']['r2']) == (5.0, -4.0)
    for name, original in [('first', first), ('second', second)]:
        assert repaired[name]['measured_count'] == repaired[name]['paired_count'] == 2
        assert repaired[name]['actual'] is original['actual']
        assert repaired[name]['predicted'] is original['predicted']
        assert math.isnan(original['mse'])


@pytest.mark.parametrize('actual, predicted, expected_mse', [
    ([math.nan, 4], [1, 5], 1.0),
    ([2, 2, math.nan], [1, 2, 3], 0.5),
])
def test_insufficient_or_constant_measurements_keep_mse_only(actual, predicted, expected_mse):
    report = normalize_transfer_performance({'O': partial_fit(actual, predicted)})['O']
    assert report['r2'] is None
    assert report['mse'] == expected_mse
    assert 'distinct measured values' in report['message']


@pytest.mark.parametrize('nonfinite', [math.inf, math.nan, None])
def test_nonfinite_prediction_at_a_measured_row_makes_fit_metrics_unavailable(nonfinite):
    report = normalize_transfer_performance({
        'O': partial_fit([1, math.nan, 3], [1, 2, nonfinite]),
    })['O']
    assert report['r2'] is None and report['mse'] is None
    assert (report['measured_count'], report['paired_count']) == (2, 1)
    assert report['status'] == 'Unavailable'


def test_other_reports_pass_through_including_existing_all_finite_statistics():
    complete = {'actual': [1, 2], 'predicted': [2, 4], 'r2': -9.001, 'mse': 2.5}
    holdout = {'r2': 0.4, 'status': 'Limited'}
    mismatched = partial_fit([1, None], [2])
    original = {'complete': complete, 'holdout': holdout, 'mismatched': mismatched}
    repaired = normalize_transfer_performance(original)
    assert all(repaired[name] is report for name, report in original.items())
