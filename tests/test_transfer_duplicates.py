import pandas as pd
import pytest

from src.api.transfer_duplicates import filter_transfer_duplicates


FEATURES = [{'name': 'dose', 'type': 'continuous'}, {'name': 'grade', 'type': 'categorical'}]
PRIORS = [
    {'name': 'source', 'col_type': 'categorical', 'target_value': 'A'},
    {'name': 'level', 'col_type': 'numerical', 'target_value': '0', 'tolerance': 10},
]
OPTIONS = {'avoid_reval': True}


def point(dose, grade='01'):
    return {'dose': dose, 'grade': grade}


def result(suggestions, status=None):
    return suggestions, {'Yield': {'r2': 0.8}}, {'model_rows_used': 1}, status or {'candidates': []}


def test_filters_full_history_including_pending_runs_and_repeats_within_batch():
    data = pd.DataFrame([
        ['1.00', '01', ' A ', '0.000', 32],
        [2, '01', 'A', 0, None],       # Pending experiment at these conditions.
        [3, '01', 'A', '0.01', 42],     # Within numerical tolerance, different condition.
        [4, '01', 'a', 0, 52],          # Distinct categorical Prior.
        [5, '1', 'A', 0, 12],           # Distinct categorical feature despite numeric spelling.
        [None, '01', 'A', 0, None],     # Missing numeric setting cannot identify an experiment.
    ], columns=['dose', 'grade', 'source', 'level', 'Yield'])
    suggestions = [point(1), point(2), point(3), point(4), point(5), point('5.00')]
    reports = [{'likely_feasible': index > 1, 'probability': 0.1 * index} for index in range(6)]
    original = result(suggestions, {
        'constrained': True, 'all_likely_feasible': False, 'candidates': reports,
        'message': 'Old warning for a removed candidate.',
    })
    kept, performance, transfer, status = filter_transfer_duplicates(original, data, FEATURES, PRIORS, OPTIONS)
    assert kept == [point(3), point(4), point(5)]
    assert performance is original[1]
    assert transfer['model_rows_used'] == 1
    info = transfer['duplicate_filter']
    assert (info['rejected'], info['returned'], info['proposed']) == (3, 3, 6)
    assert '3 of 6' in info['message']
    assert status['candidates'] == reports[2:5]
    assert status['all_likely_feasible'] and 'message' not in status
    assert len(original[3]['candidates']) == 6


def test_updated_feasibility_warning_only_describes_returned_candidates():
    data = pd.DataFrame([{'dose': 1, 'grade': '01', 'source': 'A', 'level': 0}])
    original = result([point(1), point(2)], {
        'constrained': True, 'all_likely_feasible': False,
        'candidates': [{'likely_feasible': True, 'probability': 0.99},
                       {'likely_feasible': False, 'probability': 0.18}],
    })
    _, _, _, status = filter_transfer_duplicates(original, data, FEATURES, PRIORS, OPTIONS)
    assert not status['all_likely_feasible']
    assert status['candidates'] == original[3]['candidates'][1:]
    assert '18.0%' in status['message']


def test_exact_numeric_and_categorical_feature_identity():
    data = pd.DataFrame([{'dose': '9007199254740993', 'grade': ' 01 ', 'source': 'A', 'level': 0}])
    suggestions = [
        point('9007199254740993.00', ' 01 '), point('9007199254740992', ' 01 '),
        point('9007199254740993', '01'),
    ]
    kept, *_ = filter_transfer_duplicates(result(suggestions), data, FEATURES, PRIORS, OPTIONS)
    assert kept == suggestions[1:]


@pytest.mark.parametrize('kind, target, same, other', [
    ('amino_acid_sequence', 'AcDe', ' acde ', 'ACDF'),
    ('nucleotide_sequence', 'AUG', ' atg ', 'ATC'),
    ('smiles', 'C[C@H](O)Cl', 'O[C@@H](C)Cl', 'C[C@@H](O)Cl'),
])
def test_uses_identity_not_similarity_for_structured_priors(kind, target, same, other):
    priors = [{'name': 'source', 'col_type': kind, 'target_value': target, 'min_similarity': 0.0}]
    data = pd.DataFrame([{'dose': 1, 'grade': '01', 'source': same},
                         {'dose': 2, 'grade': '01', 'source': other}])
    cold_status = {'cold_start': True, 'all_likely_feasible': None, 'candidates': [], 'message': 'No model'}
    original = result([point(1), point(2)], cold_status)
    kept, _, _, status = filter_transfer_duplicates(original, data, FEATURES, priors, OPTIONS)
    assert kept == [point(2)]
    assert status is cold_status


def test_all_repeated_reports_how_to_retry_without_claiming_exhaustion():
    data = pd.DataFrame([{'dose': 2, 'grade': None, 'source': 'A', 'level': 0}])
    with pytest.raises(ValueError, match='Try a larger batch') as error:
        filter_transfer_duplicates(result([point(2, 'None')]), data, FEATURES, PRIORS, OPTIONS)
    assert 'exhaust' not in str(error.value).lower()


@pytest.mark.parametrize('suggestions, priors, options', [
    ([point(1), point(1)], PRIORS, {'avoid_reval': False}),
    ([], PRIORS, OPTIONS),
    (None, PRIORS, OPTIONS),
    ([point(2)], PRIORS, OPTIONS),
])
def test_passes_through_disabled_empty_or_unique_results(suggestions, priors, options):
    data = pd.DataFrame([{'dose': 1, 'grade': '01', 'source': 'A', 'level': 0}])
    original = result(suggestions)
    assert filter_transfer_duplicates(original, data, FEATURES, priors, options) is original


def test_no_prior_fallback_also_checks_pending_experiments():
    data = pd.DataFrame([{'dose': 1, 'grade': '01', 'Yield': None}])
    proposals = result([point(1), point(2)])
    kept, _, _, _ = filter_transfer_duplicates(proposals, data, FEATURES, [], OPTIONS)
    assert kept == [point(2)]
