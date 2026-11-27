"""The TransBO history scope shares optimizer eligibility without its fit cap."""

from copy import deepcopy

import pytest

from app import app
from src.core.prior_utils import RDKIT_AVAILABLE


def payload():
    return {
        'columns': ['X', 'Source', 'Temperature', 'Y'],
        'data': [
            [0, 'A', 50, 1],
            [1, 'B', 50, 2],
            ['', 'A', 50, 3],
            [2, 'A', 52, 4],
            [3, 'A', 51, ''],
            [2, 'A', 52, 4],
        ],
        'features': [{'name': 'X', 'type': 'continuous', 'range': '[0, 3]'}],
        'objectives': [{'name': 'Y', 'type': 'maximize', 'importance': 100}],
        'priors': [
            {'name': 'Source', 'col_type': 'categorical', 'target_value': 'A'},
            {'name': 'Temperature', 'col_type': 'numerical', 'target_value': 50, 'tolerance': 2},
        ],
        'prior_combine': 'multiply',
        'tweaks': {'max_gp_rows': 1},
    }


def post(body):
    with app.test_client() as client:
        return client.post('/transfer_trend_scope', json=body)


def test_scope_keeps_boundary_matches_duplicates_and_original_rows_without_gp_cap():
    request = payload()
    response = post(request)
    assert response.status_code == 200, response.get_json()
    result = response.get_json()
    assert result['row_indices'] == [0, 3, 5]
    assert result['total_rows'] == 6
    assert result['valid_rows'] == 4
    assert result['matched_rows'] == result['eligible_rows'] == 3
    assert result['prior_count'] == 2
    # Boundary matches have zero smooth relevance but remain eligible.
    assert result['prior_stats']['Temperature']['n_eligible'] == 4
    with app.test_client() as client:
        preview = client.post('/transfer_selection_preview', json=request).get_json()
    assert preview['eligible_rows'] == result['eligible_rows']
    assert preview['rows_to_fit'] == 1


def test_average_uses_union_of_only_positively_weighted_prior_rules():
    request = payload()
    request['data'] = [[0, 'A', 50, 1], [1, 'B', 50, 2], [2, 'A', 55, 3], [3, 'B', 55, 4]]
    request['priors'][1]['tolerance'] = 0
    request['prior_combine'] = 'average'
    assert post(request).get_json()['row_indices'] == [0, 1, 2]
    request['priors'][1]['prior_weight'] = 0
    assert post(request).get_json()['row_indices'] == [0, 2]
    request['priors'][0]['prior_weight'] = 0
    assert post(request).status_code == 400
    request['priors'][1]['prior_weight'] = 100
    assert post(request).get_json()['row_indices'] == [0, 1]
    # Multiply retains its source-engine all-prior eligibility semantics.
    request['prior_combine'] = 'multiply'
    assert post(request).get_json()['row_indices'] == [0]


def test_no_priors_returns_all_valid_rows_and_an_explicit_prior_count():
    request = payload()
    request['priors'] = []
    response = post(request)
    assert response.status_code == 200, response.get_json()
    assert response.get_json()['row_indices'] == [0, 1, 3, 5]
    assert response.get_json()['prior_count'] == 0


def test_changed_or_empty_prior_target_updates_matches_without_fallback():
    request = payload()
    request['priors'][0]['target_value'] = 'B'
    assert post(request).get_json()['row_indices'] == [1]
    request['priors'][0]['target_value'] = ''
    assert post(request).get_json()['row_indices'] == []


def test_multiobjective_validity_matches_preview_and_preserves_partial_measurements():
    request = payload()
    request['columns'].append('Z')
    request['data'] = [[0, 'A', 50, 1, ''], [1, 'A', 50, '', 2], [2, 'A', 50, '', '']]
    request['objectives'].append({'name': 'Z', 'type': 'minimize'})
    result = post(request).get_json()
    assert result['row_indices'] == [0, 1]
    assert result['valid_rows'] == 2


@pytest.mark.parametrize('prior_type,values,target,similarity,expected', [
    ('amino_acid_sequence', ['MKTW', 'MKAW', 'MKTW', 'YYYY'], 'MKTW', 0.75, [0, 1, 2]),
    ('nucleotide_sequence', ['ACGT', 'ACGA', 'ACGT', 'TTTT'], 'ACGT', 1.0, [0, 2]),
])
def test_sequence_scope_reuses_source_similarity_threshold(prior_type, values, target, similarity, expected):
    request = payload()
    request['data'] = [[index, value, 50, index] for index, value in enumerate(values)]
    request['priors'] = [{'name': 'Source', 'col_type': prior_type, 'target_value': target,
                          'min_similarity': similarity}]
    response = post(request)
    assert response.status_code == 200, response.get_json()
    assert response.get_json()['row_indices'] == expected


@pytest.mark.skipif(not RDKIT_AVAILABLE, reason='RDKit is optional')
def test_smiles_scope_reuses_source_molecular_similarity():
    request = payload()
    request['data'] = [[0, 'CCO', 50, 1], [1, 'CC', 50, 2], [2, 'CCO', 50, 3]]
    request['priors'] = [{'name': 'Source', 'col_type': 'smiles', 'target_value': 'CCO',
                          'min_similarity': 1.0}]
    response = post(request)
    assert response.status_code == 200, response.get_json()
    assert response.get_json()['row_indices'] == [0, 2]


@pytest.mark.parametrize('change', [
    {'prior_combine': 'unknown'},
    {'priors': [{'name': 'Unknown', 'target_value': 'A'}]},
    {'priors': [{'name': 'Temperature', 'col_type': 'numerical', 'target_value': 50, 'tolerance': -1}]},
    {'data': [[0, 'A']]},
    {'features': []},
    {'objectives': [{'name': 'Missing'}]},
])
def test_scope_rejects_invalid_requests(change):
    request = deepcopy(payload())
    request.update(change)
    response = post(request)
    assert response.status_code == 400, response.get_json()
    assert response.get_json()['error']


def test_scope_accepts_empty_dataset_as_no_matches():
    request = payload()
    request['data'] = []
    response = post(request)
    assert response.status_code == 200, response.get_json()
    assert response.get_json()['row_indices'] == []
    assert response.get_json()['valid_rows'] == 0
