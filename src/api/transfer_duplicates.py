"""Check decoded TransBO proposals against the experiments at the requested Priors."""

from decimal import Decimal, InvalidOperation

import pandas as pd
from rdkit import Chem

from src.core.prior_utils import SEQUENCE_PRIOR_TYPES, _is_null_or_empty, _normalise_sequence


def _numeric_identity(value):
    """Compare decimal settings across CSV/JSON spellings without a tolerance."""
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def _smiles_identity(text):
    # Fingerprint equality can conflate different stereoisomers. Compare structures.
    molecule = Chem.MolFromSmiles(text)
    return Chem.MolToSmiles(molecule, isomericSmiles=True) if molecule is not None else text


def _matching_history(dataframe, priors):
    rows = dataframe
    for prior in priors:
        name = prior['name']
        if name not in dataframe:
            raise ValueError(f"No Re-evaluation requires the Prior column '{name}' in the dataset.")
        target = prior.get('target_value')
        kind = prior.get('col_type', 'categorical')
        values = rows[name]
        if kind in SEQUENCE_PRIOR_TYPES:
            key = _normalise_sequence(target, kind)
            if key is None:
                raise ValueError(f"Set a valid target for Prior '{name}' to use No Re-evaluation.")
            matches = values.map(lambda value: _normalise_sequence(value, kind)).eq(key)
        elif _is_null_or_empty(target) or pd.isna(target):
            raise ValueError(f"Set a target for Prior '{name}' to use No Re-evaluation.")
        elif kind == 'numerical':
            key = _numeric_identity(target)
            if key is None:
                raise ValueError(f"Set a finite numerical target for Prior '{name}' to use No Re-evaluation.")
            matches = values.map(_numeric_identity).eq(key)
        elif kind == 'smiles':
            texts = values.dropna().astype(str).str.strip()
            target_text = str(target).strip()
            key = _smiles_identity(target_text)
            # Parse each distinct spelling once. Keep this lookup local to the request.
            matching_texts = {
                text for text in texts.unique()
                if not _is_null_or_empty(text) and (text == target_text or _smiles_identity(text) == key)
            }
            matches = values.astype('string').str.strip().isin(matching_texts)
        else:
            matches = values.astype('string').str.strip().eq(str(target).strip())
        rows = rows.loc[matches.fillna(False)]
    return rows


def _feature_key(values, categorical):
    key = []
    for value, is_category in zip(values, categorical):
        if is_category:
            # BO's categorical encoder preserves labels verbatim and maps blanks to 'None'.
            label = 'None' if pd.isna(value) or not str(value).strip() else str(value)
            key.append(label)
        else:
            number = _numeric_identity(value)
            if number is None:
                return None
            key.append(number)
    return tuple(key)


def _filter_constraint_status(status, kept):
    reports = (status or {}).get('candidates')
    if not reports:
        return status
    selected = [reports[index] for index in kept]
    all_feasible = all(report['likely_feasible'] for report in selected)
    status = dict(status, candidates=selected, all_likely_feasible=all_feasible)
    if all_feasible:
        status.pop('message', None)
    else:
        best = max(report['probability'] for report in selected)
        status['message'] = (
            'At least one returned candidate has low predicted feasibility for an '
            f'objective constraint (best predicted feasibility: {best:.1%}).'
        )
    return status


def filter_transfer_duplicates(operation_result, dataframe, features, priors, tweaks):
    """Remove repeats at the exact requested conditions, including pending runs."""
    suggestions, performance, transfer, constraint_status = operation_result
    if not tweaks.get('avoid_reval') or not suggestions:
        return operation_result

    feature_names = [feature['name'] for feature in features]
    categorical = [feature.get('type') == 'categorical' for feature in features]
    history = _matching_history(dataframe, priors)
    seen = set()
    for row in history[feature_names].itertuples(index=False, name=None):
        key = _feature_key(row, categorical)
        if key is not None:
            seen.add(key)

    kept = []
    for index, suggestion in enumerate(suggestions):
        key = _feature_key((suggestion[name] for name in feature_names), categorical)
        if key is None:
            raise ValueError('TransBO returned an invalid numerical feature value. Generate a new batch.')
        if key not in seen:
            kept.append(index)
            seen.add(key)
    proposed = len(suggestions)
    returned = len(kept)
    if returned == proposed:
        return operation_result
    scope = ' at the current Prior targets' if priors else ' in the dataset'
    if not kept:
        raise ValueError(
            'No Re-evaluation removed every proposed experiment because the same '
            f'settings are already recorded or pending{scope}. '
            'Try a larger batch, adjust the feature ranges, or turn off No Re-evaluation to allow repeats.'
        )
    duplicate_filter = {
        'proposed': proposed, 'returned': returned, 'rejected': proposed - returned,
        'message': (
            f'No Re-evaluation returned {returned} of {proposed} proposed experiments. '
            'Repeated settings were removed.'
        ),
    }
    return (
        [suggestions[index] for index in kept], performance,
        dict(transfer, duplicate_filter=duplicate_filter),
        _filter_constraint_status(constraint_status, kept),
    )
