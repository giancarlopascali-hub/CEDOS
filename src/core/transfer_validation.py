"""Predictive validation on the selected, prior-weighted TransBO training rows."""

import time

import torch
from gpytorch.mlls import ExactMarginalLogLikelihood
from sklearn.model_selection import KFold

from src.core.bo import _fit_required_model


def validate_transfer_predictions(x, y, noise, objectives, build_model, budget,
                                  cancel_event, check_cancel, deadline):
    """Refit each fold using only its training observations and their original noise."""
    end = time.monotonic() + 60.0
    if deadline is not None:
        end = min(end, deadline - 3.0)
    splitter = KFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    for index, objective in enumerate(objectives):
        check_cancel()
        name = objective['name']
        finite = torch.isfinite(y[:, index])
        raw = y[finite, index:index + 1]
        count = len(raw)
        result = {'r2': None, 'status': 'Unavailable', 'observations': count, 'folds': 0}
        results[name] = result
        if count < 5:
            result['message'] = 'Five-fold validation requires at least five measured observations.'
            continue
        target_goal = objective.get('type') == 'target'
        if target_goal:
            observations = -(raw - float(objective['target'])).square()
        elif objective.get('type') == 'minimize':
            observations = -raw
        else:
            observations = raw
        if torch.all(observations == observations[0]):
            result['message'] = 'Predictive R² is undefined for a constant measured objective.'
            continue

        inputs, variances = x[finite], noise[finite]
        predictions = torch.empty_like(observations)
        try:
            for training, held_out in splitter.split(range(count)):
                check_cancel()
                remaining = end - time.monotonic()
                if remaining < 1:
                    raise TimeoutError('Optional validation reached its time budget.')
                scale = 1.0
                if target_goal:
                    # The transfer model scales squared target error by response variance.
                    # Estimate it on this fold, then put its predictions in common units.
                    variance = raw[training].double().var(unbiased=False).item()
                    if variance > 0:
                        scale = variance
                model = build_model(inputs[training], observations[training] / scale, variances[training])
                likelihood = ExactMarginalLogLikelihood(model.likelihood, model)
                _fit_required_model(
                    likelihood, label=f'validation fold for {name}',
                    maxiter=min(25, budget.fit_maxiter), maxls=budget.fit_maxls,
                    retries=budget.fit_retries, timeout_sec=min(5.0, remaining),
                    cancel_event=cancel_event, deadline=end,
                )
                with torch.no_grad():
                    predictions[held_out] = model.posterior(inputs[held_out]).mean * scale
                result['folds'] += 1
            expected = observations.double()
            residual = expected - predictions.double()
            score = 1.0 - residual.square().sum() / (expected - expected.mean()).square().sum()
            if not torch.isfinite(score):
                raise ValueError('The held-out predictions did not give a finite R².')
            score = score.item()
            result['r2'] = round(score, 3)
            result['status'] = 'Good' if score > 0.7 else 'Limited' if score >= 0.4 else 'Poor'
        except Exception as exc:
            # A failed optional fit must not discard a batch. A user cancellation still stops it.
            check_cancel()
            result['message'] = str(exc)
    return results
