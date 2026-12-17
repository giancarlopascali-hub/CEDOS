from types import SimpleNamespace
import time

import pytest
import torch

from src.core import transfer_validation


@pytest.mark.parametrize('goal', ['maximize', 'minimize', 'target'])
def test_validation_holds_out_every_measured_row_and_uses_fold_training_noise(monkeypatch, goal):
    x = torch.arange(7.0).reshape(-1, 1)
    y = 3 * x + 1
    y[2] = torch.nan
    seen = []

    def build_model(training_x, training_y, noise):
        assert torch.equal(noise, 0.01 * (training_x + 1))
        values = 3 * training_x + 1
        variance = values.double().var(unbiased=False).item()

        def model_response(points):
            raw = 3 * points + 1
            if goal == 'target':
                return -(raw - 4).square() / variance
            return -raw if goal == 'minimize' else raw

        assert torch.allclose(training_y, model_response(training_x))

        def posterior(held_out):
            assert not set(training_x.flatten().tolist()).intersection(held_out.flatten().tolist())
            seen.extend(held_out.flatten().tolist())
            return SimpleNamespace(mean=model_response(held_out))
        return SimpleNamespace(likelihood=None, posterior=posterior)

    monkeypatch.setattr(transfer_validation, 'ExactMarginalLogLikelihood', lambda *args: None)
    monkeypatch.setattr(transfer_validation, '_fit_required_model', lambda *args, **kwargs: None)
    result = transfer_validation.validate_transfer_predictions(
        x, y, 0.01 * (x + 1), [{'name': 'score', 'type': goal, 'target': 4}], build_model,
        SimpleNamespace(fit_maxiter=25, fit_maxls=50, fit_retries=1), None, lambda: None, None,
    )['score']
    assert sorted(seen) == [0, 1, 3, 4, 5, 6]
    assert (result['folds'], result['observations'], result['r2']) == (5, 6, 1.0)


def test_unavailable_validation_preserves_separate_objective_statuses():
    x = torch.arange(6.0).reshape(-1, 1)
    missing = torch.tensor([1.0, 2.0, 3.0, 4.0, torch.nan, torch.nan])
    y = torch.column_stack((missing, torch.ones(6), x))
    reports = transfer_validation.validate_transfer_predictions(
        x, y, x + 1, [{'name': k} for k in ('a', 'b', 'c')], None, None, None,
        lambda: None, time.monotonic(),
    )
    assert 'five' in reports['a']['message']
    assert 'constant' in reports['b']['message']
    assert 'time budget' in reports['c']['message']
    assert all(report['r2'] is None and report['folds'] == 0 for report in reports.values())
