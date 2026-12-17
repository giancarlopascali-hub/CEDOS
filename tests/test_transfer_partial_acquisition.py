"""Numerical regression tests for partially observed TransBO experiments."""

import math
from threading import Event

import pandas as pd
import pytest
import torch
from botorch.models import ModelListGP, SingleTaskGP

from src.core import transfer_bo


@pytest.fixture
def partial_model():
    x = torch.linspace(0, 1, 5, dtype=torch.double).unsqueeze(-1)
    y = x.new_tensor([[1, -100], [3, float('nan')], [2, -200], [float('nan'), -400], [4, -300]])
    models = []
    for values in y.T:
        rows = values.isfinite()
        models.append(SingleTaskGP(x[rows], values[rows, None]))
    return ModelListGP(*models).eval(), x, y


def build(partial_model, weights, acq_type='EI', exploration=0.5, batch=1, method='auto'):
    model, x, y = partial_model
    budget = transfer_bo.load_bo_budget(is_cuda=False)
    policy = transfer_bo.select_bo_policy(
        len(weights), weights, acq_type, budget.nehvi_max_objectives, requested_method=method,
    )
    return transfer_bo._build_transfer_acquisition(
        model, x, y, x.new_tensor(weights), policy, budget, exploration, batch,
    )


def test_weighted_ei_incumbent_comes_from_one_jointly_measured_row(partial_model):
    acq, method = build(partial_model, [75, 25])
    assert method == 'weighted_ei'
    assert acq.best_f.item() == pytest.approx(0.75 * 1 - 0.25 * 100)
    assert acq(partial_model[1][:2].unsqueeze(0)).isfinite().all()


def test_no_complete_weighted_score_uses_noisy_ei(partial_model):
    _, x, y = partial_model
    y = y.clone()
    y[:2, 1] = torch.nan
    y[2:, 0] = torch.nan
    model = ModelListGP(SingleTaskGP(x[:2], y[:2, :1]), SingleTaskGP(x[2:], y[2:, 1:])).eval()
    acq, method = build((model, x, y), [65, 35])
    assert method == 'weighted_noisy_ei'
    assert acq(x[1:3].unsqueeze(0)).isfinite().all()


def test_hypervolume_reference_uses_each_objectives_own_measurements(partial_model):
    acq, method = build(partial_model, [50, 50])
    assert method == 'noisy_hypervolume'
    torch.testing.assert_close(acq.ref_point, partial_model[1].new_tensor([0.35, -215.0]))
    assert acq(partial_model[1][2:4].unsqueeze(0)).isfinite().all()


@pytest.mark.parametrize('weights, choice, expected', [
    ([75, 25], 'qLogNEHVI', 'noisy_hypervolume'),
    ([50, 50], 'qLogNParEGO', 'randomized_parego'),
    ([50, 50], 'scalarized-qLogEI', 'weighted_ei'),
])
def test_explicit_multiobjective_method_overrides_automatic_routing(partial_model, weights, choice, expected):
    acq, method = build(partial_model, weights, method=choice)
    assert method == expected and acq._log
    assert acq(partial_model[1][1:2]).isfinite().all()


def test_auto_parego_above_hypervolume_limit_handles_batches(partial_model, monkeypatch):
    monkeypatch.setenv('BO_NEHVI_MAX_OBJECTIVES', '2')
    model, x, y = partial_model
    third_y = -x.square()
    model = ModelListGP(*model.models, SingleTaskGP(x, third_y)).eval()
    acq, method = build((model, x, torch.cat([y, third_y], dim=1)), [1, 1, 1], batch=2)
    assert method == 'randomized_parego'
    assert acq(x[1:3].unsqueeze(0)).isfinite().all()


@pytest.mark.parametrize('batch', [1, 2])
def test_only_single_objective_lcb_uses_exploration(partial_model, batch):
    _, x, y = partial_model
    y = y[:, :1]
    observed = y[:, 0].isfinite()
    x, y = x[observed], y[observed]
    args = SingleTaskGP(x, y).eval(), x, y
    exploit, method = build(args, [100], 'LCB', 0, batch)
    explore, _ = build(args, [100], 'LCB', 1, batch)
    assert method == 'lcb'
    point = x.new_tensor([0.15, 0.85])[:batch].reshape(1, batch, 1)
    assert explore(point).item() > exploit(point).item()


@pytest.mark.parametrize('choice', ['LCB', 'EI'])
def test_constrained_single_candidate_acquisition_supports_feasibility_wrapper(partial_model, choice):
    model, x, y = partial_model
    constraints = [{'objective': 'measurement', 'operator': '>=', 'value': 1.0}]
    budget = transfer_bo.load_bo_budget(is_cuda=False)
    policy = transfer_bo.select_bo_policy(1, [100], choice, budget.nehvi_max_objectives)
    rows = y[:, 0].isfinite()
    acq, _ = transfer_bo._build_transfer_acquisition(
        model.models[0], x[rows], y[rows, :1], x.new_tensor([100]), policy, budget, 0.8, 1, constraints,
    )
    wrapped = transfer_bo.ProbabilityOfFeasibilityAcquisition(acq, {'measurement': model.models[0]}, constraints)
    assert wrapped(x[:1]).isfinite().all()


@pytest.mark.parametrize('force_fallback', [False, True])
def test_partial_objectives_generate_ranked_proposals_and_disclose_fallback(monkeypatch, force_fallback):
    torch.manual_seed(42)
    if force_fallback:
        def fail_to_optimize(**kwargs):
            raise RuntimeError('simulated optimizer error')
        monkeypatch.setattr(transfer_bo, 'optimize_acqf', fail_to_optimize)
    frame = pd.DataFrame({
        'x': [0.0, 0.2, 0.5, 1.0, 1.25], 'context': ['A'] * 5,
        'y': [1, 2, 3, 3.2, 2.8], 'z': [None, 1.3, 0.5, 0.1, 1.0],
    })
    proposals, _, info, _ = transfer_bo.run_transfer_bo_optimization(
        frame, [{'name': 'x', 'type': 'continuous', 'range': '[0, 2]'}],
        [{'name': 'y', 'type': 'maximize', 'importance': 65},
         {'name': 'z', 'type': 'minimize', 'importance': 35}],
        [{'name': 'context', 'col_type': 'categorical', 'target_value': 'A'}],
        {'batch_size': 1, 'acq_type': 'EI'}, torch.device('cpu'), torch.device('cpu'),
    )
    assert len(proposals) == 1 and 0 <= proposals[0]['x'] <= 2
    assert info['acquisition_method'] == 'weighted_ei'
    assert info['acquisition_policy']['key'] == 'scalarized-qLogEI'
    assert info['model_rows_used'] == 5
    if force_fallback:
        assert info['proposal_method'] == 'sobol_fallback'
        assert 'Sobol' in info['proposal_warning']
        assert info['fallback_reason'] == 'RuntimeError'
    else:
        assert info['proposal_method'] == 'acquisition'
        assert 'proposal_warning' not in info


def test_parego_batch_uses_fresh_scalarizations_and_pending_points(monkeypatch):
    pending_points = []
    scalarizations = []
    set_pending = transfer_bo.qLogNParEGO.set_X_pending

    def record_pending(acquisition, X_pending=None):
        if X_pending is not None:
            pending_points.append(X_pending.clone())
        # Noisy EI can move the pending points into its cached baseline.
        return set_pending(acquisition, X_pending)

    def inspect_step(acq_function, q, bounds, **kwargs):
        assert q == 1
        scalarizations.append(acq_function.scalarization_weights.clone())
        point = bounds.new_tensor([[0.21 + 0.4 * len(scalarizations)]])
        return point, acq_function(point)

    monkeypatch.setattr(transfer_bo.qLogNParEGO, 'set_X_pending', record_pending)
    monkeypatch.setattr(transfer_bo, 'optimize_acqf', inspect_step)
    frame = pd.DataFrame({'x': [0.0, 0.2, 0.7, 1.1], 'context': ['A'] * 4,
                          'y': [0, 2, 1, 4], 'z': [2.0, None, 0.5, 1.0]})
    proposals, _, info, _ = transfer_bo.run_transfer_bo_optimization(
        frame, [{'name': 'x', 'type': 'continuous', 'range': '[0, 2]'}],
        [{'name': 'y', 'type': 'maximize', 'importance': 50},
         {'name': 'z', 'type': 'minimize', 'importance': 50}],
        [{'name': 'context', 'col_type': 'categorical', 'target_value': 'A'}],
        {'batch_size': 2, 'multi_objective_method': 'qLogNParEGO'}, torch.device('cpu'), torch.device('cpu'),
    )
    assert info['proposal_method'] == 'acquisition'
    assert info['acquisition_policy']['key'] == 'qLogNParEGO'
    assert len(proposals) == 2 and len(pending_points) == 1
    torch.testing.assert_close(pending_points[0], torch.tensor([[0.61]]))
    assert not torch.equal(*scalarizations)


def _smooth_prior_run(single=False, **controls):
    x = [i / 8 for i in range(9)]
    frame = pd.DataFrame({
        'x': x, 'context': [23.43] * 9,
        'y': [1 + value**2 for value in x],
        'z': [None if i in (0, 4) else round(math.sin(3 * value + 1 / 3) + 2 * value, 4)
              for i, value in enumerate(x)],
    })
    objectives = [{'name': 'z', 'type': 'minimize', 'importance': 35}]
    if not single:
        objectives.insert(0, {'name': 'y', 'type': 'maximize', 'importance': 65})
    return transfer_bo.run_transfer_bo_optimization(
        frame, [{'name': 'x', 'type': 'continuous', 'range': '[0, 1]'}], objectives,
        [{'name': 'context', 'col_type': 'numerical', 'target_value': 100, 'tolerance': 100}],
        {'acq_type': 'EI'}, torch.device('cpu'), torch.device('cpu'), **controls,
    )


def _convergence_error(*args, **kwargs):
    raise transfer_bo.ModelFittingError('All attempts to fit the model have failed.')


@pytest.mark.parametrize('single', [True, False])
def test_fitting_retry_validates_each_objective_before_ranking(monkeypatch, single):
    monkeypatch.setattr(transfer_bo, 'fit_gpytorch_mll', _convergence_error)
    suggestions, _, info, _ = _smooth_prior_run(single)
    checked = info['fit_retry']['objectives']
    assert [fit['label'] for fit in checked] == (
        ["transfer objective 'z'"] if single else ["transfer objective 'y'", "transfer objective 'z'"]
    )
    assert all(fit['attempts'] == 1 for fit in checked)
    assert info['proposal_method'] == 'acquisition'
    assert len(suggestions) == 1


@pytest.mark.parametrize('failure, expected', [
    (transfer_bo.BOModelFitError('invalid posterior'), transfer_bo.TransferGPFitError),
    (transfer_bo.BOCalculationCancelled('cancelled'), transfer_bo.TransferCalculationCancelled),
    (transfer_bo.BOTimeoutExceeded('expired fit'), transfer_bo.TransferGPFitTimeout),
])
def test_failed_or_interrupted_refit_cannot_produce_proposals(monkeypatch, failure, expected):
    monkeypatch.setattr(transfer_bo, 'fit_gpytorch_mll', _convergence_error)
    def fail_refit(*args, **kwargs):
        raise failure
    monkeypatch.setattr(transfer_bo, '_fit_required_model', fail_refit)
    with pytest.raises(expected, match=str(failure)):
        _smooth_prior_run()


def test_cancel_during_primary_failure_skips_refit(monkeypatch):
    cancel = Event()
    def cancel_fit(*args, **kwargs):
        cancel.set()
        _convergence_error()
    monkeypatch.setattr(transfer_bo, 'fit_gpytorch_mll', cancel_fit)
    monkeypatch.setattr(transfer_bo, '_fit_required_model', lambda *args, **kw: pytest.fail('Unexpected refit'))
    with pytest.raises(transfer_bo.TransferCalculationCancelled):
        _smooth_prior_run(cancel_event=cancel)


def test_resource_error_on_primary_fit_is_left_to_row_recovery(monkeypatch):
    def resource_failure(*args, **kwargs):
        raise MemoryError('out of memory')
    monkeypatch.setattr(transfer_bo, 'fit_gpytorch_mll', resource_failure)
    monkeypatch.setattr(transfer_bo, '_fit_required_model', lambda *args, **kw: pytest.fail('Unexpected refit'))
    with pytest.raises(transfer_bo.TransferGPFitError, match='out of memory'):
        _smooth_prior_run()
