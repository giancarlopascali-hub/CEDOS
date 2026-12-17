"""Report TransBO fit statistics for objectives measured on only some training rows."""

import numpy as np


def _repair_partial_fit(metrics):
    if not isinstance(metrics, dict) or not {'actual', 'predicted', 'r2', 'mse'} <= metrics.keys():
        return metrics

    try:
        actual = np.asarray(metrics['actual'], dtype=float)
        predicted = np.asarray(metrics['predicted'], dtype=float)
    except (TypeError, ValueError):
        return metrics
    if actual.ndim != 1 or actual.shape != predicted.shape:
        return metrics
    missing = np.isnan(actual)
    if not missing.any() or missing.all():
        return metrics

    # The transfer engine fits each objective on its own measured rows, but
    # returns the posterior for that objective at every selected row.
    observed = actual[~missing]
    fitted = predicted[~missing]
    finite_pairs = np.isfinite(observed) & np.isfinite(fitted)
    report = dict(metrics, measured_count=int(observed.size), paired_count=int(finite_pairs.sum()))
    if not finite_pairs.all():
        report.update(
            r2=None, mse=None, status='Unavailable',
            message='A measured row has a nonfinite observation or prediction.',
        )
        return report

    residuals = observed - fitted
    squared_error = float(np.dot(residuals, residuals))
    report['mse'] = round(squared_error / observed.size, 4)
    if observed.size < 2 or np.all(observed == observed[0]):
        report.update(r2=None, message='R² requires at least two distinct measured values.')
    else:
        deviations = observed - observed.mean()
        total = float(np.dot(deviations, deviations))
        report['r2'] = round(1 - squared_error / total, 3)
    return report


def normalize_transfer_performance(performance):
    """Repair partial-observation diagnostics while preserving row-aligned arrays."""
    if not isinstance(performance, dict):
        return performance
    return {name: _repair_partial_fit(metrics) for name, metrics in performance.items()}
