"""Shared validation for the IMEX reader and the CEDOS batch endpoint."""

from decimal import Decimal, InvalidOperation
import math


def same_setting(value, expected):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return False
    if isinstance(expected, str):  # Preserve categorical codes such as "001".
        return str(value).strip() == expected.strip()
    try:
        return Decimal(str(value).strip()) == Decimal(str(expected))
    except (InvalidOperation, ValueError):
        return False


def objective_headers(headers, objectives, label):
    names = [key.strip() for key in headers]
    if not all(names) or len(names) != len(set(names)):
        raise ValueError(f"{label}: column names must be non-empty and unique.")
    mapping = {}
    for name in objectives:
        aliases = [key for key in (name, f"{name} (Result)") if key in names]
        if not aliases:
            raise ValueError(f"{label}: missing objective column '{name}'.")
        if len(aliases) > 1 or aliases[0] in mapping.values():
            raise ValueError(f"{label}: duplicate columns for '{name}'.")
        mapping[name] = aliases[0]
    return mapping


def ordered_measurements(rows, batch, label="Readout"):
    """Allow empty measurements, including an explicitly empty experiment.

    Send a nonempty wrong-length batch to CEDOS for its stop-and-alert path.
    Never validate positions against shifted rows or partially apply a batch.
    """
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{label}: waiting for data rows.")
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{label}: each experiment must be a measurement object.")
    headers = set().union(*(row.keys() for row in rows))
    names = objective_headers(headers, batch["objective_names"], label)
    proposed = batch["rows"]
    results = []
    for i, row in enumerate(rows):
        where = f"{label}, experiment {i + 1}"
        if len(rows) == len(proposed):
            for key, expected in proposed[i].items():
                if key in names or key not in row or expected in (None, ""):
                    continue
                if not same_setting(row[key], expected):
                    raise ValueError(f"{where}: '{key}' differs from the proposal. Check order and Prior Targets.")
        measured = {}
        for name, header in names.items():
            value = row.get(header)
            if isinstance(value, str):
                value = value.strip()
            if value is None or value == "":
                measured[name] = ""
                continue
            try:
                if isinstance(value, bool) or "_" in str(value) or not math.isfinite(float(value)):
                    raise ValueError
            except (ValueError, TypeError, OverflowError):
                raise ValueError(f"{where}: '{name}' must be a finite number or blank.") from None
            measured[name] = value
        results.append(measured)
    return results
