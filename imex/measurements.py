"""Validate complete analyzer batches and bind measurements to the proposed order."""

import csv
import io
import json
import math


def csv_results(text, batch, label):
    reader = csv.reader(io.StringIO(text.lstrip("\ufeff"), newline=""), strict=True)
    try:
        names = [value.strip() for value in next(reader, [])]
        if not names:
            raise ValueError(f"{label} needs a header with the objective names.")
        if len(names) != len(set(names)):
            raise ValueError(f"{label} contains duplicate column names.")
        records = []
        for values in reader:
            if not any(value.strip() for value in values):
                continue
            if len(values) != len(names):
                raise ValueError(f"{label} row {reader.line_num} has {len(values)} columns, expected {len(names)}.")
            records.append(dict(zip(names, (value.strip() for value in values))))
    except csv.Error as exc:
        raise ValueError(f"Invalid CSV in {label} at line {reader.line_num}: {exc}") from exc
    return ordered_results(records, batch, label)


def instrument_results(frame, batch):
    text = frame.decode("utf-8-sig").strip()
    if not text.startswith(("[", "{")):
        return csv_results(text, batch, "Readout")
    data = json.loads(text)
    if isinstance(data, dict) and isinstance(data.get("rows"), list):
        for key in ("campaign_id", "proposal_id"):
            if key in data and data[key] != batch[key]:
                raise ValueError("The readout belongs to a different batch.")
        data = data["rows"]
    if isinstance(data, dict):
        data = [data]
    return ordered_results(data, batch, "Readout")


def ordered_results(records, batch, label):
    ids = batch["row_ids"]
    if not isinstance(records, list) or any(not isinstance(row, dict) for row in records):
        raise ValueError(f"{label} must contain a list of measurement rows.")
    if len(records) != len(ids):
        raise ValueError(f"{label} has {len(records)} result rows. Expected {len(ids)} in proposal order.")

    # Existing analyzers that explicitly send identifiers can still return rows
    # out of order. A partial or conflicting set must never fall back to position.
    if any("row_id" in row for row in records):
        keys = [row.get("row_id") for row in records]
        if any(not isinstance(key, str) for key in keys) or set(keys) != set(ids):
            raise ValueError(f"{label} row IDs must match its proposal exactly.")
        by_id = dict(zip(keys, records))
        records = [by_id[key] for key in ids]

    features = set(batch["feature_names"])
    objectives = batch["objective_names"]
    check_features = any(features.intersection(row) for row in records)
    result = []
    for index, (key, row) in enumerate(zip(ids, records), 1):
        where = f"{label}, experiment {index}"
        if check_features and not features.issubset(row):
            raise ValueError(f"{where}: include all feature columns or none of them.")
        proposed = batch["proposed_rows"][key]
        for name in (row.keys() & proposed.keys()) - set(objectives) - {"row_id"}:
            expected = proposed[name]
            if expected in ("", None):  # Excluded dataset column.
                continue
            if str(row[name]).strip() != str(expected).strip():
                raise ValueError(f"{where} changes proposed {name}. Check the row order.")

        measured = {"row_id": key}
        for name in objectives:
            aliases = [header for header in (name, f"{name} (Result)") if header in row]
            if not aliases:
                raise ValueError(f"{where} is missing objective column '{name}'.")
            if len(aliases) != 1:
                raise ValueError(f"{where} has two columns for objective '{name}'.")
            value = row[aliases[0]]
            try:
                number = float(value)
                if isinstance(value, bool) or "_" in str(value) or not math.isfinite(number):
                    raise ValueError
            except (ValueError, TypeError, OverflowError):
                raise ValueError(f"{where} needs a finite number for '{name}'.") from None
            measured[name] = str(value).strip()
        result.append(measured)
    return result
