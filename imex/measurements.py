"""Parse analyzer CSV/JSON batches positionally to match original AutoEDOS-IMEX."""

import csv
import io
import json


def _normalize_row(row, objectives):
    """Map '<objective> (Result)' aliases to '<objective>' without rejecting blanks."""
    if not isinstance(row, dict):
        return {}
    normalized = {}
    for key, value in row.items():
        if key is None:
            continue
        k = str(key).strip()
        v = "" if value is None else (value if isinstance(value, (int, float, bool)) else str(value).strip())
        normalized[k] = v
    for name in objectives or []:
        alias = f"{name} (Result)"
        if name not in normalized and alias in normalized:
            normalized[name] = normalized[alias]
    return normalized


def csv_results(text, batch, label="Readout"):
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff"), newline=""))
    if not reader.fieldnames:
        return []
    objectives = (batch or {}).get("objective_names", [])
    rows = []
    for row in reader:
        if not row or not any(str(v or "").strip() for k, v in row.items() if k is not None):
            continue
        rows.append(_normalize_row(row, objectives))
    return rows


def instrument_results(frame, batch):
    text = frame.decode("utf-8-sig").strip()
    if not text:
        return []
    if not text.startswith(("[", "{")):
        return csv_results(text, batch, "Readout")
    data = json.loads(text)
    if isinstance(data, dict) and isinstance(data.get("rows"), list):
        data = data["rows"]
    if isinstance(data, dict):
        data = [data]
    objectives = (batch or {}).get("objective_names", [])
    return [_normalize_row(row, objectives) for row in data] if isinstance(data, list) else []


def ordered_results(records, batch, label="Readout"):
    if not isinstance(records, list):
        return []
    objectives = (batch or {}).get("objective_names", [])
    return [_normalize_row(row, objectives) for row in records if isinstance(row, dict)]
