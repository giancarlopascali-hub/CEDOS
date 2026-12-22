"""Read analyzer CSV or JSON without adding identifiers to the instruments' data."""

import csv
import io
import json

from src.auto_measurements import objective_headers, ordered_measurements


def csv_results(text, batch, label="Readout"):
    reader = csv.reader(io.StringIO(text.lstrip("\ufeff"), newline=""), strict=True)
    try:
        headers = [s.strip() for s in next(reader, [])]
        objective_headers(headers, batch["objective_names"], label)
        rows = []
        for values in reader:
            # A final line terminator adds no row. Explicit placeholders (including
            # a quoted empty string for one objective) keep their positions.
            if len(values) > len(headers):
                raise ValueError(f"{label}: too many fields on line {reader.line_num}.")
            values += [""] * (len(headers) - len(values))
            rows.append(dict(zip(headers, values)))
    except csv.Error as exc:
        raise ValueError(f"{label}: incomplete or malformed CSV on line {reader.line_num}.") from exc
    return ordered_measurements(rows, batch, label)


def _unique_fields(pairs):
    row = {}
    for name, value in pairs:
        name = name.strip()
        if name in row:
            raise ValueError(f"Readout: duplicate field '{name}'.")
        row[name] = value
    return row


def instrument_results(frame, batch):
    text = frame.decode("utf-8-sig")
    if not text.lstrip().startswith(("[", "{")):
        return csv_results(text, batch)
    data = json.loads(text, object_pairs_hook=_unique_fields)
    if isinstance(data, dict) and isinstance(data.get("rows"), list):
        for key in ("campaign_id", "proposal_id"):
            if key in data and data[key] != batch[key]:
                raise ValueError("The readout belongs to a different batch.")
        data = data["rows"]
    if isinstance(data, dict):
        data = [data]
    return ordered_measurements(data, batch)
