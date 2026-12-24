"""CEDOS Global Success and its fixed Objectives Trend reference.

The browser owns one reference for the loaded data and goals. Standalone
requests use the same rule on the full submitted data before any filtering.
Model fitting and acquisition functions have their own objective transforms.
"""

import math

import numpy as np
import pandas as pd


def _numeric(frame, name):
    values = frame[name]
    if values.dtype == object or pd.api.types.is_bool_dtype(values):
        values = values.map(lambda x: None if isinstance(x, (bool, np.bool_)) else x)
    values = pd.to_numeric(values, errors="coerce").astype(float)
    return values.where(np.isfinite(values))


def _goal(obj):
    kind = obj.get("type", "maximize")
    if kind not in {"maximize", "minimize", "target"}:
        raise ValueError("Unknown objective goal.")
    target = None
    if kind == "target":
        try:
            target = float(obj.get("target"))
        except (TypeError, ValueError, OverflowError):
            target = math.nan
        if not math.isfinite(target):
            raise ValueError(f"Set a finite target for {obj['name']}.")
    return kind, target


def _utilities(frame, objectives):
    utilities = {}
    for obj in objectives:
        name = obj["name"]
        kind, target = _goal(obj)
        values = _numeric(frame, name)
        if kind == "minimize":
            values = -values
        elif kind == "target":
            values = -(values - target).abs()
        utilities[name] = values.where(np.isfinite(values))
    return pd.DataFrame(utilities, index=frame.index)


def _bounds(values, obj):
    kind, target = _goal(obj)
    worst = float(values.min())
    best = 0.0 if kind == "target" else float(values.max())
    if not math.isfinite(best - worst) or best <= worst:
        return None
    return dict(name=obj["name"], type=kind, target=target, worst=worst, best=best)


def _validate_reference(reference, objectives):
    """Accept frozen bounds outside today's data, but never a different goal."""
    invalid = "Invalid or outdated Global Success reference. Reset the score reference."
    if not isinstance(reference, dict) or reference.get("status") != "ready":
        raise ValueError(invalid)
    entries = reference.get("objectives")
    count = reference.get("baselineRowCount")
    if (not isinstance(entries, list) or len(entries) != len(objectives)
            or type(count) is not int or count < 1):
        raise ValueError(invalid)
    checked = []
    for obj, entry in zip(objectives, entries):
        kind, target = _goal(obj)
        if (not isinstance(entry, dict) or entry.get("name") != obj["name"]
                or entry.get("type") != kind or entry.get("target") != target):
            raise ValueError(invalid)
        worst, best = entry.get("worst"), entry.get("best")
        if (any(type(n) not in (int, float) for n in (worst, best))
                or not math.isfinite(best - worst) or best <= worst
                or (kind == "target" and best != 0)):
            raise ValueError(invalid)
        checked.append(dict(name=obj["name"], type=kind, target=target, worst=worst, best=best))
    return dict(status="ready", baselineRowCount=count, objectives=checked)


def score_reference(frame, objectives, tweaks=None):
    supplied = (tweaks or {}).get("score_reference")
    if supplied is not None:
        return _validate_reference(supplied, objectives)
    complete = _utilities(frame, objectives).dropna()
    entries = [_bounds(complete[obj["name"]], obj) for obj in objectives]
    missing = [obj["name"] for obj, entry in zip(objectives, entries) if entry is None]
    if missing or complete.empty:
        reason = ("Global Success needs complete numeric measurements for every included objective."
                  if complete.empty else "Global Success needs a nonzero reference range for: "
                  + ", ".join(missing) + ".")
        return dict(status="pending", baselineRowCount=len(complete), objectives=[], reason=reason)
    return dict(status="ready", baselineRowCount=len(complete), objectives=entries)


def success_values(frame, objectives, reference):
    """Return fractional scores. Partial experiments retain individual scores only."""
    utilities = _utilities(frame, objectives)
    scores = pd.DataFrame(index=frame.index)
    ready = reference["status"] == "ready"
    for index, obj in enumerate(objectives):
        name = obj["name"]
        values = utilities[name]
        # Individual analysis is still possible before a joint reference exists.
        entry = reference["objectives"][index] if ready else _bounds(values, obj)
        if entry is None:
            scores[name] = np.nan
        else:
            scaled = (values - entry["worst"]) / (entry["best"] - entry["worst"])
            scores[name] = scaled.where(np.isfinite(scaled))
    if ready and len(objectives) > 1:
        weights = np.array([max(0.0, float(obj.get("importance", 100))) for obj in objectives])
        weights = weights / weights.max() if weights.max() > 0 else np.ones_like(weights)
        # np.average propagates missing cells, including zero-weight objectives.
        scores["global_success"] = np.average(scores.to_numpy(), axis=1, weights=weights)
    return scores


def prediction_scores(frame, objectives, predictions, tweaks):
    """Use full precision for the weighted mean and round only for presentation."""
    reference = score_reference(frame, objectives, tweaks)
    if reference["status"] != "ready":
        return {obj["name"]: None for obj in objectives}, None
    row = success_values(pd.DataFrame([predictions]), objectives, reference).iloc[0]

    def percent(value):
        return round(float(value) * 100, 2) if math.isfinite(value) else None

    individual = {obj["name"]: percent(row[obj["name"]]) for obj in objectives}
    return individual, percent(row["global_success"] if len(objectives) > 1 else row.iloc[0])
