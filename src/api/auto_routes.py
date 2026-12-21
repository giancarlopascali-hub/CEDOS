"""CEDOS ↔ IMEX exchange for identified experiment batches.

Local installations can use the server address. On a shared Space each IMEX
connection URL selects an isolated in-memory exchange in the server process.
"""

from __future__ import annotations

import io
import hashlib
import json
import math
import os
import re
import threading
import time
from copy import deepcopy

import pandas as pd
from flask import Blueprint, g, jsonify, request, send_file

from src.api.hosting import is_hosted_environment


auto_bp = Blueprint("auto", __name__)
_AUTO_STATE_LOCK = threading.RLock()
_IDENTIFIER = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_LEASE_SECONDS = max(5, int(os.environ.get("CEDOS_PROPOSAL_LEASE_SECONDS", "30")))


def _initial_state():
    return {
        "campaign_id": None,
        "optimizer": None,
        "status": "idle",
        "iteration": 0,
        "proposal_id": None,
        "proposal": None,
        "proposal_fingerprint": None,
        "lease_until": 0.0,
        "results": None,
        "results_fingerprint": None,
        "completed_results": {},
    }


_local_exchange = _initial_state()
_exchanges = {}
_EXCHANGE_TIMEOUT = 24 * 60 * 60
_MAX_EXCHANGES = 64


@auto_bp.before_request
def select_exchange():
    if not request.path.startswith("/auto/"):
        return
    key = request.headers.get("X-CEDOS-Exchange")
    if key is None and not is_hosted_environment():
        g.exchange_key = None
        g.exchange = _local_exchange
        return
    if not re.fullmatch(r"[0-9a-f]{64}", key or ""):
        return jsonify(error="Copy the IMEX connection URL from Auto Step 1 in your CEDOS tab.",
                       connection_url_required=True), 400
    g.exchange_key = key
    with _AUTO_STATE_LOCK:
        now = time.monotonic()
        record = _exchanges.get(key)
        if record and now - record["seen"] <= _EXCHANGE_TIMEOUT:
            record["seen"] = now
            g.exchange = record["state"]
        else:
            _exchanges.pop(key, None)
            # A poll on an unused URL reads as idle without reserving server memory.
            g.exchange = _initial_state()


@auto_bp.after_request
def private_exchange_response(response):
    if request.path.startswith("/auto/"):
        response.cache_control.no_store = True
        response.vary.add("X-CEDOS-Exchange")
    return response


def _reserve_exchange():
    """Under the state lock, reserve storage only for a validated proposal."""
    if g.exchange_key is None:
        return True
    now = time.monotonic()
    if g.exchange_key not in _exchanges:
        for key in [k for k, v in _exchanges.items() if now - v["seen"] > _EXCHANGE_TIMEOUT]:
            del _exchanges[key]
        if len(_exchanges) >= _MAX_EXCHANGES:
            finished = [k for k, v in _exchanges.items() if v["state"]["status"] == "cancelled"]
            if not finished:
                return False
            del _exchanges[min(finished, key=lambda k: _exchanges[k]["seen"])]
        _exchanges[g.exchange_key] = {"state": g.exchange, "seen": now}
    g.exchange = _exchanges[g.exchange_key]["state"]
    return True


def _reset_auto_state():
    """Reset the in-memory exchange (used by local integration tests)."""
    with _AUTO_STATE_LOCK:
        _local_exchange.clear()
        _local_exchange.update(_initial_state())
        _exchanges.clear()


def _error(message, status=400):
    return jsonify({"error": message}), status


def _identifier(value, label):
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"{label} must be a nonempty identifier.")
    return value


def _unique_names(value, label, *, allow_empty=False):
    if not isinstance(value, list) or (not value and not allow_empty):
        raise ValueError(f"{label} must be a nonempty list.")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{label} must contain nonempty names.")
    if len(value) != len(set(value)):
        raise ValueError(f"{label} must contain unique names.")
    return value


def _fingerprint(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("The exchange payload contains invalid values.") from exc


def _same_cell(left, right):
    """Compare CSV number strings to their in-memory numeric equivalents."""
    if left == right:
        return True
    try:
        left_number, right_number = float(left), float(right)
        return math.isfinite(left_number) and math.isfinite(right_number) and left_number == right_number
    except (TypeError, ValueError, OverflowError):
        return False


def _valid_feature_value(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return False
    if str(value).strip() == "":
        return False
    if isinstance(value, (int, float)):
        try:
            return math.isfinite(float(value))
        except OverflowError:
            return False
    return True


def _proposal_payload(body):
    if not isinstance(body, dict):
        raise ValueError("A JSON proposal object is required.")
    campaign_id = _identifier(body.get("campaign_id"), "campaign_id")
    proposal_id = _identifier(body.get("proposal_id"), "proposal_id")
    optimizer = body.get("optimizer")
    if optimizer not in {"doe", "bo", "tbo"}:
        raise ValueError("optimizer must be doe, bo or tbo.")
    revision = body.get("dataset_rev")
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
        raise ValueError("dataset_rev must be a nonnegative integer.")
    config_revision = body.get("config_rev")
    if isinstance(config_revision, bool) or not isinstance(config_revision, int) or config_revision < 0:
        raise ValueError("config_rev must be a nonnegative integer.")
    columns = _unique_names(body.get("columns"), "columns")
    if "row_id" in columns:
        raise ValueError("row_id is reserved for exchange identity, not a dataset column.")
    objectives = _unique_names(body.get("objective_names"), "objective_names")
    if any(name not in columns for name in objectives):
        raise ValueError("Every objective name must occur in columns.")
    suggestions = body.get("suggestions")
    features_only = body.get("features_only")
    rows = body.get("rows")
    if not isinstance(suggestions, list) or not suggestions:
        raise ValueError("suggestions must be a nonempty list.")
    if not isinstance(features_only, list) or not isinstance(rows, list):
        raise ValueError("features_only and rows must be lists.")
    if len(suggestions) != len(features_only) or len(rows) != len(suggestions):
        raise ValueError("suggestions, features_only and rows must have the same length.")
    if any(not isinstance(item, dict) for item in suggestions + features_only + rows):
        raise ValueError("Each suggested experiment must be an object.")
    row_ids = [_identifier(row.get("row_id"), "row_id") for row in rows]
    if len(row_ids) != len(set(row_ids)):
        raise ValueError("A proposal cannot repeat a row_id.")
    if any(name not in columns and name != "row_id" for row in rows for name in row):
        raise ValueError("A proposal row contains an unknown dataset column.")
    for index, feature_row in enumerate(features_only):
        if feature_row.get("row_id", row_ids[index]) != row_ids[index]:
            raise ValueError("A features_only row_id does not match its proposal row.")
        if not any(name != "row_id" for name in feature_row):
            raise ValueError("Each features_only row needs at least one feature.")
        if any(name not in columns and name != "row_id" for name in feature_row):
            raise ValueError("features_only references an unknown dataset column.")
        if any(name in objectives for name in feature_row):
            raise ValueError("features_only cannot contain objective columns.")
        for name, value in feature_row.items():
            if name == "row_id":
                continue
            if not _valid_feature_value(value):
                raise ValueError(f"Proposed feature {name} needs a finite scalar value.")
        if any(name not in rows[index] or not _same_cell(value, rows[index][name])
               for name, value in feature_row.items() if name != "row_id"):
            raise ValueError("A proposed feature differs from its pending dataset row.")
    payload = deepcopy(body)
    payload.update({
        "campaign_id": campaign_id,
        "proposal_id": proposal_id,
        "optimizer": optimizer,
        "dataset_rev": revision,
        "config_rev": config_revision,
        "columns": columns,
        "objective_names": objectives,
        "row_ids": row_ids,
    })
    _fingerprint(payload)
    return payload


def _results_payload(body, proposal):
    if not isinstance(body, dict):
        raise ValueError("Results must be an identified JSON object.")
    campaign_id = _identifier(body.get("campaign_id"), "campaign_id")
    proposal_id = _identifier(body.get("proposal_id"), "proposal_id")
    if campaign_id != proposal["campaign_id"] or proposal_id != proposal["proposal_id"]:
        raise ValueError("Results identify a different campaign or proposal.")
    rows = body.get("rows")
    if not isinstance(rows, list) or len(rows) != len(proposal["row_ids"]):
        raise ValueError("Results must contain exactly one row per proposed experiment.")
    by_id = {}
    allowed = set(proposal["columns"]) | {"row_id"}
    proposed_rows = {row["row_id"]: row for row in proposal["rows"]}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Every result row must be an object.")
        row_id = _identifier(row.get("row_id"), "row_id")
        if row_id in by_id:
            raise ValueError("Results contain a duplicate row_id.")
        if any(name not in allowed for name in row):
            raise ValueError("A result contains an unknown dataset column.")
        if row_id not in proposed_rows:
            raise ValueError("Result row IDs do not match the proposed experiments.")
        for name, value in row.items():
            if name == "row_id" or name in proposal["objective_names"]:
                continue
            if name not in proposed_rows[row_id] or not _same_cell(value, proposed_rows[row_id][name]):
                raise ValueError(f"Result row {row_id} changes proposed {name}.")
        for objective in proposal["objective_names"]:
            value = row.get(objective)
            if value is None or value == "" or isinstance(value, bool):
                raise ValueError(f"Result row {row_id} lacks numeric objective {objective}.")
            try:
                if not math.isfinite(float(value)):
                    raise ValueError
            except (TypeError, ValueError):
                raise ValueError(f"Result row {row_id} lacks numeric objective {objective}.") from None
        by_id[row_id] = row
    if set(by_id) != set(proposal["row_ids"]):
        raise ValueError("Result row IDs do not match the proposed experiments.")
    normalized = {
        "campaign_id": campaign_id,
        "proposal_id": proposal_id,
        "rows": [deepcopy(by_id[row_id]) for row_id in proposal["row_ids"]],
    }
    _fingerprint(normalized)
    return normalized


def _result_signature(body):
    """Order-independent signature for a measurement upload retry."""
    rows = body.get("rows")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Results must contain identified rows.")
    row_ids = [_identifier(row.get("row_id"), "row_id") for row in rows]
    if len(row_ids) != len(set(row_ids)):
        raise ValueError("Results contain a duplicate row_id.")
    canonical = {"campaign_id": body["campaign_id"], "proposal_id": body["proposal_id"],
                 "rows": sorted(rows, key=lambda row: row["row_id"])}
    return hashlib.sha256(_fingerprint(canonical).encode("utf-8")).hexdigest()


def _current(campaign_id, proposal_id=None):
    if g.exchange["campaign_id"] != campaign_id:
        return False
    if proposal_id is not None and g.exchange["proposal_id"] != proposal_id:
        return False
    return True


@auto_bp.route("/auto/proposal", methods=["POST", "GET"])
def proposal():
    if request.method == "GET":
        with _AUTO_STATE_LOCK:
            pending = g.exchange["proposal"]
            if pending is None or g.exchange["status"] not in {"pending", "leased"}:
                return "", 204
            now = time.monotonic()
            if g.exchange["status"] == "leased" and now < g.exchange["lease_until"]:
                return "", 204
            g.exchange["status"] = "leased"
            g.exchange["lease_until"] = now + _LEASE_SECONDS
            delivery = deepcopy(pending)
            delivery["iteration"] = g.exchange["iteration"]
            delivery["lease_seconds"] = _LEASE_SECONDS
        return jsonify(delivery)

    try:
        payload = _proposal_payload(request.get_json(silent=True))
        fingerprint = _fingerprint(payload)
    except ValueError as exc:
        return _error(str(exc))
    with _AUTO_STATE_LOCK:
        if not _reserve_exchange():
            return _error("The Auto exchange is at capacity. Try again later.", 503)
        same_campaign = g.exchange["campaign_id"] == payload["campaign_id"]
        if same_campaign and g.exchange["proposal_id"] == payload["proposal_id"]:
            if g.exchange["proposal_fingerprint"] != fingerprint:
                return _error("A proposal_id cannot be reused with different contents.", 409)
            return jsonify({
                "status": "success", "campaign_id": payload["campaign_id"],
                "proposal_id": payload["proposal_id"],
                "iteration": g.exchange["iteration"], "duplicate": True,
            })
        if same_campaign and g.exchange["status"] not in {"idle", "merged", "cancelled"}:
            return _error("Finish or cancel the current proposal before sending another.", 409)
        if not same_campaign and g.exchange["status"] not in {"idle", "merged", "cancelled"}:
            return _error("Another Auto campaign is already active on this IMEX connection.", 409)
        if not same_campaign:
            g.exchange.update(_initial_state())
            g.exchange["campaign_id"] = payload["campaign_id"]
        g.exchange.update({
            "optimizer": payload["optimizer"],
            "status": "pending",
            "iteration": g.exchange["iteration"] + 1,
            "proposal_id": payload["proposal_id"],
            "proposal": payload,
            "proposal_fingerprint": fingerprint,
            "lease_until": 0.0,
            "results": None,
            "results_fingerprint": None,
        })
        iteration = g.exchange["iteration"]
    return jsonify({
        "status": "success", "campaign_id": payload["campaign_id"],
        "proposal_id": payload["proposal_id"], "iteration": iteration,
    })


@auto_bp.post("/auto/proposal/<proposal_id>/ack")
def acknowledge_proposal(proposal_id):
    body = request.get_json(silent=True) or {}
    try:
        campaign_id = _identifier(body.get("campaign_id"), "campaign_id")
    except ValueError as exc:
        return _error(str(exc))
    with _AUTO_STATE_LOCK:
        if not _current(campaign_id, proposal_id) or g.exchange["proposal"] is None:
            return _error("The proposal is no longer active.", 409)
        if g.exchange["status"] in {"pending", "leased"}:
            g.exchange["status"] = "dispatched"
            g.exchange["lease_until"] = 0.0
        elif g.exchange["status"] not in {"dispatched", "results_ready", "merged"}:
            return _error("The proposal cannot be acknowledged in its current state.", 409)
        status = g.exchange["status"]
    return jsonify({"status": status, "campaign_id": campaign_id, "proposal_id": proposal_id})


@auto_bp.post("/auto/proposal/<proposal_id>/release")
def release_proposal(proposal_id):
    body = request.get_json(silent=True) or {}
    try:
        campaign_id = _identifier(body.get("campaign_id"), "campaign_id")
    except ValueError as exc:
        return _error(str(exc))
    with _AUTO_STATE_LOCK:
        if not _current(campaign_id, proposal_id) or g.exchange["proposal"] is None:
            return _error("The proposal is no longer active.", 409)
        if g.exchange["status"] not in {"pending", "leased"}:
            return _error("A dispatched proposal cannot be released.", 409)
        g.exchange["status"] = "pending"
        g.exchange["lease_until"] = 0.0
    return jsonify({"status": "pending", "campaign_id": campaign_id, "proposal_id": proposal_id})


@auto_bp.route("/auto/results", methods=["POST", "GET"])
def results():
    if request.method == "GET":
        try:
            campaign_id = _identifier(request.args.get("campaign_id"), "campaign_id")
            proposal_id = _identifier(request.args.get("proposal_id"), "proposal_id")
        except ValueError as exc:
            return _error(str(exc))
        with _AUTO_STATE_LOCK:
            if not _current(campaign_id, proposal_id):
                return _error("The requested campaign or proposal is not active.", 409)
            if g.exchange["status"] == "merged":
                return "", 204
            if g.exchange["results"] is None:
                return jsonify({"status": "waiting", "campaign_id": campaign_id,
                                "proposal_id": proposal_id}), 202
            response = deepcopy(g.exchange["results"])
        return jsonify(response)

    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return _error("An identified JSON result object is required.")
    try:
        campaign_id = _identifier(body.get("campaign_id"), "campaign_id")
        proposal_id = _identifier(body.get("proposal_id"), "proposal_id")
    except ValueError as exc:
        return _error(str(exc))
    with _AUTO_STATE_LOCK:
        if not _current(campaign_id, proposal_id) or g.exchange["proposal"] is None:
            if g.exchange["campaign_id"] == campaign_id:
                previous = g.exchange["completed_results"].get(proposal_id)
                if previous is not None:
                    try:
                        if _result_signature(body) == previous:
                            return jsonify({"status": "success", "campaign_id": campaign_id,
                                            "proposal_id": proposal_id, "duplicate": True})
                    except ValueError:
                        pass
                    return _error("Different results have already been accepted for this proposal.", 409)
            return _error("Results do not match the current campaign and proposal.", 409)
        if g.exchange["status"] not in {"dispatched", "results_ready", "merged"}:
            return _error("A proposal must be acknowledged by IMEX before results are accepted.", 409)
        try:
            normalized = _results_payload(body, g.exchange["proposal"])
            fingerprint = _fingerprint(normalized)
        except ValueError as exc:
            return _error(str(exc))
        if g.exchange["results"] is not None:
            if g.exchange["results_fingerprint"] != fingerprint:
                return _error("Different results have already been accepted for this proposal.", 409)
            return jsonify({"status": "success", "campaign_id": campaign_id,
                            "proposal_id": proposal_id, "duplicate": True})
        g.exchange["results"] = normalized
        g.exchange["results_fingerprint"] = fingerprint
        g.exchange["status"] = "results_ready"
    return jsonify({"status": "success", "campaign_id": campaign_id,
                    "proposal_id": proposal_id})


@auto_bp.post("/auto/results/<proposal_id>/ack")
def acknowledge_results(proposal_id):
    body = request.get_json(silent=True) or {}
    try:
        campaign_id = _identifier(body.get("campaign_id"), "campaign_id")
    except ValueError as exc:
        return _error(str(exc))
    with _AUTO_STATE_LOCK:
        if not _current(campaign_id, proposal_id):
            return _error("The proposal is no longer active.", 409)
        if g.exchange["results"] is None:
            return _error("There are no results to acknowledge.", 409)
        completed = g.exchange["completed_results"]
        completed[proposal_id] = _result_signature(g.exchange["results"])
        while len(completed) > 16:
            completed.pop(next(iter(completed)))
        g.exchange["status"] = "merged"
    return jsonify({"status": "merged", "campaign_id": campaign_id,
                    "proposal_id": proposal_id})


@auto_bp.post("/auto/stop")
def stop():
    body = request.get_json(silent=True) or {}
    try:
        campaign_id = _identifier(body.get("campaign_id"), "campaign_id")
    except ValueError as exc:
        return _error(str(exc))
    with _AUTO_STATE_LOCK:
        if not _current(campaign_id):
            return _error("The campaign is not active.", 409)
        g.exchange.update({
            "status": "cancelled", "proposal": None, "proposal_id": None,
            "proposal_fingerprint": None, "lease_until": 0.0,
            "results": None, "results_fingerprint": None,
        })
    return jsonify({"status": "cancelled", "campaign_id": campaign_id})


@auto_bp.get("/auto/status")
def status():
    campaign_id = request.args.get("campaign_id")
    with _AUTO_STATE_LOCK:
        if campaign_id is not None and g.exchange["campaign_id"] != campaign_id:
            return _error("The requested campaign is not active.", 409)
        return jsonify({
            "status": g.exchange["status"],
            "campaign_id": g.exchange["campaign_id"],
            "proposal_id": g.exchange["proposal_id"],
            "optimizer": g.exchange["optimizer"],
            "iteration": g.exchange["iteration"],
        })


@auto_bp.post("/export")
def export_csv():
    """Download the current main dataset, separately from Setup CSV files."""
    body = request.get_json(silent=True) or {}
    columns = body.get("columns")
    data = body.get("data")
    if not isinstance(columns, list) or not isinstance(data, list):
        return _error("A valid dataset and columns are required.")
    if any(not isinstance(row, list) or len(row) != len(columns) for row in data):
        return _error("Every dataset row must match the columns.")
    try:
        frame = pd.DataFrame(data, columns=columns)
        output = io.BytesIO()
        frame.to_csv(output, index=False)
        output.seek(0)
        return send_file(output, mimetype="text/csv", as_attachment=True,
                         download_name="cedos_export.csv")
    except (TypeError, ValueError) as exc:
        return _error(str(exc))
