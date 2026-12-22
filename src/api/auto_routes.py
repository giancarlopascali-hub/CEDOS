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
from src.auto_measurements import ordered_measurements, same_setting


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
    for index, feature_row in enumerate(features_only):
        if not feature_row or not set(feature_row).issubset(columns):
            raise ValueError("Each experiment needs selected feature columns.")
        if feature_row.keys() != features_only[0].keys() or any(name in objectives for name in feature_row):
            raise ValueError("All experiments must use the same feature columns and exclude objectives.")
        for name, value in feature_row.items():
            if not _valid_feature_value(value):
                raise ValueError(f"Proposed feature {name} needs a finite scalar value.")
            if name not in rows[index] or not same_setting(value, rows[index][name]):
                raise ValueError("A proposed feature differs from its pending dataset row.")
        for name, value in rows[index].items():
            if name not in columns or (value not in (None, "") and not _valid_feature_value(value)):
                raise ValueError("Unexpected column or invalid value in the pending dataset. Refresh CEDOS.")
    payload = deepcopy(body)
    payload.update({
        "campaign_id": campaign_id,
        "proposal_id": proposal_id,
        "optimizer": optimizer,
        "dataset_rev": revision,
        "config_rev": config_revision,
        "columns": columns,
        "objective_names": objectives,
    })
    _fingerprint(payload)
    return payload


def _result_signature(body):
    # The order is meaningful. An exact retransmission can be acknowledged
    # after a lost response without ever writing a second set of measurements.
    return hashlib.sha256(_fingerprint(body).encode("utf-8")).hexdigest()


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
        if same_campaign and payload["proposal_id"] in g.exchange["completed_results"]:
            return _error("That batch has already been merged.", 409)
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
    body = request.args if request.method == "GET" else request.get_json(silent=True)
    if not isinstance(body, dict):
        return _error("Update CEDOS-IMEX to 2.3 or later to identify the batch.")
    try:
        campaign_id = _identifier(body.get("campaign_id"), "campaign_id")
        proposal_id = _identifier(body.get("proposal_id"), "proposal_id")
        if request.method == "POST":
            signature = _result_signature(body)
    except ValueError as exc:
        return _error(str(exc))

    with _AUTO_STATE_LOCK:
        state = g.exchange
        if request.method == "POST" and state["campaign_id"] == campaign_id:
            if state["completed_results"].get(proposal_id) == signature:
                return jsonify(status="success", duplicate=True)
        if not _current(campaign_id, proposal_id) or state["proposal"] is None:
            return _error("The requested batch is no longer active.", 409)
        if request.method == "GET":
            if state["status"] == "merged":
                return "", 204
            if state["results"] is None:
                return jsonify(status="waiting"), 202
            return jsonify(state["results"])
        if state["status"] not in {"dispatched", "results_ready", "merged"}:
            return _error("The proposal has not been dispatched.", 409)
        if state["results"] is not None:
            if state["results_fingerprint"] != signature:
                return _error("Different results have already been accepted for this batch.", 409)
            return jsonify(status="success", duplicate=True)
        try:
            rows = ordered_measurements(body.get("rows"), state["proposal"])
        except ValueError as exc:
            return _error(str(exc))
        state["results"] = {"campaign_id": campaign_id, "proposal_id": proposal_id, "rows": rows}
        state["results_fingerprint"] = signature
        state["status"] = "results_ready"
    return jsonify(status="success", duplicate=False)


@auto_bp.post("/auto/results/<proposal_id>/ack")
def acknowledge_results(proposal_id):
    body = request.get_json(silent=True)
    campaign_id = body.get("campaign_id") if isinstance(body, dict) else None
    with _AUTO_STATE_LOCK:
        if not _current(campaign_id, proposal_id) or g.exchange["results"] is None:
            return _error("No results for this batch are awaiting confirmation.", 409)
        completed = g.exchange["completed_results"]
        completed[proposal_id] = g.exchange["results_fingerprint"]
        while len(completed) > 16:
            completed.pop(next(iter(completed)))
        g.exchange["status"] = "merged"
    return jsonify(status="merged", campaign_id=campaign_id, proposal_id=proposal_id)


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
