"""Identified CEDOS batches, instrument delivery receipts and the folder CLI."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


def connection_parts(server):
    url = urllib.parse.urlsplit(server.strip())
    if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
            or url.password is not None or url.path not in {"", "/"} or url.query):
        raise ValueError("Use the CEDOS app URL or copy the connection URL from Auto Step 1.")
    if url.port == 0:
        raise ValueError("Enter a valid server port.")
    exchange = ""
    if url.fragment:
        match = re.fullmatch(r"imex=([0-9a-f]{64})", url.fragment)
        if not match:
            raise ValueError("The connection URL is incomplete. Copy it again from Auto Step 1.")
        if url.scheme != "https" and url.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Use HTTPS for a remote session URL.")
        exchange = match[1]
    return urllib.parse.urlunsplit((url.scheme, url.netloc, "", "", "")), exchange


def api_request(server: str, method: str, path: str, payload=None):
    """Return (HTTP status, parsed JSON) for one CEDOS bridge request."""
    origin, exchange = connection_parts(server)
    data = None if payload is None else json.dumps(payload, allow_nan=False).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    request = urllib.request.Request(
        origin + path,
        data=data,
        method=method,
        headers=headers,
    )
    if exchange:
        request.add_unredirected_header("X-CEDOS-Exchange", exchange)
    try:
        response = urllib.request.urlopen(request, timeout=5)
    except urllib.error.HTTPError as exc:
        response = exc
    with response:
        raw = response.read()
        body = json.loads(raw) if raw else None
        return response.status, body


def _csv_text(fieldnames, rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def _write_once(path: Path, content: str):
    """Atomically create a dispatch file, accepting byte-identical retries."""
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(f"Existing {path.name} differs from this proposal; inspect it before retrying.")
        return False
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent,
                                         prefix=".cedos_", delete=False) as handle:
            temp_name = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
        return True
    finally:
        if temp_name and os.path.exists(temp_name):
            os.unlink(temp_name)


def _stem(campaign_id: str, proposal_id: str):
    if any(not isinstance(part, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", part)
           for part in (campaign_id, proposal_id)):
        raise ValueError("Invalid campaign or proposal identifier.")
    digest = hashlib.sha256(f"{campaign_id}\0{proposal_id}".encode("utf-8")).hexdigest()[:12]
    return f"{campaign_id[:8]}_{proposal_id[:8]}_{digest}"


class FolderBridge:
    def __init__(self, server: str, proposals_dir: Path, results_dir: Path,
                 *, requester=None, logger=print, sender=None, journal_dir=None, instrument_csv=False):
        self.server = server
        self.proposals_dir = Path(proposals_dir)
        self.results_dir = Path(results_dir)
        self.journal_dir = Path(journal_dir) if journal_dir else self.proposals_dir
        self.proposals_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.journal_dir.mkdir(parents=True, exist_ok=True)
        self.requester = requester or (lambda method, path, payload=None: api_request(self.server, method, path, payload))
        self.sender = sender
        self.instrument_csv = instrument_csv
        self.log = logger
        self._reported_errors = set()

    def _request(self, method, path, payload=None):
        return self.requester(method, path, payload)

    def _report_once(self, key, message):
        if key not in self._reported_errors:
            self._reported_errors.add(key)
            self.log(message)

    def poll_once(self):
        okay = True
        try:
            self.process_proposal()
        except Exception as exc:
            okay = False
            self._report_once(("proposal", str(exc)), f"Proposal exchange: {exc}")
        try:
            _, result_errors = self.process_results()
            okay = okay and not result_errors
        except Exception as exc:
            okay = False
            self._report_once(("results", str(exc)), f"Result exchange: {exc}")
        return okay

    def process_proposal(self):
        status, proposal = self._request("GET", "/auto/proposal")
        if status == 204:
            return False
        if status != 200 or not isinstance(proposal, dict):
            raise RuntimeError(f"CEDOS returned HTTP {status} while fetching a proposal: {proposal}")
        campaign_id = proposal["campaign_id"]
        proposal_id = proposal["proposal_id"]
        stem = _stem(campaign_id, proposal_id)
        try:
            self._stage_proposal(proposal, stem)
            if self.sender:
                self._send_once(proposal, stem)
        except Exception:
            # A failed local write must not consume the server proposal.
            try:
                self._request("POST", f"/auto/proposal/{proposal_id}/release",
                              {"campaign_id": campaign_id})
            except Exception:
                pass
            raise
        # If ACK fails after the file is written, the lease expires and the
        # same file is verified on retry, avoiding a second hardware dispatch.
        status, body = self._request("POST", f"/auto/proposal/{proposal_id}/ack",
                                     {"campaign_id": campaign_id})
        if status != 200:
            raise RuntimeError(f"CEDOS did not acknowledge proposal {proposal_id}: HTTP {status}, {body}")
        self.log(f"Proposal sent: {proposal_id}" if self.sender else
                 f"Proposal ready: {self.proposals_dir / ('Proposal_' + stem + '.csv')}")
        return True

    def _send_once(self, proposal, stem):
        wire = json.dumps(proposal, allow_nan=False, ensure_ascii=False).encode("utf-8") + b"\n"
        self._deliver_once(stem, proposal["proposal_id"], lambda begin: self.sender(wire, begin))

    def _deliver_once(self, stem, proposal_id, deliver):
        # A lease can be reissued after pickup but before the HTTP acknowledgement.
        # Share the receipt across hardware modes, including after a restart.
        marker = self.journal_dir / f"{stem}.sending"
        receipt = marker.with_suffix(".sent")
        if receipt.exists():
            return

        class AlreadySent(Exception):
            pass

        def begin_write():
            try:
                with marker.open("xb") as handle:
                    if receipt.exists():
                        raise AlreadySent
                    handle.write(b"delivery started\n")
                    handle.flush()
                    os.fsync(handle.fileno())
            except FileExistsError:
                raise ValueError(f"Unconfirmed delivery of {proposal_id}. Check the hardware before restarting the campaign.") from None

        try:
            deliver(begin_write)
        except AlreadySent:
            marker.unlink(missing_ok=True)
            return
        os.replace(marker, receipt)

    def stage_incoming_result(self, frame):
        result = json.loads(frame)
        if not isinstance(result, dict) or not all(isinstance(result.get(k), str) for k in ("campaign_id", "proposal_id")):
            raise ValueError("Result messages need campaign_id, proposal_id and rows.")
        stem = _stem(result["campaign_id"], result["proposal_id"])
        manifest_path = self.journal_dir / f"Proposal_{stem}.json"
        if not manifest_path.is_file():
            raise ValueError("The result identifies an unknown proposal.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if any(result[k] != manifest[k] for k in ("campaign_id", "proposal_id")):
            raise ValueError("The result identifiers differ from the proposal.")
        rows = result.get("rows")
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError("Result rows must be a list of measurements.")
        allowed = {"row_id", *manifest["columns"]}
        if any(row.keys() - allowed for row in rows):
            raise ValueError("Result contains an unknown column.")
        self._validate_rows(rows, manifest, "Result")
        if "proposed_rows" in manifest:
            for row in rows:
                proposed = manifest["proposed_rows"][row["row_id"]]
                for name in row.keys() - {"row_id", *manifest["objective_names"]}:
                    value = row[name]
                    expected = proposed.get(name)
                    if name in proposed and str(expected) == str(value):
                        continue
                    try:
                        if name in proposed and math.isfinite(float(value)) and float(value) == float(expected):
                            continue
                    except (ValueError, TypeError, OverflowError):
                        pass
                    raise ValueError(f"Result row {row['row_id']} changes proposed {name}.")
        names = ["row_id", *manifest["objective_names"]]
        by_id = {row["row_id"]: row for row in rows}
        path = self.results_dir / f"Results_{stem}.csv"
        content = _csv_text(names, [{n: by_id[row_id][n] for n in names} for row_id in manifest["row_ids"]])
        archived = path.with_name("SENT_" + path.name)
        _write_once(archived if archived.exists() else path, content)

    def _stage_proposal(self, proposal, stem):
        row_ids = proposal["row_ids"]
        feature_rows = proposal["features_only"]
        if len(row_ids) != len(feature_rows):
            raise ValueError("Proposal row IDs and feature rows differ in length.")
        objectives = proposal["objective_names"]
        columns = proposal["columns"]
        feature_names = [name for name in columns if name not in objectives and any(
            name in row for row in feature_rows)]
        if not feature_names:
            raise ValueError("Proposal contains no feature columns.")
        rows = []
        for row_id, feature_row in zip(row_ids, feature_rows):
            if feature_row.get("row_id", row_id) != row_id:
                raise ValueError("Proposal feature row ID mismatch.")
            rows.append({"row_id": row_id, **{name: feature_row.get(name, "")
                                               for name in feature_names}})
        csv_path = self.proposals_dir / f"Proposal_{stem}.csv"
        manifest_path = self.journal_dir / f"Proposal_{stem}.json"
        result_name = f"Results_{stem}.csv"
        manifest = {
            "campaign_id": proposal["campaign_id"],
            "proposal_id": proposal["proposal_id"],
            "optimizer": proposal["optimizer"],
            "dataset_rev": proposal["dataset_rev"],
            "config_rev": proposal["config_rev"],
            "row_ids": row_ids,
            "objective_names": objectives,
            "columns": columns,
            "result_filename": result_name,
        }
        if not manifest_path.exists() or "proposed_rows" in json.loads(manifest_path.read_text(encoding="utf-8")):
            manifest["proposed_rows"] = {row["row_id"]: row for row in proposal["rows"]}
        _write_once(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        example = self.results_dir / f"{result_name}.example"
        if not example.exists():
            _write_once(example, _csv_text(["row_id", *objectives], [
                {"row_id": row_id, **{name: "" for name in objectives}} for row_id in row_ids
            ]))
        if not self.sender:
            def write_folder(begin):
                begin()
                try:
                    _write_once(csv_path, _csv_text(["row_id", *feature_names], rows))
                except (ValueError, OSError):
                    # Atomic file publication failed before the CSV was available.
                    (self.journal_dir / f"{stem}.sending").unlink(missing_ok=True)
                    raise
            self._deliver_once(stem, proposal["proposal_id"], write_folder)

    def process_results(self):
        sent = 0
        errors = False
        pending = [p for p in self.results_dir.glob("*.csv") if not p.name.startswith(("Proposal_", "SENT_"))]
        if not pending:
            return sent, errors
        # Instruments may choose their own CSV filenames. Only match such a file
        # to the currently dispatched batch and only by its complete row ID set.
        loose = []
        if self.instrument_csv:
            loose = sorted(p for p in pending if not re.fullmatch(r"Results_.{1,8}_.{1,8}_[0-9a-f]{12}\.csv", p.name))
        current = None
        if loose:
            status, body = self._request("GET", "/auto/status")
            if status != 200:
                raise ValueError(f"Cannot match instrument CSVs while CEDOS reports HTTP {status}.")
            if body.get("status") in ("dispatched", "results_ready"):
                current = (body["campaign_id"], body["proposal_id"])
        for manifest_path in sorted(self.journal_dir.glob("Proposal_*.json")):
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                stem = _stem(manifest["campaign_id"], manifest["proposal_id"])
                if (manifest_path.name != f"Proposal_{stem}.json"
                        or manifest.get("result_filename") != f"Results_{stem}.csv"):
                    raise ValueError(f"{manifest_path.name} has inconsistent proposal identity.")
                result_path = self.results_dir / manifest["result_filename"]
                if not result_path.is_file() and current == (manifest["campaign_id"], manifest["proposal_id"]):
                    matching = []
                    for path in loose:
                        try:
                            self._read_results(path, manifest)
                        except (ValueError, UnicodeError, csv.Error, OSError) as exc:
                            self._report_once((str(path), str(exc)), f"Waiting for matching instrument CSV: {exc}")
                        else:
                            matching.append(path)
                    if len(matching) > 1:
                        raise ValueError("Multiple instrument CSVs match this batch. Keep one in the results folder.")
                    if matching:
                        # Keep the batch association across lost acknowledgements.
                        # The instrument can reuse its own filename for the next batch.
                        matching[0].rename(result_path)
                        self.log(f"Matched {matching[0].name} to {manifest['proposal_id']}.")
                if not result_path.is_file():
                    continue
                rows = self._read_results(result_path, manifest)
                payload = {
                    "campaign_id": manifest["campaign_id"],
                    "proposal_id": manifest["proposal_id"],
                    "rows": rows,
                }
                status, body = self._request("POST", "/auto/results", payload)
                if status != 200:
                    raise RuntimeError(f"CEDOS rejected {result_path.name}: HTTP {status}, {body}")
                sent_path = self.results_dir / f"SENT_{result_path.name}"
                if sent_path.exists():
                    if sent_path.read_bytes() != result_path.read_bytes():
                        raise ValueError(f"{sent_path.name} already exists with different measurements.")
                    result_path.unlink()
                else:
                    os.replace(result_path, sent_path)
                self.log(f"Measurements accepted: {sent_path}")
                sent += 1
            except Exception as exc:
                errors = True
                self._report_once((str(manifest_path), str(exc)), f"Result exchange: {exc}")
        return sent, errors

    @staticmethod
    def _read_results(path, manifest):
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            headers = reader.fieldnames or []
            if len(headers) != len(set(headers)):
                raise ValueError(f"{path.name} repeats a CSV column.")
            if "row_id" not in headers or any(name not in headers for name in manifest["objective_names"]):
                raise ValueError(f"{path.name} needs row_id and every objective column.")
            if any(name not in set(manifest["columns"]) | {"row_id"} for name in headers):
                raise ValueError(f"{path.name} contains an unknown dataset column.")
            rows = list(reader)
        FolderBridge._validate_rows(rows, manifest, path.name)
        return rows

    @staticmethod
    def _validate_rows(rows, manifest, label):
        expected = manifest["row_ids"]
        actual = [row.get("row_id") for row in rows]
        if any(not isinstance(row_id, str) for row_id in actual):
            raise ValueError(f"{label} contains an invalid row_id.")
        if len(rows) != len(expected) or len(set(actual)) != len(actual) or set(actual) != set(expected):
            raise ValueError(f"{label} row IDs must match its proposal exactly.")
        for row in rows:
            if None in row:
                raise ValueError(f"{label} has a row with extra CSV fields.")
            for name in manifest["objective_names"]:
                try:
                    if isinstance(row.get(name), bool) or not math.isfinite(float(row.get(name))):
                        raise ValueError
                except (TypeError, ValueError, OverflowError):
                    raise ValueError(f"{label} has a missing or nonnumeric {name} value.") from None


def desktop_exchange_folder():
    return Path.home() / "CEDOS-IMEX"


def main(argv=None):
    folder = desktop_exchange_folder() if getattr(sys, 'frozen', False) else Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="CEDOS local folder exchange")
    parser.add_argument("--server", default="http://127.0.0.1:5000")
    parser.add_argument("--proposals-dir", type=Path, default=folder / "proposals")
    parser.add_argument("--results-dir", type=Path, default=folder / "results")
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    parser.add_argument("--once", action="store_true", help="Check CEDOS and result files once, then exit")
    args = parser.parse_args(argv)
    if args.poll_seconds <= 0:
        parser.error("--poll-seconds must be positive")
    bridge = FolderBridge(args.server, args.proposals_dir, args.results_dir)
    print(f"CEDOS folder exchange: {connection_parts(args.server)[0]}")
    print(f"Proposals: {bridge.proposals_dir}")
    print(f"Results:   {bridge.results_dir}")
    print("Fill a Results_*.csv.example file and save it without .example to upload measurements.")
    if args.once:
        return 0 if bridge.poll_once() else 1
    try:
        while True:
            bridge.poll_once()
            time.sleep(args.poll_seconds)
    except KeyboardInterrupt:
        print("Folder exchange stopped.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
