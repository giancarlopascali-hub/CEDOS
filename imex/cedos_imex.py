"""Identified CEDOS batches, instrument delivery receipts and the folder CLI."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

if not __package__ and not getattr(sys, "frozen", False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from imex.measurements import csv_results, instrument_results

FILE_SETTLE_SECONDS = 1.0


def _read_closed_file(path):
    """On Windows, do not open a CSV while another process holds it for writing."""
    if os.name != "nt":
        return path.read_bytes()
    import ctypes
    import msvcrt
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    open_file = kernel.CreateFileW
    open_file.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                          wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    open_file.restype = wintypes.HANDLE
    handle = open_file(str(path), 0x80000000, 1, None, 3, 0, None)  # read, share read, open existing
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except OSError:
        kernel.CloseHandle(wintypes.HANDLE(handle))
        raise
    with os.fdopen(fd, "rb") as stream:
        return stream.read()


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
    writer = csv.DictWriter(output, fieldnames=fieldnames, lineterminator="\r\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def _write_once(path: Path, content: str):
    """Atomically create a dispatch file, accepting byte-identical retries."""
    if path.exists():
        if path.read_bytes() != content.encode("utf-8"):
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
    """Pair one dispatched CEDOS batch with one complete instrument readout."""

    def __init__(self, server: str, proposals_dir: Path, results_dir: Path,
                 *, requester=None, logger=print, sender=None, journal_dir=None, instrument_csv=True):
        self.server = server
        self.proposals_dir = Path(proposals_dir)
        self.results_dir = Path(results_dir) if instrument_csv else None
        if journal_dir is None:
            fingerprint = hashlib.sha256(repr(connection_parts(server)).encode()).hexdigest()
            journal_dir = self.proposals_dir.parent / ".bridge" / fingerprint
        self.journal_dir = Path(journal_dir)
        self.journal_dir.mkdir(parents=True, exist_ok=True)
        if sender is None:
            self.proposals_dir.mkdir(parents=True, exist_ok=True)
        if self.results_dir is not None:
            self.results_dir.mkdir(parents=True, exist_ok=True)
        self._request = requester or (lambda method, path, payload=None: api_request(self.server, method, path, payload))
        self.sender = sender
        self.log = logger
        self.active = None
        self.before = {}
        self._last_error = None

    def poll_once(self):
        try:
            status, state = self._request("GET", "/auto/status")
            if status != 200 or not isinstance(state, dict):
                raise RuntimeError(f"Could not check CEDOS. HTTP {status}. Check the connection URL.")
            if state["status"] in ("pending", "leased"):
                if not self.process_proposal():
                    return True
            elif state["status"] == "dispatched":
                self._resume(state)
            elif state["status"] in ("results_ready", "merged"):
                # Only retry the exact upload if its response was lost. Never
                # consume another CSV after a batch has already been accepted.
                stem = _stem(state["campaign_id"], state["proposal_id"])
                if not (self.journal_dir / f"{stem}.pending").exists():
                    self.active = None
                    self._last_error = None
                    return True
                self._resume(state)
            else:
                self.active = None
                self._last_error = None
                return True
            self.process_results()
        except Exception as exc:
            if str(exc) != self._last_error:
                self.log(f"Exchange needs attention: {exc}")
                self._last_error = str(exc)
            return False
        self._last_error = None
        return True

    def process_proposal(self):
        status, proposal = self._request("GET", "/auto/proposal")
        if status == 204:
            return False
        if status != 200 or not isinstance(proposal, dict):
            raise RuntimeError(f"CEDOS returned HTTP {status} while fetching a proposal.")
        campaign_id, proposal_id = proposal["campaign_id"], proposal["proposal_id"]
        stem = _stem(campaign_id, proposal_id)
        try:
            self._stage_proposal(proposal, stem)
            self._resume(proposal)
        except Exception:
            try:
                self._request("POST", f"/auto/proposal/{proposal_id}/release",
                              {"campaign_id": campaign_id})
            except Exception:
                pass  # The lease will expire if the server is temporarily unavailable.
            raise
        status, body = self._request("POST", f"/auto/proposal/{proposal_id}/ack",
                                     {"campaign_id": campaign_id})
        if status != 200:
            raise RuntimeError(f"CEDOS did not acknowledge proposal {proposal_id}: HTTP {status}, {body}")
        self.log(f"Proposal sent: {proposal_id}" if self.sender else
                 f"Proposal ready: {self.proposals_dir / ('Proposal_' + stem + '.csv')}")
        self.log(f"Waiting for measurements in proposal order. Experiments: {len(proposal['rows'])}. "
                 f"Objectives: {', '.join(proposal['objective_names'])}.")
        return True

    def _stage_proposal(self, proposal, stem):
        features = proposal["features_only"]
        if len(proposal["rows"]) != len(features) or not features:
            raise ValueError("Proposal and feature row counts differ.")
        names = [name for name in proposal["columns"] if name in features[0]
                 and name not in proposal["objective_names"]]
        if not names:
            raise ValueError("Proposal contains no feature columns.")
        rows = []
        for row in features:
            if row.keys() != set(names):
                raise ValueError("The proposed feature rows do not match the batch.")
            rows.append({name: row[name] for name in names})

        # Only IMEX and CEDOS need the identifiers. Keep the full mapping outside
        # the directories watched by the hardware and the analyzer.
        manifest = {key: proposal[key] for key in ("campaign_id", "proposal_id", "optimizer",
                    "dataset_rev", "config_rev", "columns", "objective_names", "rows")}
        manifest["feature_names"] = names
        path = self.journal_dir / f"Proposal_{stem}.json"
        if not path.exists() or not (self.journal_dir / f"{stem}.sent").exists():
            _write_once(path, json.dumps(manifest, sort_keys=True) + "\n")
        if self.sender:
            self._send_once({"features_only": rows}, stem, proposal["proposal_id"])
            return

        csv_path = self.proposals_dir / f"Proposal_{stem}.csv"

        def write_folder(begin):
            begin()
            try:
                _write_once(csv_path, _csv_text(names, rows))
            except (ValueError, OSError):
                (self.journal_dir / f"{stem}.sending").unlink(missing_ok=True)
                raise

        self._deliver_once(stem, proposal["proposal_id"], write_folder)

    def _send_once(self, message, stem, proposal_id):
        wire = json.dumps(message, allow_nan=False, ensure_ascii=False).encode("utf-8") + b"\n"
        self._deliver_once(stem, proposal_id, lambda begin: self.sender(wire, begin))

    def _files(self):
        if self.results_dir is None:
            return {}
        files = {}
        for path in self.results_dir.iterdir():
            if path.suffix.lower() != ".csv" or path.name.casefold().startswith(("sent_", "~$", ".")):
                continue
            if path.parent == self.proposals_dir and path.name.startswith("Proposal_"):
                continue
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            if path.is_file():
                files[path.name] = [stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
        return files

    def _deliver_once(self, stem, proposal_id, deliver):
        # The receipt survives a lost HTTP acknowledgement. Take the folder
        # snapshot immediately before publishing the CSV or writing to a device.
        marker = self.journal_dir / f"{stem}.sending"
        receipt = marker.with_suffix(".sent")
        if receipt.exists():
            return

        class AlreadySent(Exception):
            pass

        def begin_write():
            snapshot = json.dumps({"folder": str(self.results_dir), "files": self._files()})
            try:
                with marker.open("x", encoding="utf-8") as handle:
                    if receipt.exists():
                        raise AlreadySent
                    handle.write(snapshot)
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

    def _resume(self, state):
        stem = _stem(state["campaign_id"], state["proposal_id"])
        if self.active and self.active["stem"] == stem:
            return
        self.active = None
        folder = self.journal_dir
        path = folder / f"Proposal_{stem}.json"
        if not path.exists():
            # The 2.0 command-line companion stored receipts beside its proposals.
            folder = self.proposals_dir
            path = folder / path.name
        receipt = folder / f"{stem}.sent"
        if not path.is_file() or not receipt.is_file():
            raise ValueError("This batch was sent by another bridge. Reconnect the IMEX that dispatched it.")
        batch = json.loads(path.read_text(encoding="utf-8"))
        if any(batch[key] != state[key] for key in ("campaign_id", "proposal_id")):
            raise ValueError("The saved proposal does not match the active CEDOS batch.")
        if "rows" not in batch:
            raise ValueError("This batch was created by an older IMEX. Check the equipment before starting a new batch.")
        saved = receipt.read_text(encoding="utf-8")
        snapshot = json.loads(saved) if saved.startswith("{") else {}
        if snapshot.get("folder") == str(self.results_dir):
            self.before = snapshot["files"]
        elif self.results_dir is not None:
            self.before = self._files()
            self.log("Resumed with a different results folder or an older batch. Save the measurements here again.")
        batch["stem"] = stem
        self.active = batch

    def stage_incoming_result(self, frame):
        if self.active is None:
            raise ValueError("No dispatched batch is waiting for measurements.")
        self._stage_result(instrument_results(frame, self.active))

    def _stage_result(self, rows, source=None):
        pending = self.journal_dir / f"{self.active['stem']}.pending"
        record = {"rows": rows, "source": source}
        _write_once(pending, json.dumps(record, sort_keys=True, allow_nan=False) + "\n")

    def _folder_results(self):
        current = self._files()
        new = [name for name, signature in current.items() if self.before.get(name) != signature]
        if not new:
            return
        if len(new) != 1:
            raise ValueError("Multiple new result CSVs. Leave only the correct one here: " + ", ".join(sorted(new)))
        name = new[0]
        path = self.results_dir / name
        try:
            raw = _read_closed_file(path)
            time.sleep(FILE_SETTLE_SECONDS)
            if self._files() != current or _read_closed_file(path) != raw:
                return
            rows = csv_results(raw.decode("utf-8-sig"), self.active, name)
            # A short file might be between writes. Allow a second quiet period
            # before sending a genuine length mismatch for CEDOS to report.
            if len(rows) != len(self.active["rows"]):
                time.sleep(FILE_SETTLE_SECONDS)
                if self._files() != current or _read_closed_file(path) != raw:
                    return
        except OSError as exc:
            raise ValueError(f"Waiting for {name} to finish writing or close.") from exc
        if self._files() != current:
            return
        self._stage_result(rows, {"name": name, "signature": current[name],
                                  "folder": str(self.results_dir), "digest": hashlib.sha256(raw).hexdigest()})

    def _archive_result(self, source):
        name = source["name"]
        if self.results_dir is None or source["folder"] != str(self.results_dir):
            self.log(f"Results accepted. Folder changed, so {name} was not renamed.")
            return
        path = self.results_dir / name
        if (self._files().get(name) != source["signature"]
                or hashlib.sha256(_read_closed_file(path)).hexdigest() != source["digest"]):
            self.log(f"Results accepted. {name} changed during delivery and was left untouched.")
            return
        # Never replace a previous run, even when the analyzer reuses a filename.
        number = 1
        while True:
            prefix = "SENT_" if number == 1 else f"SENT_{number}_"
            target = path.with_name(prefix + name)
            try:
                if os.name == "nt":
                    path.rename(target)  # Windows refuses an existing destination.
                else:
                    os.link(path, target)
                    path.unlink()
                self.log(f"Archived measurements as {target.name}.")
                return
            except FileExistsError:
                number += 1

    def process_results(self):
        batch = self.active
        if not batch:
            return False
        pending = self.journal_dir / f"{batch['stem']}.pending"
        if not pending.exists() and self.results_dir is not None:
            self._folder_results()
        if not pending.exists():
            return False
        record = json.loads(pending.read_text(encoding="utf-8"))
        rows, source = record["rows"], record["source"]
        payload = {"campaign_id": batch["campaign_id"], "proposal_id": batch["proposal_id"],
                   "rows": rows}
        status, body = self._request("POST", "/auto/results", payload)
        if status != 200 or not isinstance(body, dict) or body.get("status") != "success":
            raise RuntimeError(f"CEDOS rejected measurements: HTTP {status}, {body}")
        if source:
            try:
                self._archive_result(source)
            except OSError as exc:
                self.log(f"Accepted by CEDOS, but could not archive {source['name']}: {exc}")
        pending.unlink(missing_ok=True)
        self.active = None
        self.log(f"Result Sync: {source['name'] if source else 'device'} ({len(rows)} experiments)")
        return True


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
    print("After dispatch, save a new CSV with objective columns in the proposed experiment order.")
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
