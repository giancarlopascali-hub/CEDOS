"""Identified local Auto/IMEX handoff and folder transport regression checks."""

import csv
import os
import json

import pytest

from app import app
from imex.cedos_imex import FolderBridge
from src.api.auto_routes import _reset_auto_state


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr("imex.cedos_imex.FILE_SETTLE_SECONDS", 0)
    _reset_auto_state()
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client
    _reset_auto_state()


def proposal(campaign="campaign-1", batch="proposal-1"):
    return {
        "campaign_id": campaign,
        "proposal_id": batch,
        "optimizer": "tbo",
        "dataset_rev": 3,
        "config_rev": 4,
        "columns": ["Temperature", "Yield"],
        "objective_names": ["Yield"],
        "suggestions": [{"Temperature": 25}, {"Temperature": 35}],
        "features_only": [{"Temperature": 25}, {"Temperature": 35}],
        "rows": [
            {"Temperature": 25, "Yield": ""},
            {"Temperature": 35, "Yield": ""},
        ],
    }


def results(campaign="campaign-1", batch="proposal-1", first="0.4"):
    return {
        "campaign_id": campaign,
        "proposal_id": batch,
        "rows": [
            {"Yield": first},
            {"Yield": "0.8"},
        ],
    }


@pytest.mark.parametrize("method,path", [
    ("GET", "/auto/proposal"),
    ("POST", "/auto/proposal"),
    ("POST", "/auto/proposal/proposal-1/ack"),
    ("POST", "/auto/proposal/proposal-1/release"),
    ("GET", "/auto/results"),
    ("POST", "/auto/results"),
    ("POST", "/auto/results/proposal-1/ack"),
    ("POST", "/auto/stop"),
    ("GET", "/auto/status"),
])
def test_hosted_auto_requires_a_valid_exchange_url(client, monkeypatch, method, path):
    monkeypatch.setenv("SPACE_ID", "realgcp/CEDOS")
    for headers in ({}, {"X-CEDOS-Exchange": "incomplete"}):
        response = client.open(path, method=method, headers=headers)
        assert response.status_code == 400 and response.json["connection_url_required"]


def test_hosted_urls_have_independent_campaigns_and_export_is_public(client, monkeypatch):
    monkeypatch.setenv("SPACE_ID", "realgcp/CEDOS")
    headers = {"X-CEDOS-Exchange": "a" * 64}
    other = {"X-CEDOS-Exchange": "b" * 64}
    assert client.post("/auto/proposal", json=proposal(), headers=headers).status_code == 200
    fetched = client.get("/auto/proposal", headers=headers)
    assert fetched.status_code == 200
    assert fetched.get_json()["proposal_id"] == "proposal-1"
    assert client.get("/auto/status", headers=headers).get_json()["status"] == "leased"
    assert client.get("/auto/status", headers=other).json["status"] == "idle"
    assert client.get("/auto/proposal", headers=other).status_code == 204
    assert client.post("/auto/stop", headers=other, json={"campaign_id": "campaign-1"}).status_code == 409
    assert client.post("/auto/proposal", headers=other, json=proposal()).status_code == 200
    assert client.post("/auto/proposal/proposal-1/ack", headers=headers, json={"campaign_id":"campaign-1"}).status_code == 200
    assert client.post("/auto/results", headers=headers, json=results()).status_code == 200
    reply = client.get("/auto/results?campaign_id=campaign-1&proposal_id=proposal-1", headers=other)
    assert reply.status_code == 202
    assert "no-store" in reply.headers["Cache-Control"] and "X-CEDOS-Exchange" in reply.headers["Vary"]
    assert client.post("/auto/stop", headers=other, json={"campaign_id": "campaign-1"}).status_code == 200
    assert client.get("/auto/status", headers=headers).json["status"] == "results_ready"
    assert client.post("/export", json={"columns": ["x"], "data": [[1]]}).status_code == 200


@pytest.mark.parametrize("optimizer", ["doe", "bo", "tbo"])
def test_folder_round_trip_renames_sent_and_posts_rows_directly(client, tmp_path, optimizer):
    proposed = proposal()
    proposed["optimizer"] = optimizer
    if optimizer == "tbo":
        proposed["columns"].insert(0, "context")
        for row in proposed["rows"]:
            row["context"] = "target A"
    assert client.post("/auto/proposal", json=proposed).status_code == 200

    def requester(method, path, payload=None):
        response = client.open(path, method=method, json=payload)
        return response.status_code, response.get_json(silent=True)

    logs = []
    bridge = FolderBridge("http://unused", tmp_path / "proposals", tmp_path / "results",
                          requester=requester, logger=logs.append)
    bridge.poll_once()
    assert client.get("/auto/status?campaign_id=campaign-1").get_json()["status"] == "dispatched"
    proposal_csv = next((tmp_path / "proposals").glob("Proposal_*.csv"))
    with proposal_csv.open(newline="", encoding="utf-8") as handle:
        exported = list(csv.DictReader(handle))
    assert exported == [{"Temperature":"25"}, {"Temperature":"35"}]
    assert list((tmp_path / "proposals").iterdir()) == [proposal_csv]
    assert not list((tmp_path / "results").iterdir())
    result_path = tmp_path / "results" / "Instrument output.CSV"
    result_path.write_text("Yield\n0.4\n0.8\n", encoding="utf-8")
    assert bridge.poll_once()
    sent_path = tmp_path / "results" / "SENT_Instrument output.CSV"
    assert not result_path.exists()
    assert sent_path.exists()
    assert sent_path.read_text(encoding="utf-8") == "Yield\n0.4\n0.8\n"

    fetched = client.get("/auto/results?campaign_id=campaign-1&proposal_id=proposal-1")
    assert fetched.status_code == 200
    assert fetched.json["rows"] == [{"Yield":"0.4"}, {"Yield":"0.8"}]
    assert client.post("/auto/results/proposal-1/ack",
                       json={"campaign_id": "campaign-1"}).status_code == 200
    assert client.post("/auto/proposal", json=proposal(batch="proposal-2")).status_code == 200


def test_lease_release_and_retry_do_not_lose_proposal(client):
    assert client.post("/auto/proposal", json=proposal()).status_code == 200
    first = client.get("/auto/proposal")
    assert first.status_code == 200
    assert first.get_json()["rows"] == proposal()["rows"]
    assert client.get("/auto/proposal").status_code == 204
    assert client.post("/auto/proposal/proposal-1/release",
                       json={"campaign_id": "campaign-1"}).status_code == 200
    assert client.get("/auto/proposal").status_code == 200
    assert client.post("/auto/proposal/proposal-1/ack",
                       json={"campaign_id": "campaign-1"}).status_code == 200
    assert client.get("/auto/proposal").status_code == 204


def test_cross_campaign_stale_and_conflicting_measurements_are_rejected(client):
    mismatched = proposal()
    mismatched["rows"][0]["Temperature"] = 30
    assert client.post("/auto/proposal", json=mismatched).status_code == 400
    blank_feature = proposal()
    blank_feature["features_only"][0]["Temperature"] = ""
    assert client.post("/auto/proposal", json=blank_feature).status_code == 400
    assert client.post("/auto/proposal", json=proposal()).status_code == 200
    assert client.post("/auto/proposal", json=proposal(campaign="other")).status_code == 409
    assert client.post("/auto/proposal/proposal-1/ack",
                       json={"campaign_id": "campaign-1"}).status_code == 200
    assert client.post("/auto/results", json=results(campaign="old")).status_code == 409
    assert client.post("/auto/results", json=results(batch="old")).status_code == 409
    assert client.get("/auto/results?campaign_id=campaign-1&proposal_id=old").status_code == 409
    assert client.post("/auto/results", json=results()["rows"]).status_code == 400
    assert client.post("/auto/results/proposal-1/ack", json={"campaign_id":"campaign-1"}).status_code == 409
    partial = results(first="")
    assert client.post("/auto/results", json=partial).status_code == 200
    assert client.post("/auto/results", json=partial).json["duplicate"]
    assert client.post("/auto/results", json=results(first="0.5")).status_code == 409
    assert client.get("/auto/results?campaign_id=campaign-1&proposal_id=proposal-1").json == partial
    assert client.post("/auto/results/old/ack", json={"campaign_id": "campaign-1"}).status_code == 409
    for _ in range(2):
        assert client.post("/auto/results/proposal-1/ack", json={"campaign_id": "campaign-1"}).status_code == 200
    assert client.post("/auto/results", json=partial).json["duplicate"]
    assert client.get("/auto/status").json["status"] == "merged"
    assert client.post("/auto/proposal", json=proposal(batch="p2")).status_code == 200
    assert client.post("/auto/results", json=partial).json["duplicate"]
    assert client.post("/auto/results", json=results(batch="p2")).status_code == 409
    assert client.get("/auto/status").json["status"] == "pending"
    assert client.post("/auto/stop", json={"campaign_id": "campaign-1"}).status_code == 200
    assert client.post("/auto/stop", json={"campaign_id": "campaign-1"}).status_code == 200
    assert client.post("/auto/proposal", json=proposal(campaign="other")).status_code == 200


@pytest.mark.parametrize("contents, expected_rows", [
    ("Yield\n0.3\n", [{"Yield": "0.3"}]),
    ("Yield\n0.3\n0.4\n0.5\n", [{"Yield": "0.3"}, {"Yield": "0.4"}, {"Yield": "0.5"}]),
    ("Temperature,Yield\n25,1\n35,\n", [{"Yield": "1"}, {"Yield": ""}]),
    ('Yield\n""\n0\n', [{"Yield": ""}, {"Yield": "0"}]),
    ("Yield\n\n0\n", [{"Yield": ""}, {"Yield": "0"}]),
    ("\ufeffYield (Result),Temperature\n0.25,25.0\n0,35\n", [{"Yield":"0.25"}, {"Yield":"0"}]),
])
def test_folder_uploads_incomplete_or_partial_csv_and_renames_sent(client, tmp_path, contents, expected_rows):
    client.post("/auto/proposal", json=proposal())

    def requester(method, path, payload=None):
        response = client.open(path, method=method, json=payload)
        return response.status_code, response.get_json(silent=True)

    logs = []
    bridge = FolderBridge("http://unused", tmp_path / "proposals", tmp_path / "results",
                          requester=requester, logger=logs.append)
    bridge.poll_once()
    result_path = tmp_path / "results" / "machine.csv"
    result_path.write_text(contents, encoding="utf-8")
    assert bridge.poll_once() is True
    assert not result_path.exists()
    assert (tmp_path / "results" / "SENT_machine.csv").exists()
    assert any("Result Sync: machine.csv" in line for line in logs)
    assert client.get("/auto/results?campaign_id=campaign-1&proposal_id=proposal-1").json["rows"] == expected_rows


def test_instrument_named_csv_matches_batch_and_moved_proposals_are_not_redispatched(client, tmp_path):
    client.post("/auto/proposal", json=proposal())
    responsive = False

    def requester(method, path, payload=None):
        if path.endswith("/ack") and not responsive:
            return 503, {}
        response = client.open(path, method=method, json=payload)
        return response.status_code, response.get_json(silent=True)

    bridge = FolderBridge("http://unused", tmp_path / "out", tmp_path / "in", requester=requester,
                          journal_dir=tmp_path / "journal", instrument_csv=True)
    assert bridge.poll_once() is False
    exported, = (tmp_path / "out").glob("*.csv")
    exported.unlink()  # The instrument has picked up the batch.
    client.post("/auto/proposal/proposal-1/release", json={"campaign_id":"campaign-1"})
    responsive = True
    assert bridge.poll_once() and not exported.exists()
    (tmp_path / "in" / "Results_analyzer.csv").write_text("Yield\n8\n6\n")
    assert bridge.poll_once()
    assert [p.name for p in (tmp_path / "in").iterdir()] == ["SENT_Results_analyzer.csv"]
    response = client.get("/auto/results?campaign_id=campaign-1&proposal_id=proposal-1")
    assert response.json["rows"] == [{"Yield":"8"}, {"Yield":"6"}]


@pytest.mark.parametrize("frame", [
    b'{"rows":[{"Yield":0,"Purity":8.1},{"Purity":6,"Yield":7}]}',
    b'[{"Yield":0,"Purity":8.1},{"Yield":7,"Purity":6}]',
    b'Purity (Result),Yield\r\n8.1,0\r\n6,7\r\n',
])
def test_device_handles_ordered_objectives_without_files_and_retries(client, tmp_path, frame):
    batch = proposal()
    batch["columns"].extend(["Solvent", "Purity"])
    batch["objective_names"].append("Purity")
    for row in batch["rows"]:
        row.update(Solvent="a,b", Purity="")
    for row in batch["features_only"]:
        row["Solvent"] = "a,b"
    assert client.post("/auto/proposal", json=batch).status_code == 200
    sends = []
    offline = True

    def requester(method, path, payload=None):
        if path == "/auto/results" and offline:
            raise OSError("temporary connection problem")
        response = client.open(path, method=method, json=payload)
        return response.status_code, response.get_json(silent=True)

    def send(data, begin):
        begin()
        sends.append(json.loads(data))

    def connect():
        return FolderBridge("http://unused", tmp_path/"out", tmp_path/"in", requester=requester,
                            sender=send, instrument_csv=False)

    bridge = connect()
    assert bridge.poll_once()
    assert sends == [{"features_only":batch["features_only"]}]
    bridge.stage_incoming_result(frame)
    assert not bridge.poll_once()
    offline = False
    assert connect().poll_once()
    assert not (tmp_path/"in").exists() and not (tmp_path/"out").exists()
    assert len(sends) == 1
    reply = client.get("/auto/results?campaign_id=campaign-1&proposal_id=proposal-1")
    assert len(reply.json["rows"]) == 2
    assert reply.json["rows"][0]["Yield"] in (0, "0")
    assert reply.json["rows"][0]["Purity"] in (8.1, "8.1")


def test_idle_private_polls_do_not_reserve_server_slots(client, monkeypatch):
    from src.api import auto_routes
    monkeypatch.setenv("SPACE_ID", "realgcp/CEDOS")
    monkeypatch.setattr(auto_routes, "_MAX_EXCHANGES", 1)
    a, b = ({"X-CEDOS-Exchange": c * 64} for c in ("a", "b"))
    assert client.get("/auto/status", headers=a).json["status"] == "idle"
    assert client.post("/auto/proposal", headers=a, json={}).status_code == 400
    assert client.post("/auto/proposal", headers=b, json=proposal()).status_code == 200
    assert client.post("/auto/proposal", headers=a, json=proposal()).status_code == 503
    assert client.get("/auto/status", headers=b).json["status"] == "pending"
    client.post("/auto/stop", headers=b, json={"campaign_id":"campaign-1"})
    assert client.post("/auto/proposal", headers=a, json=proposal()).status_code == 200


def connect_folder(client, tmp_path, logs=None, requester=None):
    def request(method, path, payload=None):
        response = client.open(path, method=method, json=payload)
        return response.status_code, response.get_json(silent=True)

    return FolderBridge("http://unused", tmp_path/"out", tmp_path/"in",
                        requester=requester or request, logger=(logs if logs is not None else []).append)


def test_single_new_file_only_restart_ambiguity_and_reused_name(client, tmp_path):
    log = []
    bridge = connect_folder(client, tmp_path, log)
    path = bridge.results_dir / "run.csv"
    old = bridge.results_dir / "leftover.csv"
    old.write_text("Yield\n88\n92\n")
    path.write_text("Yield\n11\n12\n")
    for number in (1, 2):
        batch = f"p{number}"
        assert client.post("/auto/proposal", json=proposal(batch=batch)).status_code == 200
        assert bridge.poll_once()
        bridge = connect_folder(client, tmp_path, log)
        assert bridge.poll_once()
        assert client.get("/auto/status").json["status"] == "dispatched"
        path.write_text(f"Yield\n{number}.5\n2\n")
        other = path.with_name("second.csv")
        other.write_text("Yield\n33\n44\n")
        assert not bridge.poll_once()
        assert "Multiple new" in log[-1] and path.exists() and other.exists()
        other.unlink()
        assert bridge.poll_once()
        other.write_text("Yield\n99\n99\n")
        assert bridge.poll_once() and other.exists()
        reply = client.get(f"/auto/results?campaign_id=campaign-1&proposal_id={batch}")
        assert reply.json["rows"] == [{"Yield": f"{number}.5"}, {"Yield":"2"}]
        assert client.post(f"/auto/results/{batch}/ack", json={"campaign_id":"campaign-1"}).status_code == 200
        other.unlink()
    assert (path.parent/"SENT_run.csv").read_text() == "Yield\n1.5\n2\n"
    assert (path.parent/"SENT_2_run.csv").read_text() == "Yield\n2.5\n2\n"
    assert old.read_text() == "Yield\n88\n92\n"


@pytest.mark.parametrize("bad", [
    "Yield\n", "Yeld\n5\n2\n", "Yield,Yield\n1,2\n3,4\n",
    "Yield,Yield (Result)\n1,2\n3,4\n", "Yield\n1,2\n3,4\n", 'Yield\n5\n"2',
    "Yield\nNaN\n2\n", "Yield\n1\ninf\n", "Yield\npending\n2\n",
    "Temperature,Yield\n35,77\n25,23\n", "source,Yield\nB,12\nA,23\n",
])
def test_invalid_file_waits_for_correction_without_archiving(client, tmp_path, bad):
    batch = proposal()
    batch["columns"].append("source")
    for row in batch["rows"]:
        row["source"] = "A"
    assert client.post("/auto/proposal", json=batch).status_code == 200
    bridge = connect_folder(client, tmp_path)
    assert bridge.poll_once()
    path = bridge.results_dir/"test.csv"
    path.write_text(bad)
    assert not bridge.poll_once() and path.exists()
    assert client.get("/auto/status").json["status"] == "dispatched"
    path.write_text("source,Temperature,Yield\nA,25,4\nA,35,\n")
    assert bridge.poll_once()
    assert not path.exists()
    assert client.get("/auto/results?campaign_id=campaign-1&proposal_id=proposal-1").json["rows"] == [
        {"Yield":"4"}, {"Yield":""}]


def test_writer_between_rows_and_lost_upload_reply(client, tmp_path, monkeypatch):
    lose_reply = True
    def request(method, path, payload=None):
        nonlocal lose_reply
        response = client.open(path, method=method, json=payload)
        if path == "/auto/results" and lose_reply:
            lose_reply = False
            raise OSError("lost upload response")
        return response.status_code, response.get_json(silent=True)

    assert client.post("/auto/proposal", json=proposal()).status_code == 200
    bridge = connect_folder(client, tmp_path, requester=request)
    assert bridge.poll_once()
    path = bridge.results_dir/"test.csv"
    path.write_text("Yield\n1\n")
    with monkeypatch.context() as patch:
        patch.setattr("imex.cedos_imex.time.sleep", lambda _seconds: path.write_text("Yield\n1\n2\n"))
        assert bridge.poll_once()
    assert path.exists() and client.get("/auto/status").json["status"] == "dispatched"
    assert not bridge.poll_once()
    assert path.exists() and client.get("/auto/status").json["status"] == "results_ready"
    assert connect_folder(client, tmp_path).poll_once()
    assert not path.exists() and path.with_name("SENT_test.csv").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows share-mode check")
def test_held_open_writer_is_never_consumed(client, tmp_path):
    assert client.post("/auto/proposal", json=proposal()).status_code == 200
    bridge = connect_folder(client, tmp_path)
    assert bridge.poll_once()
    path = bridge.results_dir/"run.csv"
    with path.open("w") as f:
        f.write("Yield\n1\n")
        f.flush()
        assert not bridge.poll_once()
        assert client.get("/auto/status").json["status"] == "dispatched"
        f.write("2\n")
    assert bridge.poll_once()
    assert path.with_name("SENT_run.csv").read_text() == "Yield\n1\n2\n"


def test_position_and_blank_cells_over_csv_json_and_server(client):
    from imex.measurements import instrument_results
    batch = proposal()
    batch["columns"].append("Purity")
    batch["objective_names"].append("Purity")
    assert instrument_results(b"Yield,Purity\n,\n0,10\n", batch) == [
        {"Yield":"", "Purity":""}, {"Yield":"0", "Purity":"10"}]
    assert instrument_results(b'[{"Yield":4},{"Purity":null}]', batch) == [
        {"Yield":4,"Purity":""}, {"Yield":"", "Purity":""}]
    for invalid in (b'[{"bad":3}]', b'{"campaign_id":"old","rows":[{"Yield":2,"Purity":0}]}',
                    b'[{"Yield":1,"Yield":3,"Purity":10}]', b'[1,2]'):
        with pytest.raises(ValueError):
            instrument_results(invalid, batch)
    assert client.post("/auto/proposal", json=batch).status_code == 200
    assert client.post("/auto/proposal/proposal-1/ack", json={"campaign_id":"campaign-1"}).status_code == 200
    for invalid in ([], [{"Yield":3}], [{"Yield":3,"Purity":"?"}],
                    [{"Yield":1,"Purity":4,"Temperature":35},{"Yield":2,"Purity":3}]):
        assert client.post("/auto/results", json=dict(results(), rows=invalid)).status_code == 400
        assert client.get("/auto/status").json["status"] == "dispatched"
