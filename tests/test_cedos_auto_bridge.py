"""Identified local Auto/IMEX handoff and folder transport regression checks."""

import csv
import json

import pytest

from app import app
from imex.cedos_imex import FolderBridge
from src.api.auto_routes import _reset_auto_state


@pytest.fixture
def client():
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
            {"row_id": "row-1", "Temperature": 25, "Yield": ""},
            {"row_id": "row-2", "Temperature": 35, "Yield": ""},
        ],
    }


def results(campaign="campaign-1", batch="proposal-1", first="0.4"):
    return {
        "campaign_id": campaign,
        "proposal_id": batch,
        "rows": [
            {"row_id": "row-2", "Yield": "0.8"},
            {"row_id": "row-1", "Yield": first},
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
    assert client.post("/auto/results", headers=other, json=results()).status_code == 409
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
def test_folder_round_trip_preserves_identity_and_requires_merge_ack(client, tmp_path, optimizer):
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
    assert list((tmp_path / "results").iterdir()) == [result_path]
    assert result_path.read_text(encoding="utf-8") == "Yield\n0.4\n0.8\n"

    fetched = client.get("/auto/results?campaign_id=campaign-1&proposal_id=proposal-1")
    assert fetched.status_code == 200
    assert fetched.json["rows"] == [{"row_id":"row-1", "Yield":"0.4"}, {"row_id":"row-2", "Yield":"0.8"}]
    assert client.post("/auto/proposal", json=proposal(batch="proposal-2")).status_code == 409
    assert client.post("/auto/results/proposal-1/ack",
                       json={"campaign_id": "campaign-1"}).status_code == 200
    assert client.post("/auto/proposal", json=proposal(batch="proposal-2")).status_code == 200
    assert client.post("/auto/results", json=results()).get_json()["duplicate"] is True
    assert client.post("/auto/results", json=results(first="0.5")).status_code == 409


def test_lease_release_and_retry_do_not_lose_proposal(client):
    assert client.post("/auto/proposal", json=proposal()).status_code == 200
    first = client.get("/auto/proposal")
    assert first.status_code == 200
    assert first.get_json()["row_ids"] == ["row-1", "row-2"]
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
    assert client.post("/auto/results", json=results()).status_code == 409
    assert client.post("/auto/proposal/proposal-1/ack",
                       json={"campaign_id": "campaign-1"}).status_code == 200
    assert client.post("/auto/results", json=results(campaign="other")).status_code == 409
    incomplete = results()
    incomplete["rows"][0]["Yield"] = ""
    assert client.post("/auto/results", json=incomplete).status_code == 400
    changed_feature = results()
    changed_feature["rows"][0]["Temperature"] = 99
    assert client.post("/auto/results", json=changed_feature).status_code == 400
    assert client.post("/auto/results", json=results()).status_code == 200
    assert client.post("/auto/results", json=results()).get_json()["duplicate"] is True
    assert client.post("/auto/results", json=results(first="0.5")).status_code == 409
    assert client.get("/auto/results?campaign_id=other&proposal_id=proposal-1").status_code == 409
    assert client.post("/auto/results/proposal-1/ack",
                       json={"campaign_id": "campaign-1"}).status_code == 200
    assert client.post("/auto/stop", json={"campaign_id": "campaign-1"}).status_code == 200
    assert client.post("/auto/stop", json={"campaign_id": "campaign-1"}).status_code == 200
    assert client.post("/auto/proposal", json=proposal(campaign="other")).status_code == 200


@pytest.mark.parametrize("contents, explanation", [
    ("Yield\n0.3\n", "Expected 2"),
    ("Yield\n0.3\n0.4\n0.5\n", "Expected 2"),
    ("Temperature,Yield\n25,1\n35,\n", "finite number"),
    ("Yield\nNaN\n0.4\n", "finite number"),
    ("Yield\n1.3\ninf\n", "finite number"),
    ("Yield\n1.3\n1_0\n", "finite number"),
    ("Other\n3\n4\n", "missing objective"),
    ("Yield,Yield\n1,2\n3,4\n", "duplicate column"),
    ("Yield\n1,2\n3\n", "columns"),
    ("Temperature,Yield\n35,1\n25,2\n", "Check the row order"),
    ("row_id,Yield\nrow-1,0.5\nwrong-row,0.8\n", "row IDs must match"),
])
def test_folder_keeps_bad_result_file_for_correction(client, tmp_path, contents, explanation):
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
    assert bridge.poll_once() is False
    assert result_path.exists()
    assert any(explanation in line for line in logs)
    assert client.get("/auto/results?campaign_id=campaign-1&proposal_id=proposal-1").status_code == 202
    result_path.write_text("\ufeffYield (Result),Temperature\n0.25,25\n0,35\n", encoding="utf-8")
    assert bridge.poll_once()
    response = client.get("/auto/results?campaign_id=campaign-1&proposal_id=proposal-1")
    assert response.json["rows"] == [{"row_id":"row-1","Yield":"0.25"}, {"row_id":"row-2","Yield":"0"}]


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
    (tmp_path / "in" / "Results_analyzer.csv").write_text("row_id,Yield\nrow-2,8\nrow-1,6\n")
    assert bridge.poll_once()
    assert [p.name for p in (tmp_path / "in").iterdir()] == ["Results_analyzer.csv"]
    response = client.get("/auto/results?campaign_id=campaign-1&proposal_id=proposal-1")
    assert response.json["rows"] == [{"row_id":"row-1","Yield":"6"}, {"row_id":"row-2","Yield":"8"}]


def test_wait_for_new_csv_restart_and_filename_reuse(client, tmp_path):
    def requester(method, path, payload=None):
        response = client.open(path, method=method, json=payload)
        return response.status_code, response.get_json(silent=True)

    def connect():
        return FolderBridge("http://unused", tmp_path / "out", tmp_path / "in", requester=requester)

    bridge = connect()
    analyzer = tmp_path / "in" / "measure.csv"
    analyzer.write_text("Yield\n9\n10\n")
    for batch, values in [("first", ["1.2", "2.8"]), ("second", ["3.1", "4.3"])]:
        assert client.post("/auto/proposal", json=proposal(batch=batch)).status_code == 200
        assert bridge.poll_once() and connect().poll_once()
        assert client.get("/auto/status").json["status"] == "dispatched"
        analyzer.write_text("Yield\n" + "\n".join(values) + "\n")
        extra = tmp_path / "in" / "another.csv"
        extra.write_text("Yield\n20\n40\n")
        assert not bridge.poll_once()
        assert client.get("/auto/status").json["status"] == "dispatched"
        extra.unlink()
        assert connect().poll_once()
        reply = client.get(f"/auto/results?campaign_id=campaign-1&proposal_id={batch}")
        assert [row["Yield"] for row in reply.json["rows"]] == values
        assert client.post(f"/auto/results/{batch}/ack", json={"campaign_id":"campaign-1"}).status_code == 200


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
    for bad in [b'{"rows":[{"Yield":1}]}', b'[{"Yield":1},{"Yield":2}]',
                b'[{"Temperature":25,"Yield":0,"Purity":1},{"Temperature":35,"Yield":7,"Purity":2}]',
                b'{"campaign_id":"another","rows":[{"Yield":0,"Purity":1},{"Yield":7,"Purity":2}]}']:
        with pytest.raises(ValueError):
            bridge.stage_incoming_result(bad)
    bridge.stage_incoming_result(frame)
    assert not bridge.poll_once()
    offline = False
    assert connect().poll_once()
    assert not (tmp_path/"in").exists() and not (tmp_path/"out").exists()
    assert len(sends) == 1
    reply = client.get("/auto/results?campaign_id=campaign-1&proposal_id=proposal-1")
    assert reply.json["rows"] == [
        {"row_id":"row-1", "Yield":"0", "Purity":"8.1"},
        {"row_id":"row-2", "Yield":"7", "Purity":"6"},
    ]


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
