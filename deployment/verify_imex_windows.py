"""Exercise the released Windows binary against an isolated CEDOS exchange."""

import csv
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from pathlib import Path
from unittest.mock import patch

from flask import Flask
from pywinauto import Desktop
from pywinauto.application import process_module
from werkzeug.serving import make_server

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.api.auto_routes import auto_bp
from imex.desktop import ExchangeWindow


def check_window(exe):
    # Find only the Tk window opened by this copy of the executable.
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = subprocess.SW_HIDE
    with subprocess.Popen([exe], startupinfo=startup) as process:
        window = Desktop(backend="win32").window(title="CEDOS-IMEX", class_name="TkTopLevel",
            visible_only=False, predicate_func=lambda element: Path(process_module(element.process_id)) == exe)
        try:
            window.wait("exists", timeout=45)
            window.close()
            assert process.wait(timeout=15) == 0, "The desktop window did not close cleanly"
        finally:
            if process.poll() is None:
                process.terminate()


def proposal():
    return {
        "campaign_id": "release-check", "proposal_id": "batch-1", "optimizer": "bo",
        "dataset_rev": 1, "config_rev": 1, "columns": ["x", "y"], "objective_names": ["y"],
        "suggestions": [{"x": 2}], "features_only": [{"x": 2}],
        "rows": [{"row_id": "row-1", "x": 2, "y": ""}],
    }

def check_exchange(exe, server, client, folder, key):
    headers = {"X-CEDOS-Exchange": key}
    assert client.post("/auto/proposal", json=proposal(), headers=headers).status_code == 200
    command = [exe, "--once", "--server", server + "/#imex=" + key,
               "--proposals-dir", folder / "proposals", "--results-dir", folder / "results"]
    subprocess.run(command, check=True, timeout=45)
    proposal_csv, = (folder / "proposals").glob("Proposal_*.csv")
    with proposal_csv.open(encoding="utf-8", newline="") as handle:
        assert list(csv.DictReader(handle)) == [{"row_id": "row-1", "x": "2"}]
    template, = (folder / "results").glob("Results_*.csv.example")
    result = template.with_suffix("")
    result.write_text("row_id,y\nrow-1,7.5\n", encoding="utf-8")
    subprocess.run(command, check=True, timeout=45)
    assert result.with_name("SENT_" + result.name).is_file()
    reply = client.get("/auto/results", query_string={"campaign_id": "release-check", "proposal_id": "batch-1"},
                       headers=headers)
    assert reply.status_code == 200 and reply.json["rows"] == [{"row_id": "row-1", "y": "7.5"}]


def check_connection_controls(server, folder, client):
    root = tk.Tk()
    root.withdraw()
    form = ExchangeWindow(root)

    def wait_until(predicate, description):
        deadline = time.monotonic() + 20
        while not predicate():
            if time.monotonic() >= deadline:
                raise AssertionError(f"Expected {description}. Activity: {form.activity.get('1.0', 'end')}")
            root.update()
            time.sleep(0.05)

    try:
        assert [form.tabs.tab(tab, "text") for tab in form.tabs.tabs()] == ["Hardware Control", "Analytics Readout"]
        for panel in (form.hardware, form.analytics):
            assert panel.mode.get() == "folder" and set(panel.frames) == {"folder", "serial", "network", "usb"}
        form.server.set(server)
        form.hardware.values["folder"].set(str(folder / "proposals"))
        form.analytics.values["folder"].set(str(folder / "results"))
        with patch("imex.desktop.desktop_exchange_folder", return_value=folder / "state"):
            form.connect_button.invoke()
            wait_until(lambda: form.status.get() == "Connected", "connection with bare Space address")
            link = form.server.get()
            key = link.split("/#imex=")[1]
            assert len(key) == 64 and key not in form.activity.get("1.0", "end")
            with patch("imex.desktop.webbrowser.open") as browser:
                form.open_button.invoke()
                browser.assert_called_once_with(link)
            form.connect_button.invoke()
            wait_until(lambda: form.status.get() == "Disconnected", "stop and unlock controls")

            # Reconnect to that same exchange with independent TCP hardware and UDP readout.
            with socket.socket() as hardware, socket.socket(type=socket.SOCK_DGRAM) as analyzer:
                hardware.bind(("127.0.0.1", 0))
                hardware.listen()
                hardware.settimeout(15)
                with socket.socket(type=socket.SOCK_DGRAM) as free_port:
                    free_port.bind(("127.0.0.1", 0))
                    readout_address = free_port.getsockname()
                form.hardware.mode.set("network")
                form.hardware.values["port"].set(str(hardware.getsockname()[1]))
                form.analytics.mode.set("network")
                form.analytics.values["port"].set(str(readout_address[1]))
                form.analytics.values["protocol"].set("UDP")
                labels = [form.diagram.itemcget(i, "text") for i in form.diagram.find_all() if form.diagram.type(i) == "text"]
                assert "TCP" in labels and "UDP" in labels
                form.connect_button.invoke()
                wait_until(lambda: form.status.get() == "Connected", "connection with copied URL")
                headers = {"X-CEDOS-Exchange": key}
                assert client.post("/auto/proposal", json=proposal(), headers=headers).status_code == 200
                peer, _ = hardware.accept()
                with peer, peer.makefile("rb") as stream:
                    batch = json.loads(stream.readline())
                assert batch["row_ids"] == ["row-1"] and batch["features_only"] == [{"x": 2}]
                result = dict(campaign_id=batch["campaign_id"], proposal_id=batch["proposal_id"],
                              rows=[dict(row_id="row-1", y=7.5)])
                # The analyzer may immediately correct an invalid instrument reply.
                bad = dict(result, rows=[dict(row_id="row-1", x=3, y=99)])
                analyzer.sendto(json.dumps(bad).encode(), readout_address)
                analyzer.sendto(json.dumps(result).encode(), readout_address)
                query = dict(campaign_id=batch["campaign_id"], proposal_id=batch["proposal_id"])
                def received():
                    response = client.get("/auto/results", headers=headers, query_string=query)
                    return response.status_code == 200 and response.json["rows"] == [{"row_id":"row-1", "y":"7.5"}]
                wait_until(received, "measurement from UDP readout")
                wait_until(lambda: "changes proposed x" in form.activity.get("1.0", "end"), "rejected readout in activity log")
                form.connect_button.invoke()
                wait_until(lambda: form.status.get() == "Disconnected", "close network connections")
    finally:
        root.destroy()


if __name__ == "__main__":
    exe = Path(sys.argv[1]).resolve(strict=True)
    subprocess.run([exe, "--check-drivers"], check=True, timeout=45)
    check_window(exe)
    app = Flask(__name__)
    app.register_blueprint(auto_bp)
    os.environ["SPACE_ID"] = "local/release-test"
    with make_server("127.0.0.1", 0, app) as http:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as folder, app.test_client() as client:
                server = f"http://127.0.0.1:{http.server_port}"
                check_connection_controls(server, Path(folder), client)
                check_exchange(exe, server, client, Path(folder), secrets.token_hex(32))
        finally:
            http.shutdown()
    print("Windows EXE, USB runtime, two-tab pairing, folder exchange and mixed TCP/UDP batch passed.")
