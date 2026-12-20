"""Exercise the released Windows binary against an isolated CEDOS exchange."""

import csv
import os
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from pathlib import Path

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


def check_exchange(exe, server, client, folder, code):
    headers = {"Authorization": f"Bearer {code}"}
    proposal = {
        "campaign_id": "release-check", "proposal_id": "batch-1", "optimizer": "bo",
        "dataset_rev": 1, "config_rev": 1, "columns": ["x", "y"], "objective_names": ["y"],
        "suggestions": [{"x": 2}], "features_only": [{"x": 2}],
        "rows": [{"row_id": "row-1", "x": 2, "y": ""}],
    }
    assert client.post("/auto/proposal", json=proposal, headers=headers).status_code == 200
    token_file = folder / "access.txt"
    token_file.write_text(code, encoding="utf-8")
    command = [exe, "--once", "--server", server, "--token-file", token_file,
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


def check_connection_controls(server, folder, code):
    root = tk.Tk()
    root.withdraw()
    form = ExchangeWindow(root)

    def wait_for_status(expected):
        deadline = time.monotonic() + 20
        while form.status.get() != expected:
            if time.monotonic() >= deadline:
                raise AssertionError(f"Expected {expected!r}. Activity: {form.activity.get('1.0', 'end')}")
            root.update()
            time.sleep(0.05)

    try:
        form.server.set(server)
        form.proposals.set(str(folder / "proposals"))
        form.results.set(str(folder / "results"))
        form.code.set("incorrect")
        form.connect_button.invoke()
        wait_for_status("Connection failed. See activity below.")
        form.code.set(code)
        form.connect_button.invoke()
        wait_for_status("Connected")
        form.connect_button.invoke()
        wait_for_status("Disconnected")
        assert code not in form.activity.get("1.0", "end")
    finally:
        root.destroy()


if __name__ == "__main__":
    exe = Path(sys.argv[1]).resolve(strict=True)
    check_window(exe)
    app = Flask(__name__)
    app.register_blueprint(auto_bp)
    code = secrets.token_urlsafe(24)
    os.environ.update(SPACE_ID="local/release-test", CEDOS_AUTO_TOKEN=code)
    with make_server("127.0.0.1", 0, app) as http:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as folder, app.test_client() as client:
                server = f"http://127.0.0.1:{http.server_port}"
                check_connection_controls(server, Path(folder), code)
                check_exchange(exe, server, client, Path(folder), code)
        finally:
            http.shutdown()
    print("Windows desktop launch, proposal CSV, measured result and server acknowledgement passed.")
