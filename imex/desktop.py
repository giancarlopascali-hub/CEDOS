"""Windows desktop entry point for the CEDOS folder exchange."""

from __future__ import annotations

import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk
from tkinter.scrolledtext import ScrolledText
from urllib.parse import urlsplit

from imex.cedos_imex import FolderBridge, api_request, desktop_exchange_folder, main as run_cli


class ExchangeWindow:
    def __init__(self, root):
        self.root = root
        self.root.title("CEDOS-IMEX")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.events = queue.Queue()
        self.stop_event = None
        self.closing = False
        self.controls = []

        frame = ttk.Frame(root, padding=18)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)
        frame.rowconfigure(8, weight=1)
        ttk.Label(frame, text="CEDOS folder exchange", font=("Segoe UI", 15, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 12))
        folder = desktop_exchange_folder()
        self.server = tk.StringVar(value="https://realgcp-cedos.hf.space")
        self.code = tk.StringVar()
        self.proposals = tk.StringVar(value=str(folder / "proposals"))
        self.results = tk.StringVar(value=str(folder / "results"))
        for row, (label, var) in enumerate((
                ("CEDOS server address", self.server), ("Auto access code", self.code),
                ("Proposal folder", self.proposals), ("Results folder", self.results)), start=1):
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=4)
            entry = ttk.Entry(frame, textvariable=var, width=46, show="*" if var is self.code else "")
            entry.grid(row=row, column=1, sticky="ew", padx=8, pady=4)
            self.controls.append(entry)
            if var is self.server:
                continue
            if var is self.code:
                button = ttk.Button(frame, text="Load code file…", command=self.load_code)
            else:
                button = ttk.Button(frame, text="Browse…", command=lambda v=var: self.choose_folder(v))
            button.grid(row=row, column=2, sticky="ew")
            self.controls.append(button)
        ttk.Label(frame, text="Use the same Auto access code as in Step 1 of the Space. "
                  "For local CEDOS, leave it blank.", wraplength=520).grid(
            row=5, column=0, columnspan=3, sticky="w", pady=(4, 12))
        self.status = tk.StringVar(value="Disconnected")
        self.connect_button = ttk.Button(frame, text="Connect", command=self.toggle_connection)
        self.connect_button.grid(row=6, column=0, sticky="w")
        ttk.Label(frame, textvariable=self.status, wraplength=415).grid(
            row=6, column=1, columnspan=2, sticky="w", padx=8)
        ttk.Label(frame, text="Exchange activity").grid(row=7, column=0, columnspan=3, sticky="w", pady=(16, 3))
        self.activity = ScrolledText(frame, height=7, width=65, wrap="word", state="disabled")
        self.activity.grid(row=8, column=0, columnspan=3, sticky="nsew")

    def load_code(self):
        path = filedialog.askopenfilename(parent=self.root, title="Select your private Auto access code file")
        if path:
            try:
                self.code.set(Path(path).read_text(encoding="utf-8-sig").strip())
            except (OSError, UnicodeError):
                self.status.set("Could not read the code file. Choose a text file or paste the code.")

    def choose_folder(self, variable):
        current = Path(variable.get()).expanduser()
        folder = filedialog.askdirectory(parent=self.root, initialdir=current if current.is_dir() else Path.home())
        if folder:
            variable.set(folder)

    def toggle_connection(self):
        if self.stop_event is not None:
            self.stop_event.set()
            self.status.set("Finishing the current exchange…")
            self.connect_button.state(["disabled"])
            return
        server = self.server.get().strip().rstrip("/")
        try:
            url = urlsplit(server)
            if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
                    or url.password is not None or url.path or url.query or url.fragment):
                raise ValueError
        except ValueError:
            self.status.set("Copy the CEDOS server address shown in Auto Step 1.")
            return
        folders = [self.proposals.get().strip(), self.results.get().strip()]
        if not all(folders):
            self.status.set("Choose a proposal folder and a results folder.")
            return
        self.stop_event = threading.Event()
        self.status.set("Connecting…")
        self.connect_button.configure(text="Disconnect")
        for control in self.controls:
            control.state(["disabled"])
        paths = [Path(folder).expanduser() for folder in folders]
        threading.Thread(target=self.exchange,
                         args=(server, self.code.get().strip(), *paths, self.stop_event),
                         daemon=True).start()
        self.root.after(100, self.read_events)

    def exchange(self, server, code, proposals, results, stop):
        """All HTTP and file I/O runs off the window's event thread."""
        try:
            status, body = api_request(server, "GET", "/auto/status", token=code)
            if status == 401:
                raise ValueError("Check the Auto access code supplied by the Space owner, then reconnect.")
            if status == 503:
                raise ValueError("The Auto exchange is unavailable. Check that the Space is running and its access code is configured.")
            if status != 200 or not isinstance(body, dict) or "campaign_id" not in body:
                raise ValueError(f"Could not reach the CEDOS Auto exchange (HTTP {status}). Check the server address.")
            bridge = FolderBridge(server, proposals, results, token=code,
                                  logger=lambda message: self.events.put(("log", message)))
            self.events.put(("log", f"Proposal folder: {proposals}\nResults folder: {results}"))
            while not stop.is_set():
                okay = bridge.poll_once()
                self.events.put(("status", "Connected" if okay else "Exchange needs attention. See activity below. Retrying…"))
                stop.wait(2)
        except Exception as exc:
            self.events.put(("log", f"Connection failed: {exc}"))
            self.events.put(("finished", "Connection failed. See activity below."))
        else:
            self.events.put(("finished", "Disconnected"))

    def read_events(self):
        while True:
            try:
                kind, message = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "finished":
                self.stop_event = None
                if self.closing:
                    self.root.destroy()
                    return
                self.status.set(message)
                self.connect_button.configure(text="Connect")
                self.connect_button.state(["!disabled"])
                for control in self.controls:
                    control.state(["!disabled"])
            elif kind == "log":
                self.activity.configure(state="normal")
                self.activity.insert("end", message + "\n")
                self.activity.see("end")
                self.activity.configure(state="disabled")
            elif not self.stop_event.is_set():
                self.status.set(message)
        if self.stop_event is not None:
            self.root.after(100, self.read_events)

    def close(self):
        if self.stop_event is None:
            self.root.destroy()
        else:
            self.closing = True
            self.toggle_connection()


def main():
    if len(sys.argv) > 1:
        return run_cli()
    root = tk.Tk()
    ExchangeWindow(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
