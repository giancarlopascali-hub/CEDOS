"""Two-direction Windows instrument bridge for CEDOS Auto."""

import hashlib
import queue
import secrets
import sys
import threading
import time
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, ttk
from tkinter.scrolledtext import ScrolledText

from serial.tools import list_ports

from imex.cedos_imex import FolderBridge, api_request, connection_parts, desktop_exchange_folder, main as run_cli
from imex.transports import Instruments


MODES = (("Local Folder", "folder"), ("Serial (COM)", "serial"),
         ("Network (TCP/UDP)", "network"), ("USB (Direct)", "usb"))


class DirectionPanel(ttk.Frame):
    def __init__(self, parent, output, redraw):
        super().__init__(parent, padding=8)
        self.output = output
        self.mode = tk.StringVar(self, "folder")
        self.values = {}
        self.controls = []
        self.frames = {}
        direction = "Write proposals" if output else "Read results"
        modes = ttk.LabelFrame(self, text=f"Peripheral bridge mode · {direction}", padding=7)
        modes.pack(fill="x")
        for label, mode in MODES:
            button = ttk.Radiobutton(modes, text=label, value=mode, variable=self.mode)
            button.pack(side="left", padx=5)
            self.controls.append(button)
            self.frames[mode] = ttk.Frame(self, padding=(3, 8))
            self.frames[mode].columnconfigure(1, weight=1)

        def field(mode, row, label, name, default, choices=None):
            frame = self.frames[mode]
            var = self.values[name] = tk.StringVar(self, str(default))
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=3)
            if choices is None:
                widget = ttk.Entry(frame, textvariable=var)
            else:
                widget = ttk.Combobox(frame, textvariable=var, values=choices)
            widget.grid(row=row, column=1, sticky="ew", pady=3)
            self.controls.append(widget)
            return widget

        folder = "proposals" if output else "results"
        field("folder", 0, "Proposal folder" if output else "Results folder", "folder", desktop_exchange_folder() / folder)
        browse = ttk.Button(self.frames["folder"], text="Browse…", command=self.browse_folder)
        browse.grid(row=0, column=2, padx=(6, 0))
        self.controls.append(browse)
        tip = ("IMEX writes one CSV with the selected feature columns." if output else
               "Save one new CSV in proposal order. Use the objective names as headers. Blank cells are allowed. "
               "After delivery, files get a SENT_ prefix.")
        ttk.Label(self.frames["folder"], text=tip, wraplength=545).grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(5, 0))
        ports = field("serial", 0, "COM send port" if output else "COM receive port", "com", "COM100" if output else "COM101", ())
        ports.configure(postcommand=lambda: ports.configure(values=[p.device for p in list_ports.comports()]))
        field("serial", 1, "Baud rate", "baud", 9600, (1200, 2400, 4800, 9600, 19200, 38400, 57600, 115200))
        field("network", 0, "Destination host" if output else "Local listen address", "host", "127.0.0.1")
        field("network", 1, "Send port" if output else "Listen port", "port", 8888 if output else 8889)
        field("network", 2, "Protocol", "protocol", "TCP", ("TCP", "UDP")).state(["readonly"])
        field("usb", 0, "Vendor ID (hex)", "vid", "0x0483")
        field("usb", 1, "Product ID (hex)", "pid", "0x5740")
        field("usb", 2, "OUT endpoint (hex or auto)" if output else "IN endpoint (hex or auto)", "endpoint", "auto")
        field("usb", 3, "Device serial number (optional)", "serial_number", "")

        def show_mode(*_):
            for frame in self.frames.values():
                frame.pack_forget()
            self.frames[self.mode.get()].pack(fill="x")
            redraw()
        self.mode.trace_add("write", show_mode)
        show_mode()

    def browse_folder(self):
        current = Path(self.values["folder"].get()).expanduser()
        chosen = filedialog.askdirectory(parent=self, initialdir=current if current.is_dir() else Path.home())
        if chosen:
            self.values["folder"].set(chosen)

    def settings(self):
        mode = self.mode.get()
        values = {k: v.get().strip() for k, v in self.values.items()}
        if mode == "folder":
            if not values["folder"]:
                raise ValueError("Choose an exchange folder.")
            return dict(mode=mode, folder=Path(values["folder"]).expanduser().resolve())
        if mode == "serial":
            if not values["com"] or not values["baud"].isdigit() or int(values["baud"]) < 1:
                raise ValueError("Enter a COM port and positive baud rate.")
            return dict(mode=mode, port=values["com"], baud=int(values["baud"]))
        if mode == "network":
            if (not values["host"] or not values["port"].isdigit() or not 1 <= int(values["port"]) <= 65535
                    or values["protocol"] not in {"TCP", "UDP"}):
                raise ValueError("Choose a host, a port from 1 to 65535, and TCP or UDP.")
            return dict(mode=mode, host=values["host"], port=int(values["port"]), protocol=values["protocol"])
        try:
            vid, pid = (int(values[k], 16) for k in ("vid", "pid"))
            endpoint = None if values["endpoint"].lower() in ("auto", "") else int(values["endpoint"], 16)
            if not (0 <= vid <= 65535 and 0 <= pid <= 65535 and (endpoint is None or 0 <= endpoint <= 255)):
                raise ValueError
        except ValueError:
            raise ValueError("Enter hexadecimal USB IDs and a valid endpoint or auto.") from None
        return dict(mode=mode, vid=vid, pid=pid, endpoint=endpoint, serial_number=values["serial_number"])

    def diagram_label(self):
        mode = self.mode.get()
        return self.values["protocol"].get() if mode == "network" else {"folder":"Folder", "serial":"COM", "usb":"USB"}[mode]


class ExchangeWindow:
    def __init__(self, root):
        self.root = root
        root.title("CEDOS-IMEX")
        root.minsize(620, 535)
        root.geometry("800x720")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.events = queue.Queue()
        self.stop_event = None
        self.closing = False
        self.server = tk.StringVar(root, "https://realgcp-cedos.hf.space")
        self.status = tk.StringVar(root, "Disconnected")

        tk.Label(root, text="CEDOS-IMEX 2.3.0", bg="#9d174d", fg="white", font=("Segoe UI", 18, "bold"), pady=8).pack(fill="x")
        frame = ttk.Frame(root, padding=(16, 8))
        frame.pack(fill="both", expand=True)
        link = ttk.LabelFrame(frame, text="CEDOS connection", padding=8)
        link.pack(fill="x", pady=(0, 8))
        ttk.Label(link, text="CEDOS URL").pack(side="left")
        self.address = ttk.Entry(link, textvariable=self.server)
        self.address.pack(side="left", fill="x", expand=True, padx=8)
        self.open_button = ttk.Button(link, text="Open CEDOS", command=self.open_cedos)
        self.open_button.pack(side="right")
        self.tabs = ttk.Notebook(frame)
        self.tabs.pack(fill="x")
        self.hardware = DirectionPanel(self.tabs, True, self.draw_connection)
        self.analytics = DirectionPanel(self.tabs, False, self.draw_connection)
        self.tabs.add(self.hardware, text="Hardware Control")
        self.tabs.add(self.analytics, text="Analytics Readout")
        self.diagram = tk.Canvas(frame, height=87, highlightthickness=0, background="#f3f4f6")
        self.diagram.pack(fill="x", pady=5)
        self.diagram.bind("<Configure>", self.draw_connection)
        for panel in (self.hardware, self.analytics):
            panel.values["protocol"].trace_add("write", self.draw_connection)

        actions = ttk.Frame(frame)
        actions.pack(fill="x", pady=(0, 6))
        self.connect_button = tk.Button(actions, text="Start bridge service", command=self.toggle_connection,
            bg="#047857", fg="white", padx=20, pady=5, font=("Segoe UI", 11, "bold"), relief="flat")
        self.connect_button.pack(side="left")
        ttk.Label(actions, textvariable=self.status, wraplength=425).pack(side="left", padx=12)
        log = ttk.LabelFrame(frame, text="System activity log", padding=5)
        log.pack(fill="both", expand=True)
        self.activity = ScrolledText(log, height=6, width=60, state="disabled", wrap="word", font=("Consolas", 9))
        self.activity.pack(fill="both", expand=True)

    def draw_connection(self, *_):
        if not hasattr(self, "diagram"):
            return
        canvas = self.diagram
        canvas.delete("all")
        width = max(570, canvas.winfo_width())
        step = width / 4
        half = min(68, step * 0.33)
        boxes = (("CEDOS", "Proposes", "#e0e7ff"), ("Hardware", "Runs experiments", "#dcfce7"),
                 ("Analytics", "Measures", "#fef9c3"), ("CEDOS", "Receives results", "#e0e7ff"))
        for index, (label, sub, color) in enumerate(boxes):
            x = step * (index + 0.5)
            canvas.create_rectangle(x-half, 21, x+half, 71, fill=color, outline="#9d174d", width=2)
            canvas.create_text(x, 37, text=label, font=("Segoe UI", 10, "bold"))
            canvas.create_text(x, 55, text=sub, font=("Segoe UI", 8))
            if index < 3:
                canvas.create_line(x+half, 46, x+step-half, 46, arrow=tk.LAST,
                                   dash=(3, 3) if index == 1 else (), width=2)
                if index != 1:
                    side = self.hardware if index == 0 else self.analytics
                    canvas.create_text(x+step/2, 31, text=side.diagram_label(), fill="#065f46")

    def open_cedos(self):
        try:
            base, exchange = connection_parts(self.server.get())
            if not exchange and base.startswith("https://"):
                exchange = secrets.token_hex(32)
                self.server.set(base + "/#imex=" + exchange)
            webbrowser.open(base + ("/#imex=" + exchange if exchange else "/#auto"))
        except ValueError as exc:
            self.status.set(str(exc))

    def toggle_connection(self):
        if self.stop_event is not None:
            self.stop_event.set()
            self.status.set("Finishing the current exchange…")
            self.connect_button.configure(state="disabled")
            return
        try:
            server = self.server.get().strip()
            connection_parts(server)
            hardware, analytics = self.hardware.settings(), self.analytics.settings()
        except (ValueError, OSError) as exc:
            self.status.set(str(exc))
            return
        self.stop_event = threading.Event()
        self.status.set("Connecting…")
        self.connect_button.configure(text="Stop bridge service", bg="#b91c1c")
        self.set_editable(False)
        self.open_button.state(["disabled"])
        threading.Thread(target=self.exchange, args=(server, hardware, analytics, self.stop_event), daemon=True).start()
        self.root.after(100, self.read_events)

    def set_editable(self, editable):
        for control in [self.address, *self.hardware.controls, *self.analytics.controls]:
            control.state(["!disabled" if editable else "disabled"])

    def exchange(self, server, hardware, analytics, stop):
        log = lambda msg: self.events.put(("log", msg))
        try:
            base, key = connection_parts(server)
            status, body = api_request(server, "GET", "/auto/status")
            if not key and status == 400 and isinstance(body, dict) and body.get("connection_url_required"):
                server = base + "/#imex=" + secrets.token_hex(32)
                status, body = api_request(server, "GET", "/auto/status")
                if status == 200:
                    self.events.put(("url", server))
                    log("New exchange created. Choose Open CEDOS to use it, or use the URL from an existing Auto tab.")
            if status != 200 or not isinstance(body, dict) or "campaign_id" not in body:
                raise ValueError(f"CEDOS did not accept this URL (HTTP {status}). Copy the URL from Auto Step 1.")
            fingerprint = hashlib.sha256(repr(connection_parts(server)).encode()).hexdigest()
            journal = desktop_exchange_folder() / ".bridge" / fingerprint
            with Instruments() as ports:
                sender = ports.sender(hardware)
                receiver = ports.receiver(analytics)
                bridge = FolderBridge(server, hardware.get("folder", journal), analytics.get("folder", journal / "results"),
                                      sender=sender, journal_dir=journal, logger=log,
                                      instrument_csv=analytics["mode"] == "folder")
                log(f"Hardware Control: {hardware['mode']}. Analytics Readout: {analytics['mode']}.")
                next_poll = 0
                while not stop.is_set():
                    if time.monotonic() >= next_poll:
                        okay = bridge.poll_once()
                        self.events.put(("status", "Connected" if okay else "Exchange needs attention. See activity."))
                        next_poll = time.monotonic() + 1.5
                    if receiver:
                        try:
                            messages = receiver()
                        except ValueError as exc:
                            log(f"Readout rejected: {exc}")
                            messages = []
                        for message in messages:
                            try:
                                bridge.stage_incoming_result(message)
                                next_poll = 0
                            except (ValueError, TypeError, KeyError, OSError) as exc:
                                log(f"Readout rejected: {exc}")
                    stop.wait(0.05 if receiver else 1.5)
        except Exception as exc:
            log(f"Bridge stopped: {exc}")
            self.events.put(("finished", "Connection failed. See activity below."))
        else:
            self.events.put(("finished", "Disconnected"))

    def read_events(self):
        while True:
            try:
                kind, message = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "url":
                self.server.set(message)
            elif kind == "finished":
                self.stop_event = None
                if self.closing:
                    self.root.destroy()
                    return
                self.status.set(message)
                self.connect_button.configure(text="Start bridge service", bg="#047857", state="normal")
                self.set_editable(True)
                self.open_button.state(["!disabled"])
            elif kind == "log":
                self.activity.configure(state="normal")
                self.activity.insert("end", time.strftime("%H:%M:%S  ") + message + "\n")
                self.activity.see("end")
                self.activity.configure(state="disabled")
            elif not self.stop_event.is_set():
                self.open_button.state(["!disabled"])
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
    if sys.argv[1:] == ["--check-drivers"]:
        import libusb_package
        return 0 if libusb_package.get_libusb1_backend() is not None else 1
    if len(sys.argv) > 1:
        return run_cli()
    root = tk.Tk()
    ExchangeWindow(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
