"""Instrument-facing transports for CEDOS-IMEX. Each direction is independent."""

import socket
import time
from contextlib import ExitStack

import libusb_package
import serial
import usb.core
import usb.util


MAX_FRAME = 4 * 1024 * 1024


class Lines:
    """Frame JSON lines and complete CSV batches terminated by a blank line."""
    def __init__(self):
        self.buffer = bytearray()
        self.csv = bytearray()
        self.discarding = False

    def feed(self, data):
        if self.discarding:
            _, sep, data = data.partition(b"\n")
            if not sep:
                return []
            self.discarding = False
        self.buffer.extend(data)
        parts = self.buffer.split(b"\n")
        self.buffer = parts.pop()
        if len(self.buffer) > MAX_FRAME:
            self.buffer.clear()
            self.csv.clear()
            self.discarding = True
            raise ValueError("An instrument message exceeded the 4 MiB limit.")
        messages = []
        for line in parts:
            if len(self.csv) + len(line) > MAX_FRAME:
                self.csv.clear()
                raise ValueError("An instrument message exceeded the 4 MiB limit.")
            if not line.strip():
                if self.csv:
                    messages.append(bytes(self.csv))
                    self.csv.clear()
            elif not self.csv and line.lstrip().removeprefix(b"\xef\xbb\xbf").startswith((b"{", b"[")):
                messages.append(bytes(line))
            else:
                self.csv.extend(line)
                self.csv.append(10)
        return messages


class NetworkInput:
    def __init__(self, config):
        self.tcp = config["protocol"] == "TCP"
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM if self.tcp else socket.SOCK_DGRAM)
        self.peer = None
        self.frames = Lines()
        try:
            self.socket.bind((config["host"], config["port"]))
            if self.tcp:
                self.socket.listen(4)
            self.socket.setblocking(False)
        except Exception:
            self.socket.close()
            raise

    def close_peer(self):
        if self.peer is not None:
            self.peer.close()
            self.peer = None
        self.frames = Lines()

    def close(self):
        self.close_peer()
        self.socket.close()

    def read(self):
        if not self.tcp:
            try:
                return [self.socket.recv(65535)]
            except BlockingIOError:
                return []
        if self.peer is None:
            try:
                self.peer, _ = self.socket.accept()
            except BlockingIOError:
                return []
            self.peer.setblocking(False)
            self.last_data = time.monotonic()
        try:
            data = self.peer.recv(65536)
        except BlockingIOError:
            if time.monotonic() - self.last_data > 30:
                incomplete = bool(self.frames.buffer or self.frames.csv)
                self.close_peer()
                if incomplete:
                    raise ValueError("The TCP readout disconnected or timed out during a message.")
            return []
        except OSError:
            self.close_peer()
            raise
        if not data:
            try:
                return self.frames.feed(b"\n\n")  # A TCP close also finishes a CSV batch.
            finally:
                self.close_peer()
        self.last_data = time.monotonic()
        return self.frames.feed(data)


def network_sender(config):
    address = (config["host"], config["port"])

    def send(data, begin):
        if config["protocol"] == "TCP":
            with socket.create_connection(address, timeout=3) as peer:
                begin()
                peer.sendall(data)
        else:
            if len(data) > 65507:
                raise ValueError("Proposal exceeds one UDP datagram. Use TCP or a smaller batch.")
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as peer:
                peer.connect(address)
                begin()
                if peer.send(data) != len(data):
                    raise OSError("Incomplete UDP send.")
    return send


class Instruments(ExitStack):
    """Own open device handles for one run, sharing a COM port or USB interface."""
    def __init__(self):
        super().__init__()
        self.serial_ports = {}
        self.usb_devices = {}
        self.interfaces = set()

    def serial_port(self, config):
        key = config["port"].upper()
        if key not in self.serial_ports:
            port = serial.Serial(config["port"], config["baud"], timeout=0, write_timeout=3)
            self.callback(port.close)
            self.serial_ports[key] = port
        port = self.serial_ports[key]
        if port.baudrate != config["baud"]:
            raise ValueError("Select the same baud rate in both tabs when sharing a COM port.")
        return port

    def usb_endpoint(self, config, direction):
        key = (config["vid"], config["pid"], config["serial_number"])
        if key not in self.usb_devices:
            devices = list(libusb_package.find(find_all=True, idVendor=key[0], idProduct=key[1]))
            if key[2]:
                devices = [d for d in devices if d.serial_number == key[2]]
            if not devices:
                raise ValueError("USB device not found. Check its VID, PID, serial number and driver.")
            if len(devices) != 1:
                raise ValueError("Multiple USB devices match. Enter a device serial number.")
            self.usb_devices[key] = devices[0]
            self.callback(usb.util.dispose_resources, devices[0])
        dev = self.usb_devices[key]
        try:
            active = dev.get_active_configuration()
        except usb.core.USBError as error:
            if "Configuration not set" not in str(error):
                raise
            dev.set_configuration()
            active = dev.get_active_configuration()
        matches = [(iface, ep) for iface in active if iface.bAlternateSetting == 0 for ep in iface
                   if usb.util.endpoint_direction(ep.bEndpointAddress) == direction
                   and usb.util.endpoint_type(ep.bmAttributes) in (usb.util.ENDPOINT_TYPE_BULK, usb.util.ENDPOINT_TYPE_INTR)
                   and config["endpoint"] in (None, ep.bEndpointAddress)]
        if len(matches) != 1:
            raise ValueError("Select one matching bulk or interrupt USB endpoint for this direction.")
        interface, endpoint = matches[0]
        claim = (key, interface.bInterfaceNumber)
        if claim not in self.interfaces:
            usb.util.claim_interface(dev, interface.bInterfaceNumber)
            self.callback(usb.util.release_interface, dev, interface.bInterfaceNumber)
            self.interfaces.add(claim)
        return endpoint

    def sender(self, config):
        mode = config["mode"]
        if mode == "folder":
            return None
        if mode == "network":
            return network_sender(config)
        if mode == "serial":
            write = self.serial_port(config).write
        else:
            endpoint = self.usb_endpoint(config, usb.util.ENDPOINT_OUT)
            write = lambda data: endpoint.write(data, timeout=3000)

        def send(data, begin):
            begin()
            if write(data) != len(data):
                raise OSError("Instrument accepted an incomplete proposal.")
        return send

    def receiver(self, config):
        mode = config["mode"]
        if mode == "folder":
            return None
        if mode == "network":
            listener = NetworkInput(config)
            self.callback(listener.close)
            return listener.read
        lines = Lines()
        if mode == "serial":
            port = self.serial_port(config)
            return lambda: lines.feed(port.read(min(port.in_waiting, 65536)))
        endpoint = self.usb_endpoint(config, usb.util.ENDPOINT_IN)

        def read():
            try:
                data = endpoint.read(max(endpoint.wMaxPacketSize, 512), timeout=100)
            except usb.core.USBTimeoutError:
                return []
            return lines.feed(bytes(data))
        return read
