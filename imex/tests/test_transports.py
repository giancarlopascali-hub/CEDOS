"""Exercise instrument IO without attaching laboratory equipment."""

import json
import socket
import time

import libusb_package
import pytest
import serial
import usb.core
import usb.util

from imex.cedos_imex import FolderBridge
from imex.transports import Instruments, Lines, NetworkInput, network_sender


def receive(read):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        items = read()
        if items:
            return items
        time.sleep(.005)
    pytest.fail("Timed out waiting for the instrument message")


@pytest.mark.parametrize("protocol", ["TCP", "UDP"])
def test_loopback_network_send_and_receive(protocol):
    config = dict(mode="network", host="127.0.0.1", port=0, protocol=protocol)
    listener = NetworkInput(config)
    started = []
    try:
        send = network_sender(dict(config, port=listener.socket.getsockname()[1]))
        send(b'{"reading":25}\n', lambda: started.append(True))
        assert [json.loads(item) for item in receive(listener.read)] == [{"reading": 25}]
        assert started == [True]
    finally:
        listener.close()


def test_tcp_input_accepts_partial_lines_multiple_messages_and_eof():
    listener = NetworkInput(dict(host="127.0.0.1", port=0, protocol="TCP"))
    try:
        with socket.create_connection(listener.socket.getsockname()) as peer:
            peer.sendall(b'{"x"')
            assert listener.read() == []
            peer.sendall(b':1}\n{"x":2}\n{"x":3}')
            assert receive(listener.read) == [b'{"x":1}', b'{"x":2}']
        assert receive(listener.read) == [b'{"x":3}']
        with socket.create_connection(listener.socket.getsockname()) as peer:
            peer.sendall(b'Yield\r\n4.7\r\n8.2')
        assert receive(listener.read)[0].splitlines() == [b"Yield", b"4.7", b"8.2"]
    finally:
        listener.close()


def test_csv_frames_wait_for_the_complete_batch():
    lines = Lines()
    assert lines.feed(b"Yield,Z\r\n2,1.3\r\n3,") == []
    assert lines.feed(b"1.5\r\n") == []
    frames = lines.feed(b'\r\n[{"Yield":4}]\n')
    assert frames[0].splitlines() == [b"Yield,Z", b"2,1.3", b"3,1.5"]
    assert json.loads(frames[1]) == [{"Yield":4}]


def test_serial_shared_handle_and_incremental_read(monkeypatch):
    device = serial.serial_for_url("loop://", baudrate=9600, timeout=0)
    monkeypatch.setattr(serial, "Serial", lambda *args, **kw: device)
    config = dict(mode="serial", port="COM-test", baud=9600)
    with Instruments() as ports:
        send, read = ports.sender(config), ports.receiver(config)
        with pytest.raises(ValueError, match="baud rate"):
            ports.receiver(dict(config, baud=19200))
        sends = []
        send(b'{"serial"', lambda: sends.append(1))
        assert read() == []
        send(b':true}\n', lambda: sends.append(2))
        assert receive(read) == [b'{"serial":true}'] and sends == [1, 2]
    assert not device.is_open


class Endpoint:
    bmAttributes = usb.util.ENDPOINT_TYPE_BULK
    wMaxPacketSize = 64

    def __init__(self, address):
        self.bEndpointAddress = address
        self.pending = []

    def write(self, data, timeout):
        self.pending.append(data)
        return len(data)

    def read(self, size, timeout):
        if not self.pending:
            raise usb.core.USBTimeoutError("no data")
        return self.pending.pop(0)


class Interface(list):
    bAlternateSetting = 0
    bInterfaceNumber = 1


def test_usb_both_endpoints_selection_timeouts_and_cleanup(monkeypatch):
    assert libusb_package.get_libusb1_backend() is not None
    outgoing, incoming, alternate = Endpoint(0x02), Endpoint(0x81), Endpoint(0x82)

    class Device:
        serial_number = "synthetic"

        def get_active_configuration(self):
            return [Interface([outgoing, incoming, alternate])]

    dev = Device()
    monkeypatch.setattr(libusb_package, "find", lambda **kw: [dev])
    calls = []
    for name in ("claim_interface", "release_interface", "dispose_resources"):
        monkeypatch.setattr(usb.util, name, lambda *args, label=name: calls.append((label, args)))
    cfg = dict(mode="usb", vid=123, pid=456, endpoint=None, serial_number="synthetic")
    with Instruments() as ports:
        send = ports.sender(cfg)
        with pytest.raises(ValueError, match="endpoint"):
            ports.receiver(cfg)
        read = ports.receiver(dict(cfg, endpoint=0x81))
        send(b'{"hardware":2}\n', lambda: None)
        assert outgoing.pending == [b'{"hardware":2}\n']
        assert read() == []
        incoming.pending.extend([b'{"read', b'out":2}\n'])
        assert read() == [] and read() == [b'{"readout":2}']
    assert [name for name, _args in calls] == ["claim_interface", "release_interface", "dispose_resources"]


def test_delivery_receipt_survives_restart_and_uncertain_writes(tmp_path):
    proposal = {"features_only": [{"x": 2}]}
    writes = []

    def send(data, begin):
        begin()
        writes.append(json.loads(data))

    def bridge(sender):
        return FolderBridge("http://localhost", tmp_path, tmp_path, sender=sender)

    bridge(send)._send_once(proposal, "batch", "p1")
    bridge(send)._send_once(proposal, "batch", "p1")
    assert writes == [proposal]

    def interrupted(data, begin):
        begin()
        raise OSError("device disconnected")

    with pytest.raises(OSError):
        bridge(interrupted)._send_once(proposal, "uncertain", "p2")
    with pytest.raises(ValueError, match="Unconfirmed delivery"):
        bridge(send)._send_once(proposal, "uncertain", "p2")
    assert writes == [proposal]

    def offline(data, begin):
        raise OSError("connection refused before writing")

    with pytest.raises(OSError):
        bridge(offline)._send_once(proposal, "retry", "p3")
    bridge(send)._send_once(proposal, "retry", "p3")
    assert writes == [proposal, proposal]
