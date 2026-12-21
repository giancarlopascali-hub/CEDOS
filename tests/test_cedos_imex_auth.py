"""Connection links address one exchange without leaking its ID on redirect."""

import pytest

from imex import cedos_imex


class EmptyResponse:
    status = 204

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return b""


def test_hosted_request_uses_only_private_nonredirected_header(monkeypatch):
    captured = []

    def fake_urlopen(request, timeout):
        captured.append((request, timeout))
        return EmptyResponse()

    monkeypatch.setattr(cedos_imex.urllib.request, "urlopen", fake_urlopen)
    key = "a" * 64
    status, body = cedos_imex.api_request("https://realgcp-cedos.hf.space/#imex=" + key, "GET", "/auto/proposal")
    assert (status, body) == (204, None)
    request = captured[0][0]
    assert request.full_url == "https://realgcp-cedos.hf.space/auto/proposal"
    assert key in request.unredirected_hdrs.values() and key not in request.headers.values()
    assert not request.has_header("Authorization")


def test_private_link_refuses_remote_plain_http(monkeypatch):
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("A request must not be made over plain HTTP")

    monkeypatch.setattr(cedos_imex.urllib.request, "urlopen", fail_if_called)
    with pytest.raises(ValueError, match="HTTPS"):
        cedos_imex.api_request(
            "http://example.com/#imex=" + "a" * 64, "GET", "/auto/proposal"
        )


@pytest.mark.parametrize("url", ["https://host/#imex=short", "https://host/path", "https://user@host", "file:///tmp/"])
def test_reject_invalid_connection_link(url):
    with pytest.raises(ValueError):
        cedos_imex.connection_parts(url)


def test_local_address_and_scoped_loopback():
    base = "http://127.0.0.1:5002"
    assert cedos_imex.connection_parts(base + "/") == (base, "")
    assert cedos_imex.connection_parts(base + "/#imex=" + "b" * 64) == (base, "b" * 64)
