"""Regression tests for the round 6 external audit residual (V1)."""

import socket
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import accidental_rulers as ar


def _patch_resolver(monkeypatch):
    monkeypatch.setattr(
        ar, "_resolve_global_addresses",
        lambda host, deadline=None: [ar.ipaddress.ip_address("127.0.0.1")],
    )


def _serve_once(handler):
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(5)
    port = listener.getsockname()[1]

    def run():
        try:
            while True:
                conn, _ = listener.accept()
                threading.Thread(target=handler, args=(conn,), daemon=True).start()
        except OSError:
            pass

    threading.Thread(target=run, daemon=True).start()
    return listener, port


def test_body_drip_then_stall_ends_at_deadline(monkeypatch):
    """Bytes drip in inside every socket window, then the peer
    stalls. With the per-read re-clamp the fetch ends at the budget;
    with a fixed socket window it would end a full timeout later."""
    def handler(conn):
        with conn:
            conn.recv(4096)
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n"
                         b"Content-Length: 100000\r\n\r\n")
            for _ in range(6):  # about 0.9 s of drip
                try:
                    conn.sendall(b"x")
                except OSError:
                    return
                time.sleep(0.15)
            time.sleep(10)  # then stall

    listener, port = _serve_once(handler)
    _patch_resolver(monkeypatch)
    monkeypatch.setattr(ar, "_TOTAL_FETCH_SECONDS", 1.0)
    started = time.monotonic()
    try:
        with pytest.raises((TimeoutError, OSError)):
            ar._http_get(f"http://example.com:{port}/stall")
    finally:
        listener.close()
    elapsed = time.monotonic() - started
    assert elapsed < 1.7  # deadline ~1.0 s, not ~1.9 s (stall + window)


def test_tls_handshake_stall_hits_deadline(monkeypatch):
    """The peer accepts the TCP connection but never speaks TLS.
    The deadline-wrapped request ends the attempt at the budget."""
    def handler(conn):
        with conn:
            time.sleep(10)  # accept and say nothing

    listener, port = _serve_once(handler)
    _patch_resolver(monkeypatch)
    monkeypatch.setattr(ar, "_TOTAL_FETCH_SECONDS", 1.0)
    started = time.monotonic()
    try:
        with pytest.raises((TimeoutError, OSError)):
            ar._http_get(f"https://example.com:{port}/tls")
    finally:
        listener.close()
    assert time.monotonic() - started < 5


def test_retry_sleep_clamped_to_budget(monkeypatch):
    """Every attempt fails fast (connection refused); the backoff
    sleeps must not carry the call past the total budget."""
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()  # nothing listens: connects are refused at once

    calls = {"n": 0}

    def counting_resolver(host, deadline=None):
        calls["n"] += 1
        return [ar.ipaddress.ip_address("127.0.0.1")]

    monkeypatch.setattr(ar, "_resolve_global_addresses", counting_resolver)
    monkeypatch.setattr(ar, "_TOTAL_FETCH_SECONDS", 2.0)
    started = time.monotonic()
    with pytest.raises((TimeoutError, OSError)):
        ar._http_get(f"http://example.com:{port}/refused")
    elapsed = time.monotonic() - started
    assert calls["n"] >= 2  # retries did happen
    # Unclamped backoffs (1.5 s + 3.0 s) would total about 4.5 s.
    assert elapsed < 3.2
