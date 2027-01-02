"""Regression tests for audit round 28: the round 27 re-review
residual. The page loaded after round 27, but its script never
presented the token on API calls (only the WebSocket read it, and
nothing wrote it), so with WT3D_TOKEN set every API call returned
401. The page now obtains, stores, and presents the credential;
the server side is unchanged.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "wildtrack3d-live" / "index.html").read_text()


def test_page_obtains_and_stores_the_token():
    # The write side the socket's read always assumed: a prompt
    # whose entry lands in browser storage under the same key.
    assert "localStorage.setItem('wt3d_token'" in PAGE
    assert "window.prompt(" in PAGE
    assert "localStorage.getItem('wt3d_token')" in PAGE


def test_api_calls_present_the_token_header():
    assert "headers.set('X-WT3D-Token', token)" in PAGE
    # A refused call asks once and retries: the 401 path exists.
    assert "res.status === 401" in PAGE
    assert "wt3dAskToken()" in PAGE


def test_every_api_fetch_goes_through_the_wrapper():
    # Remove the wrapper itself; no bare fetch( may remain anywhere
    # else in the page (the name apiFetch( is not a bare fetch().
    start = PAGE.index("async function apiFetch")
    end = PAGE.index("/* ---------------- status", start)
    remainder = PAGE[:start] + PAGE[end:]
    assert not re.search(r"(?<!api)fetch\(", remainder)
    # Six call sites route through it: status, upload, detect,
    # track, job polling, and the first-frame image.
    calls = len(re.findall(r"apiFetch\(", PAGE)) - 1  # minus the definition
    assert calls >= 6


def test_first_frame_loads_through_the_wrapper():
    assert "apiFetch(`/api/clips/${data.clip_id}/first.png`)" in PAGE
    assert "URL.createObjectURL(await firstRes.blob())" in PAGE


def test_websocket_uses_the_shared_stored_token():
    block = PAGE[PAGE.index("function connectWs"):]
    block = block[:block.index("state.ws.binaryType")]
    assert "wt3dStoredToken()" in block
    assert "['wt3d-auth', wt3dToken]" in block
