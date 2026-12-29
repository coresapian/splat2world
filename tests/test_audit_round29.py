"""Regression tests for audit round 29: the two round 28
residuals. (1) The tracked-video element and the seven download
anchors used plain /api/ addresses, which cannot send a header,
so results could not be watched or downloaded with a token set;
they now load through the fetch wrapper as blobs, and the token
never appears in a URL. (2) The one-second status poll
re-prompted forever when the prompt was cancelled or the token
was wrong; prompting is now muted after a cancel or a refused
entry, and the page carries an explicit masked token entry with
a clear control.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]
PAGE_PATH = ROOT / "wildtrack3d-live" / "index.html"
PAGE = PAGE_PATH.read_text()

DOWNLOAD_IDS = ["up-dl-video", "up-dl-json", "up-dl-tracks", "up-dl-depth",
                "lv-dl-video", "lv-dl-json", "lv-dl-tracks"]


def test_no_plain_api_address_on_media_or_downloads():
    assert "').src = `/api" not in PAGE
    assert "').href = `/api" not in PAGE
    assert "').href = v.src" not in PAGE
    for anchor in DOWNLOAD_IDS:
        assert f"setDownload('{anchor}', `" in PAGE
    assert "loadAuthedMedia(v, `/api/clips/${state.clip.clip_id}/tracked.mp4`)" in PAGE
    assert "a.addEventListener('click'" in PAGE
    assert "await apiFetch(a.dataset.url)" in PAGE


def test_token_never_appears_in_a_url():
    assert "wt3d_token=" not in PAGE
    assert "?token" not in PAGE
    assert "&token" not in PAGE


def test_prompt_suppression_is_wired():
    assert "let wt3dPromptMuted = false;" in PAGE
    assert "res.status === 401 && !wt3dPromptMuted" in PAGE
    # Both exits mute: a cancel, and an entry the server still refuses
    # (which also forgets the refused token).
    assert "wt3dForgetToken(); wt3dPromptMuted = true;" in PAGE
    assert "} else {\n      wt3dPromptMuted = true;\n    }" in PAGE


def test_masked_entry_and_clear_control():
    assert '<input type="password" id="token-input"' in PAGE
    assert 'id="token-save"' in PAGE and 'id="token-clear"' in PAGE
    assert "$('token-save').onclick" in PAGE
    assert "$('token-clear').onclick" in PAGE
    assert "localStorage.removeItem('wt3d_token')" in PAGE
    # Saving through the entry un-mutes the prompt.
    save_block = PAGE[PAGE.index("$('token-save').onclick"):]
    save_block = save_block[:save_block.index("};")]
    assert "wt3dPromptMuted = false;" in save_block


HARNESS = r"""
const store = {};
global.localStorage = {
  getItem: k => (k in store ? store[k] : null),
  setItem: (k, v) => { store[k] = String(v); },
  removeItem: k => { delete store[k]; },
};
let prompts = 0;
const scenario = process.argv[2];
global.window = {
  prompt: () => { prompts++; return scenario === 'cancel' ? null : (scenario === 'wrong' ? 'wrong' : 'right'); },
};
const els = {};
global.$ = id => (els[id] || (els[id] = {}));
global.document = { createElement: () => ({}) };
const seen = [];
global.fetch = async (url, options) => {
  const h = options.headers.get('X-WT3D-Token');
  seen.push(h);
  return { status: h === 'right' ? 200 : 401 };
};
const html = require('fs').readFileSync(process.argv[3], 'utf8');
const script = html.match(/<script>([\s\S]*)<\/script>/)[1];
const start = script.indexOf('function wt3dStoredToken');
const end = script.indexOf('/* ---------------- status');
eval(script.slice(start, end));
(async () => {
  if (scenario === 'cancel') {
    await apiFetch('/api/status'); await apiFetch('/api/status'); await apiFetch('/api/status');
    console.log(JSON.stringify({ prompts }));
  } else if (scenario === 'wrong') {
    await apiFetch('/api/status');
    const mid = { prompts, stored: global.localStorage.getItem('wt3d_token') };
    await apiFetch('/api/status');
    console.log(JSON.stringify({ mid, prompts, seen }));
  } else {
    const r = await apiFetch('/api/status');
    console.log(JSON.stringify({ status: r.status, prompts, seen, stored: global.localStorage.getItem('wt3d_token') }));
  }
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_prompt_behaviour_under_node(tmp_path):
    harness = tmp_path / "harness.js"
    harness.write_text(HARNESS)

    def run(scenario):
        out = subprocess.run(
            ["node", str(harness), scenario, str(PAGE_PATH)],
            capture_output=True, text=True, timeout=60,
        )
        assert out.returncode == 0, out.stderr
        return json.loads(out.stdout.strip().splitlines()[-1])

    cancelled = run("cancel")
    assert cancelled["prompts"] == 1  # three polls, one prompt

    wrong = run("wrong")
    assert wrong["mid"]["prompts"] == 1
    assert wrong["mid"]["stored"] is None  # refused token forgotten
    assert wrong["prompts"] == 1  # and no re-prompt afterwards
    assert wrong["seen"] == [None, "wrong", None]

    good = run("good")
    assert good["status"] == 200
    assert good["prompts"] == 1
    assert good["seen"] == [None, "right"]
    assert good["stored"] == "right"
