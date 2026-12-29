"""Regression tests for round 20 (board update 374): the
trusted-proxy warning's guidance enumerates every refused form,
and the header comment states the link-local consequence."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]

import api


@pytest.fixture(autouse=True)
def _warned_entry_isolation():
    # The warning tests arm the entry by discarding it first;
    # discard it again afterwards so the warned set is left as
    # it was found (round 24 isolation tail).
    yield
    api._INVALID_PROXY_WARNED.discard("not-an-address")


def test_warning_guidance_enumerates_every_refused_form(monkeypatch, capsys):
    monkeypatch.setenv("SPLAT2WORLD_TRUSTED_PROXIES", "not-an-address")
    api._INVALID_PROXY_WARNED.discard("not-an-address")
    assert api._trusted_proxies() == set()
    err = capsys.readouterr().err
    assert "unspecified addresses" in err
    assert "scope ids" in err


def test_header_states_the_link_local_consequence():
    text = " ".join((ROOT / "api.py").read_text().split())
    assert "link-local entry is interface-agnostic" in text
    assert "on any interface it arrives on" in text
