"""Round 26 isolation probe (board update 403): the round 18
rate-bucket scenario runs under a polluted session environment
and must still key its bucket by the canonical peer, not by
the forwarded-path sentinel."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import api
import test_audit_round18 as round18


def test_bucket_scenario_isolated_from_session_trusted_proxies(monkeypatch):
    # The dangerous inherited value: the scenario's own peer,
    # listed as a trusted proxy. Without the round 18 test's
    # delenv, its requests would take the forwarded path and
    # land in the untrusted-forward bucket instead.
    monkeypatch.setenv("SPLAT2WORLD_TRUSTED_PROXIES", "127.0.0.1")
    seen = []
    real_rate_ok = api._api_rate_ok

    def recording_rate_ok(identity):
        seen.append(identity)
        return real_rate_ok(identity)

    monkeypatch.setattr(api, "_api_rate_ok", recording_rate_ok)
    round18.test_mapped_and_plain_peer_share_one_rate_bucket(monkeypatch)
    assert seen == ["127.0.0.1", "127.0.0.1"]
