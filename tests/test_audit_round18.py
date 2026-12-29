"""Regression tests for round 18 (board update 364): the mapped
form of the unspecified address is refused like the plain form,
a direct peer's mapped and plain forms share one rate-limit
bucket, and the startup guidance names scope ids."""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import api


def test_mapped_unspecified_entry_is_refused(monkeypatch, capsys):
    """::ffff:0.0.0.0 is not itself unspecified, but it
    canonicalises to 0.0.0.0, and the trusted set stores
    canonical forms, so accepting it would trust the unspecified
    address under a disguise (the plain form has been refused
    since round 14)."""
    monkeypatch.setenv("SPLAT2WORLD_TRUSTED_PROXIES",
                       "::ffff:0.0.0.0, ::ffff:127.0.0.1")
    assert api._invalid_proxy_entries() == ["::ffff:0.0.0.0"]
    # The mapped form of a specific address is still fine, and
    # lands in the set as its plain form.
    assert api._trusted_proxies() == {"127.0.0.1"}
    assert "unspecified" in capsys.readouterr().err


def _request(host):
    return SimpleNamespace(
        client=SimpleNamespace(host=host),
        scope={"headers": []},
        url=SimpleNamespace(path="/ply/header"),
    )


async def _sentinel(request):
    return "served"


def test_mapped_and_plain_peer_share_one_rate_bucket(monkeypatch):
    monkeypatch.delenv("SPLAT2WORLD_API_TOKEN", raising=False)
    # And the trusted-proxies list: inherited from the session
    # environment, it would reroute this scenario through the
    # forwarded path (round 26 isolation tail).
    monkeypatch.delenv("SPLAT2WORLD_TRUSTED_PROXIES", raising=False)
    monkeypatch.setattr(api, "_API_RATE_MAX", 1)
    api._API_RATE_HITS.clear()
    try:
        first = asyncio.run(api._auth_and_rate_limit(
            _request("::ffff:127.0.0.1"), _sentinel))
        assert first == "served"
        second = asyncio.run(api._auth_and_rate_limit(
            _request("127.0.0.1"), _sentinel))
        # Same client, second form: the shared bucket is spent.
        assert getattr(second, "status_code", None) == 429
    finally:
        api._API_RATE_HITS.clear()


def test_startup_guidance_names_scope_ids(monkeypatch):
    monkeypatch.setenv("SPLAT2WORLD_TRUSTED_PROXIES", "fe80::1%eth0")
    try:
        api._validate_proxy_config()
    except RuntimeError as exc:
        assert "scope ids" in str(exc)
    else:
        raise AssertionError("a scoped entry must refuse startup")
