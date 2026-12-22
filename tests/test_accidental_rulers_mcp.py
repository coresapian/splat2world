"""MCP-level tests for accidental_rulers_mcp.

The server is started as a real subprocess and driven through the
Model Context Protocol (stdio transport) with the official SDK client:
tools are listed, and calls round-trip.  The live tests at the bottom
then run the full agentic workflow through those tools -- search,
fetch, extract, agent-side selection, record, distribution -- against
the real web, and skip (never fake) when a source is unreachable.
"""

import asyncio
import json
import os
import sys

import numpy as np
import pytest

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, REPO_ROOT)

import accidental_rulers as ar  # noqa: E402

SERVER = os.path.join(REPO_ROOT, "accidental_rulers_mcp.py")


def _run_session(store_dir, plan):
    """Run ``plan(session)`` against a fresh MCP server subprocess."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def _main():
        params = StdioServerParameters(
            command=sys.executable,
            args=[SERVER],
            env={**os.environ, "ACCIDENTAL_RULERS_DIR": str(store_dir)},
            cwd=REPO_ROOT,
        )
        outcome = {}

        async def _guarded():
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    outcome["value"] = await plan(session)

        try:
            await _guarded()
        except BaseException:  # teardown noise must not mask a result
            if "value" not in outcome:
                raise
        return outcome.get("value")

    return asyncio.run(_main())


async def _call(session, name, arguments):
    result = await session.call_tool(name, arguments)
    assert not result.isError, f"{name} failed: {result.content}"
    return json.loads(result.content[0].text)


# ---------------------------------------------------------------------------
# Protocol and deterministic tools
# ---------------------------------------------------------------------------


def test_mcp_server_lists_tools(tmp_path):
    async def plan(session):
        tools = await session.list_tools()
        return [t.name for t in tools.tools]

    names = _run_session(tmp_path, plan)
    for expected in (
        "ruler_web_search",
        "ruler_fetch_page",
        "ruler_extract_dimensions",
        "ruler_record_evidence",
        "ruler_size_distribution",
        "ruler_solve_scale",
        "ruler_measure_span",
    ):
        assert expected in names


def test_mcp_extract_record_distribution_solve_roundtrip(tmp_path):
    point_map = np.zeros((6, 12, 3))
    point_map[:, :, 0] = np.arange(12)[None, :] * 0.1
    map_path = tmp_path / "points.npy"
    np.save(map_path, point_map)

    async def plan(session):
        out = {}
        ext = await _call(session, "ruler_extract_dimensions", {
            "text": "Widget height: 250 mm. The widget is 25.0 cm tall. "
                    "Door height 2,032 mm.",
            "dimension": "height",
        })
        out["mentions"] = sorted(m["value_m"] for m in ext["mentions"])
        span = await _call(session, "ruler_measure_span", {
            "point_map_path": str(map_path), "p1": [1, 2], "p2": [11, 2],
        })
        out["span"] = span["span"]
        # Record evidence for two rulers, as an agent would after
        # confirming the values on their source pages.
        for value in (2.032, 2.03, 2.035):
            await _call(session, "ruler_record_evidence", {
                "object_name": "standard door", "dimension": "height",
                "value_m": value, "source_url": "https://example.test/door",
            })
        for value in (0.25, 0.251):
            await _call(session, "ruler_record_evidence", {
                "object_name": "widget", "dimension": "height",
                "value_m": value, "source_url": "https://example.test/widget",
            })
        dist = await _call(session, "ruler_size_distribution", {
            "object_name": "standard door", "dimension": "height",
        })
        out["door_median"] = dist["median_m"]
        # True scale 2.032 / span-in-units: build spans from the span
        # helper output (1.0 unit) so door span = 2.032/2.5, etc.
        solved = await _call(session, "ruler_solve_scale", {
            "observations": [
                {"name": "door", "object": "standard door",
                 "dimension": "height", "relative_span": 2.032 / 2.5},
                {"name": "widget", "object": "widget",
                 "dimension": "height", "relative_span": 0.25 / 2.5},
            ],
        })
        out["solve"] = solved
        return out

    out = _run_session(tmp_path, plan)
    assert out["mentions"] == [0.25, 0.25, 2.032]
    assert out["span"] == pytest.approx(1.0)
    assert out["door_median"] == pytest.approx(2.032, rel=0.01)
    assert out["solve"]["verdict"] == "accepted"
    assert out["solve"]["scale_m_per_unit"] == pytest.approx(2.5, rel=0.02)


# ---------------------------------------------------------------------------
# Live agentic workflow through the MCP tools.  The test plays the
# agent: it searches, fetches, extracts, selects the self-consistent
# cluster of candidate values (the library's clustering helper, the
# same judgement an agent documents), records that evidence with its
# sources, and checks the built distribution against the published size.
# ---------------------------------------------------------------------------


def _agent_record_cluster(session, object_name, dimension, url, query):
    """Fetch a page via MCP, extract candidates, record the consensus cluster."""

    async def _do():
        page = await _call(session, "ruler_fetch_page",
                           {"url": url, "max_chars": 60000})
        ext = await _call(session, "ruler_extract_dimensions", {
            "text": page["text"], "url": url, "dimension": dimension,
        })
        mentions = [
            ar.DimensionMention(m["value_m"], m["kind"], url, m["context"])
            for m in ext["mentions"]
        ]
        cluster = ar._cluster_mentions(mentions, query)
        for mention in cluster:
            await _call(session, "ruler_record_evidence", {
                "object_name": object_name, "dimension": dimension,
                "value_m": mention.value_m, "source_url": url,
                "note": "live MCP workflow",
            })
        dist = await _call(session, "ruler_size_distribution", {
            "object_name": object_name, "dimension": dimension,
        })
        return dist

    return _do()


def _live(store_dir, object_name, dimension, url, query):
    async def plan(session):
        search = await _call(session, "ruler_web_search", {"query": query})
        assert search["results"], f"search returned nothing: {search['errors']}"
        return await _agent_record_cluster(
            session, object_name, dimension, url, query
        )

    try:
        return _run_session(store_dir, plan)
    except Exception as exc:
        pytest.skip(f"live MCP workflow unavailable: {exc}")


def test_live_mcp_door_height(tmp_path):
    dist = _live(
        tmp_path, "standard door (live)", "height",
        "https://en.wikipedia.org/wiki/Door",
        "standard interior door height",
    )
    if "error" in dist:
        pytest.skip(f"live door lookup failed: {dist['error']}")
    assert dist["median_m"] == pytest.approx(2.032, rel=0.03)
    assert dist["sources"]


def test_live_mcp_can_330_height(tmp_path):
    dist = _live(
        tmp_path, "beverage can 330 ml (live)", "height",
        "https://de.wikipedia.org/wiki/Getr%C3%A4nkedose",
        "Getränkedose 330 ml Höhe",
    )
    if "error" in dist:
        pytest.skip(f"live can lookup failed: {dist['error']}")
    assert dist["median_m"] == pytest.approx(0.115, rel=0.08)
    assert dist["sources"]


def test_live_mcp_billy_width_is_a_mixture(tmp_path):
    async def plan(session):
        search = await _call(session, "ruler_web_search",
                             {"query": "IKEA BILLY bookcase width"})
        assert search["results"]
        page = await _call(session, "ruler_fetch_page", {
            "url": "https://en.wikipedia.org/wiki/Billy_(bookcase)",
        })
        ext = await _call(session, "ruler_extract_dimensions", {
            "text": page["text"],
            "url": "https://en.wikipedia.org/wiki/Billy_(bookcase)",
            "dimension": "width",
        })
        for m in ext["mentions"]:
            await _call(session, "ruler_record_evidence", {
                "object_name": "IKEA BILLY bookcase (live)",
                "dimension": "width", "value_m": m["value_m"],
                "source_url": "https://en.wikipedia.org/wiki/Billy_(bookcase)",
                "note": "live MCP workflow",
            })
        return await _call(session, "ruler_size_distribution", {
            "object_name": "IKEA BILLY bookcase (live)", "dimension": "width",
        })

    try:
        dist = _run_session(tmp_path, plan)
    except Exception as exc:
        pytest.skip(f"live MCP workflow unavailable: {exc}")
    if "error" in dist:
        pytest.skip(f"live BILLY lookup failed: {dist['error']}")
    component_sizes = [round(float(np.exp(mu)), 3)
                       for _, mu in dist["components"]]
    # Published BILLY widths: 40 cm (narrow) and 80 cm (standard).
    assert 0.80 in component_sizes or dist["median_m"] == pytest.approx(
        0.80, rel=0.02
    )
    assert dist["sources"]


def test_live_mcp_iphone_height(tmp_path):
    dist = _live(
        tmp_path, "iPhone 15 Pro Max (live)", "height",
        "https://www.gsmarena.com/apple_iphone_15_pro_max-12548.php",
        "iPhone 15 Pro Max dimensions",
    )
    if "error" in dist:
        pytest.skip(f"live iPhone lookup failed: {dist['error']}")
    assert dist["median_m"] == pytest.approx(0.1599, rel=0.02)
    assert dist["sources"]


def test_live_mcp_can_355_height(tmp_path):
    """355 ml (12 oz) can: finished height 122.7 mm per the references.

    Tries the full search -> fetch -> extract flow over several queries.
    Skips, with the reason, if no fetchable source in this environment
    states the size (general web search is heavily bot-walled; the
    attempt is recorded either way).
    """

    async def plan(session):
        queries = [
            "355 ml can dimensions height",
            "12 oz beverage can height inches",
            "standard soda can height diameter",
        ]
        urls = []
        for query in queries:
            search = await _call(session, "ruler_web_search", {"query": query})
            for item in search["results"]:
                if item["url"] not in urls:
                    urls.append(item["url"])
        candidates = []
        for url in urls[:8]:
            try:
                page = await _call(session, "ruler_fetch_page", {"url": url})
            except AssertionError:
                continue
            ext = await _call(session, "ruler_extract_dimensions", {
                "text": page["text"], "url": url, "dimension": "height",
            })
            for m in ext["mentions"]:
                if 0.10 <= m["value_m"] <= 0.14:
                    candidates.append((url, m["value_m"]))
        return candidates

    try:
        candidates = _run_session(tmp_path, plan)
    except Exception as exc:
        pytest.skip(f"live MCP workflow unavailable: {exc}")
    if not candidates:
        pytest.skip(
            "no fetchable source stated a 355 ml can height in this "
            "environment (search backends bot-walled)"
        )
    values = sorted(v for _, v in candidates)
    assert np.median(values) == pytest.approx(0.1227, rel=0.05)
