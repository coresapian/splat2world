"""Accidental rulers: metric scale for relative geometry from web-looked-up object sizes.

Implements the method published as MAGE (Metric Agentic Geometry Estimation
using Accidental Rulers, arXiv:2612.17342) as an original implementation.
The authors released no code; everything here is written from the paper.

Pipeline
--------
1. A scene has relative geometry (a point map / depth map / point cloud)
   that is accurate up to one unknown global scale ``s``.
2. Everyday objects in the scene -- "accidental rulers" -- have real
   physical sizes that can be found on the public web (manufacturer and
   retailer specification pages, standards summaries, encyclopaedia
   articles).  :func:`lookup_size` searches the free web (no API key, no
   paid service), fetches the top pages, extracts candidate dimensions
   with their source URLs, and builds a probability distribution over
   the object's true size in metres.
3. Each ruler's span measured in the relative geometry, combined with
   its looked-up size distribution, votes for the scene scale.  The
   votes are combined in log space (theta = log s) exactly as in the
   paper: the posterior is proportional to a prior times the product
   over rulers of q_i(theta + log y_i), where y_i is the relative span
   and q_i is the ruler's log-size distribution.  The reported scale is
   the maximum a posteriori (MAP) estimate.
4. The posterior standard deviation is the acceptance gate: if the
   rulers are too few, too uncertain, or disagree, the verdict is
   "rejected" and the scale is withheld as untrusted.  Rulers that
   disagree strongly with the consensus are flagged as outliers,
   excluded, and the solve is re-run.

Only the Python standard library and NumPy are used.  Web access uses
urllib against free public endpoints (Wikipedia / Wikidata search,
GSMArena, Bing RSS, DuckDuckGo HTML); every backend is best-effort and
its failures are recorded, never hidden.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import http.client
import concurrent.futures
import ssl
import ipaddress
import socket
from dataclasses import dataclass, field
from html import unescape as _html_unescape
from pathlib import Path

import numpy as np

__all__ = [
    "DimensionMention",
    "SizeDistribution",
    "LookupFailure",
    "extract_dimensions",
    "lookup_size",
    "web_search",
    "fetch_page",
    "record_evidence",
    "list_evidence",
    "distribution_from_evidence",
    "RulerObservation",
    "ScaleResult",
    "solve_scale",
    "propose_ruler_queries",
    "automatic_detection_status",
    "DetectionFailure",
    "detection_environment",
    "detection_check",
    "detect_rulers",
    "detect_outline",
    "box_spans_from_point_map",
    "auto_solve_rulers",
    "span_from_point_map",
    "span_from_depth",
    "rectangle_spans_from_point_map",
    "scale_ply",
    "load_ply_mesh",
    "read_colmap_cameras",
    "read_colmap_images",
    "render_mesh_point_map",
    "render_cloud_point_map",
    "load_ruler_spec",
    "run_scale_workflow",
    "format_scale_summary",
    "scale_main",
    "CATALOG",
    "main",
]

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
_HTTP_TIMEOUT = 20.0

# ---------------------------------------------------------------------------
# Dimension extraction from text
# ---------------------------------------------------------------------------

_UNIT_TO_METRES = {
    "mm": 0.001,
    "millimetre": 0.001,
    "millimetres": 0.001,
    "millimeter": 0.001,
    "millimeters": 0.001,
    "cm": 0.01,
    "centimetre": 0.01,
    "centimetres": 0.01,
    "centimeter": 0.01,
    "centimeters": 0.01,
    "m": 1.0,
    "metre": 1.0,
    "metres": 1.0,
    "meter": 1.0,
    "meters": 1.0,
    "in": 0.0254,
    "inch": 0.0254,
    "inches": 0.0254,
    "ft": 0.3048,
    "foot": 0.3048,
    "feet": 0.3048,
}

_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_UNIT = (
    r"millimetres|millimeters|millimetre|millimeter|mm|"
    r"centimetres|centimeters|centimetre|centimeter|cm|"
    r"inches|inch|in|metres|meters|metre|meter|m|feet|foot|ft|\"|''"
)

_KIND_KEYWORDS = {
    "height": ("height", "tall", "höhe", "hoehe", "h\xf6he", "high"),
    "width": ("width", "wide", "breite", "breit"),
    "diameter": ("diameter", "dia.", "dia ", "durchmesser", "⌀", "ø"),
    "depth": ("depth", "deep", "tiefe", "tief"),
    "length": ("length", "long", "länge", "laenge"),
    "thickness": ("thickness", "thick", "dicke", "stärke"),
}
_KIND_LABELS = {
    "h": "height",
    "w": "width",
    "d": "depth",
    "l": "length",
    "t": "thickness",
}


@dataclass
class DimensionMention:
    """One physical dimension found in a text, normalised to metres."""

    value_m: float
    kind: str | None  # height / width / diameter / depth / length / thickness / None
    source_url: str
    context: str


def _parse_number(text: str) -> float:
    return float(text.replace(",", ""))


def _fraction_value(whole: str | None, num: str, den: str) -> float:
    value = int(num) / int(den)
    if whole:
        value += int(whole)
    return value


def _kind_from_context(before: str, after: str = "") -> str | None:
    low = before.lower()
    # Explicit single-letter label immediately before the value, e.g. "H: 122 mm".
    m = re.search(r"\b([hwldt])\s*[:=]\s*$", low.strip())
    if m:
        return _KIND_LABELS[m.group(1)]
    # A value binds to the NEAREST label, on either side.  Looking only
    # backwards mislabels values whose label follows them: in "4.83 in
    # or 12.3 cm high, 2.13 in or 5.41 cm in diameter", the 5.41 cm is
    # the diameter, not the height -- "diameter" follows it 3 characters
    # away, while "high" precedes it much further back.
    best = None
    best_dist = None
    for kind, words in _KIND_KEYWORDS.items():
        for word in words:
            pos = low.rfind(word)
            if pos >= 0:
                dist = len(low) - (pos + len(word))
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best = kind
    low_after = after.lower()
    for kind, words in _KIND_KEYWORDS.items():
        for word in words:
            pos = low_after.find(word)
            if pos >= 0 and (best_dist is None or pos < best_dist):
                best_dist = pos
                best = kind
    return best


def _sane(value_m: float) -> bool:
    return 0.002 <= value_m <= 40.0


def extract_dimensions(text: str, source_url: str = "") -> list[DimensionMention]:
    """Extract every physical dimension mention from plain text.

    Handles millimetres, centimetres, metres, inches (including decimal,
    fractional and feet-and-inches forms), feet, thousands separators,
    dimension pairs ("813 x 2032 mm", read as width x height) and
    dimension triples ("159.9 x 76.7 x 8.3 mm", read as
    height x width x depth, the order used by specification tables).
    Each mention keeps a short context window so callers can audit it.
    """
    mentions: list[DimensionMention] = []

    def context_at(start: int, end: int) -> str:
        return re.sub(r"\s+", " ", text[max(0, start - 70):end + 30]).strip()

    def add(value_m: float, kind: str | None, start: int, end: int) -> None:
        if _sane(value_m):
            mentions.append(
                DimensionMention(value_m, kind, source_url, context_at(start, end))
            )

    # Dimension triples: A x B x C unit -> height x width x depth.
    triple_re = re.compile(
        rf"(?P<a>{_NUM})\s*(?:x|×|by)\s*(?P<b>{_NUM})\s*(?:x|×|by)\s*"
        rf"(?P<c>{_NUM})\s*(?P<u>{_UNIT})\b",
        re.IGNORECASE,
    )
    triple_spans = []
    for m in triple_re.finditer(text):
        unit = m.group("u").lower().strip('"')
        factor = _UNIT_TO_METRES.get(unit)
        if factor is None:
            continue
        kinds = ("height", "width", "depth")
        for key, kind in zip(("a", "b", "c"), kinds):
            add(_parse_number(m.group(key)) * factor, kind, m.start(), m.end())
        triple_spans.append((m.start(), m.end()))

    # Dimension pairs: A x B unit -> width x height (door / panel convention).
    pair_re = re.compile(
        rf"(?P<a>{_NUM})\s*(?:{_UNIT})?\s*(?:x|×)\s*(?P<b>{_NUM})\s*(?P<u>{_UNIT})\b",
        re.IGNORECASE,
    )
    for m in pair_re.finditer(text):
        if any(s <= m.start() < e for s, e in triple_spans):
            continue
        unit = m.group("u").lower().strip('"')
        factor = _UNIT_TO_METRES.get(unit)
        if factor is None:
            continue
        add(_parse_number(m.group("a")) * factor, "width", m.start(), m.end())
        add(_parse_number(m.group("b")) * factor, "height", m.start(), m.end())
        triple_spans.append((m.start(), m.end()))

    # Feet and inches: 6 ft 8 in / 6'8"
    ftin_re = re.compile(
        r"(?P<ft>\d+)\s*(?:ft|feet|foot|')\s*(?P<inch>\d+(?:\.\d+)?)\s*(?:in|inches|inch|\")",
        re.IGNORECASE,
    )
    for m in ftin_re.finditer(text):
        if any(s <= m.start() < e for s, e in triple_spans):
            continue
        value = int(m.group("ft")) * 0.3048 + float(m.group("inch")) * 0.0254
        add(value, _kind_from_context(text[max(0, m.start() - 70):m.start()],
                                      text[m.end():m.end() + 30]),
            m.start(), m.end())
        triple_spans.append((m.start(), m.end()))

    # Mixed fractions in inches: 31 1/2 in
    frac_re = re.compile(
        r"(?:(?P<whole>\d+)\s+)?(?P<num>\d+)\s*/\s*(?P<den>\d+)\s*(?:in|inches|inch|\")",
        re.IGNORECASE,
    )
    for m in frac_re.finditer(text):
        if any(s <= m.start() < e for s, e in triple_spans):
            continue
        value = _fraction_value(m.group("whole"), m.group("num"), m.group("den")) * 0.0254
        add(value, _kind_from_context(text[max(0, m.start() - 70):m.start()],
                                      text[m.end():m.end() + 30]),
            m.start(), m.end())
        triple_spans.append((m.start(), m.end()))

    # Plain number + unit.
    plain_re = re.compile(rf"(?P<n>{_NUM})\s*(?P<u>{_UNIT})\b", re.IGNORECASE)
    for m in plain_re.finditer(text):
        if any(s <= m.start() < e for s, e in triple_spans):
            continue
        unit = m.group("u").lower().strip('"')
        factor = _UNIT_TO_METRES.get(unit)
        if factor is None:
            continue
        # Guard against counts that merely end in a unit letter ("12 m" in
        # "12 men") -- the trailing \b plus unit list keeps this rare, and
        # clustering in the lookup stage rejects stray values.
        add(_parse_number(m.group("n")) * factor,
            _kind_from_context(text[max(0, m.start() - 70):m.start()],
                               text[m.end():m.end() + 30]),
            m.start(), m.end())
    return mentions


def html_to_text(page: str) -> str:
    """Reduce an HTML page to plain text suitable for extraction."""
    page = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", page)
    page = re.sub(r"(?i)<br\s*/?>", "\n", page)
    page = re.sub(r"(?i)</(p|div|li|tr|h\d|td|th)>", "\n", page)
    text = re.sub(r"<[^>]+>", " ", page)
    text = _html_unescape(text)
    return re.sub(r"[ \t]+", " ", text)


# ---------------------------------------------------------------------------
# Web lookup
# ---------------------------------------------------------------------------


class LookupFailure(Exception):
    """Raised when no trustworthy size can be retrieved for a ruler."""


@dataclass
class SizeDistribution:
    """A probability distribution over an object's true size, in metres.

    The distribution is over log(size): ``family`` is "student_t" (a
    narrow location-scale Student's t in log space, for objects with a
    known exact size; ``components`` then optionally holds a mixture of
    (weight, log-mean) pairs for products sold in a few discrete sizes)
    or "lognormal" (for population-distributed sizes).
    """

    query: str
    dimension: str
    median_m: float
    sigma_log: float
    family: str = "student_t"
    df: float = 4.0
    components: list[tuple[float, float]] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    n_mentions: int = 0
    confidence: str = "low"
    source_type: str = "web"  # "web" or "catalog_fallback"
    retrieved_at: float = 0.0
    # Pages/clusters the pooled builder dropped (irrelevant to the
    # query, or disagreeing with the consensus), with reasons.  Kept so
    # a pooled result stays auditable: what was NOT used, and why.
    excluded: list[dict] = field(default_factory=list)

    @property
    def log_median(self) -> float:
        return math.log(self.median_m)

    def logpdf(self, log_size):
        """Log density of the size distribution at ``exp(log_size)`` metres.

        Accepts a scalar or a NumPy array of log sizes.
        """
        if self.components:
            parts = np.stack([
                math.log(weight) + self._component_logpdf(log_size, mu)
                for weight, mu in self.components
            ])
            top = np.max(parts, axis=0)
            return top + np.log(np.sum(np.exp(parts - top), axis=0))
        return self._component_logpdf(log_size, self.log_median)

    def _component_logpdf(self, log_size, mu: float):
        z = (np.asarray(log_size, dtype=float) - mu) / self.sigma_log
        if self.family == "lognormal":
            return -0.5 * z * z - math.log(self.sigma_log)
        # Student's t in log space.
        df = self.df
        const = (
            math.lgamma((df + 1) / 2)
            - math.lgamma(df / 2)
            - 0.5 * math.log(df * math.pi)
            - math.log(self.sigma_log)
        )
        return const - ((df + 1) / 2) * np.log1p(z * z / df)

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "dimension": self.dimension,
            "median_m": self.median_m,
            "sigma_log": self.sigma_log,
            "family": self.family,
            "df": self.df,
            "components": [list(c) for c in self.components],
            "sources": self.sources,
            "n_mentions": self.n_mentions,
            "confidence": self.confidence,
            "source_type": self.source_type,
            "retrieved_at": self.retrieved_at,
            "excluded": self.excluded,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SizeDistribution":
        data = dict(data)
        data["components"] = [tuple(c) for c in data.get("components", [])]
        return cls(**data)


_MAX_FETCH_BYTES = 2 * 1024 * 1024
_MAX_REDIRECTS = 5


def _check_url_shape(url: str):
    """Scheme and host shape for a fetchable URL (no DNS here)."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"only http and https URLs may be fetched: {url!r}")
    host = parsed.hostname
    if not host:
        raise ValueError(f"URL has no host: {url!r}")
    if host == "localhost" or host.endswith(".local"):
        raise ValueError(f"local hosts may not be fetched: {host!r}")
    return parsed, host


def _call_with_deadline(fn, deadline, on_timeout=None):
    """Run one blocking phase under the fetch deadline.

    Some phases (name resolution, response headers) have no usable
    per-call timeout and a steady drip defeats the socket timeout,
    which resets on every received byte. The phase runs on a worker
    thread and the deadline is enforced on the wait; on timeout the
    optional cleanup (for example shutting the socket down, which
    ends the blocked phase) runs and TimeoutError is raised.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("fetch exceeded its total time budget")
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        return future.result(timeout=remaining)
    except concurrent.futures.TimeoutError:
        if on_timeout is not None:
            try:
                on_timeout()
            except Exception:
                pass
        raise TimeoutError("fetch exceeded its total time budget") from None
    finally:
        executor.shutdown(wait=False)


def _resolve_global_addresses(host: str, deadline: float | None = None) -> list:
    """Resolve a host once and keep only globally routable addresses.

    The allowlist is ``is_global``: private, loopback, link-local,
    multicast, reserved, unspecified and carrier-grade NAT addresses
    (100.64.0.0/10, which includes shared and tailnet-style ranges)
    are all rejected.
    """
    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        def _lookup():
            return socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
        try:
            if deadline is not None:
                infos = _call_with_deadline(_lookup, deadline)
            else:
                infos = _lookup()
        except TimeoutError:
            raise
        except OSError as exc:
            raise ValueError(f"cannot resolve host {host!r}") from exc
        addresses = []
        for info in infos:
            try:
                addr = ipaddress.ip_address(info[4][0])
            except ValueError:
                continue
            if addr not in addresses:
                addresses.append(addr)
    global_addresses = [a for a in addresses if a.is_global]
    if not global_addresses:
        raise ValueError(f"host {host!r} has no globally routable address")
    return global_addresses


def _validate_public_url(url: str) -> list:
    """Validate a fetch URL and return its pinned global addresses."""
    _, host = _check_url_shape(url)
    return _resolve_global_addresses(host)


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTP connection to one pre-validated address.

    The socket connects to the pinned address, never to a name, so
    the address that was checked is the address that is connected
    to (no DNS rebinding window). The peer address is verified
    against the pin after connecting.
    """

    def __init__(self, *args, pinned_ip=None, deadline=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._pinned_ip = pinned_ip
        self._deadline = deadline

    def _fail_if_past_deadline(self):
        # While create_connection runs, the connection object has no
        # socket yet, so the caller's deadline cleanup cannot reach
        # the in-progress connection; and a connection that lands
        # just after the deadline would otherwise proceed into the
        # next phase. The connect itself therefore checks the
        # deadline the moment it lands (and between later phases).
        if self._deadline is not None and time.monotonic() > self._deadline:
            if self.sock is not None:
                self.sock.close()
            raise TimeoutError("fetch exceeded its total time budget")

    def connect(self):
        self.sock = socket.create_connection(
            (self._pinned_ip, self.port), self.timeout, self.source_address)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if self.sock.getpeername()[0] != self._pinned_ip:
            self.sock.close()
            raise OSError("connected peer does not match the validated address")
        self._fail_if_past_deadline()
        if self._tunnel_host:
            self._tunnel()


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS variant: TLS uses the original host name for the
    server name indication and certificate check while the socket
    connects to the pinned address."""

    def __init__(self, *args, pinned_ip=None, deadline=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._pinned_ip = pinned_ip
        self._deadline = deadline

    def _fail_if_past_deadline(self):
        if self._deadline is not None and time.monotonic() > self._deadline:
            if self.sock is not None:
                self.sock.close()
            raise TimeoutError("fetch exceeded its total time budget")

    def connect(self):
        self.sock = socket.create_connection(
            (self._pinned_ip, self.port), self.timeout, self.source_address)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if self.sock.getpeername()[0] != self._pinned_ip:
            self.sock.close()
            raise OSError("connected peer does not match the validated address")
        self._fail_if_past_deadline()
        if self._tunnel_host:
            self._tunnel()
        context = self._context or ssl.create_default_context()
        # Assign the wrapped socket before the handshake starts.
        # wrap_socket with the handshake inline detaches the raw
        # socket's file descriptor first, so during a stalled
        # handshake self.sock still pointed at the detached raw
        # socket and the deadline cleanup's shutdown could not
        # reach the connection doing the handshake; the abandoned
        # worker held its thread and socket until the peer gave up.
        self.sock = context.wrap_socket(
            self.sock, server_hostname=self.host,
            do_handshake_on_connect=False)
        self._fail_if_past_deadline()
        self.sock.do_handshake()
        self._fail_if_past_deadline()


def _fetch_once(url: str, timeout: float, deadline: float | None = None) -> str:
    """One GET with redirect following, address pinning and a size cap.

    Every hop (the original URL and each redirect target) is shape
    checked, resolved once, filtered to global addresses, and
    connected to by pinned address. After each response arrives,
    the connected peer is checked against the pin again.
    """
    if deadline is None:
        deadline = time.monotonic() + timeout
    current = url
    for _ in range(_MAX_REDIRECTS + 1):
        if time.monotonic() > deadline:
            raise TimeoutError("fetch exceeded its total time budget")
        parsed, host = _check_url_shape(current)
        addresses = _resolve_global_addresses(host, deadline=deadline)
        pinned = str(addresses[0])
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        ua = USER_AGENT
        if "wikipedia.org" in current or "wikimedia.org" in current:
            ua = ("splat2world-accidental-rulers/0.1 "
                  "(research prototype; github.com/coresapian/splat2world)")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("fetch exceeded its total time budget")
        conn_cls = _PinnedHTTPSConnection if parsed.scheme == "https" else _PinnedHTTPConnection
        conn = conn_cls(host, port=port, timeout=min(timeout, remaining), pinned_ip=pinned, deadline=deadline)

        def _close_socket():
            if conn.sock is not None:
                try:
                    conn.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                conn.sock.close()

        try:
            # The request call performs the connection and, for
            # https, the TLS handshake before sending; neither has a
            # usable per-call timeout against a stalling peer, so
            # the whole phase runs under the deadline.
            _call_with_deadline(
                lambda: conn.request("GET", path, headers={
                    "User-Agent": ua,
                    "Accept-Language": "en-US,en;q=0.9,de;q=0.6",
                }),
                deadline, on_timeout=_close_socket)
            resp = _call_with_deadline(conn.getresponse, deadline, on_timeout=_close_socket)
            if conn.sock is not None and conn.sock.getpeername()[0] != pinned:
                raise OSError("response peer does not match the validated address")
            if resp.status in (301, 302, 303, 307, 308):
                location = resp.headers.get("Location")
                # The redirect body is never read: the connection is
                # closed in the finally block, so a redirect response
                # cannot drain an unbounded body through this read.
                if not location:
                    raise urllib.error.HTTPError(current, resp.status, "redirect without a location", resp.headers, None)
                current = urllib.parse.urljoin(current, location)
                continue
            if resp.status >= 400:
                raise urllib.error.HTTPError(current, resp.status, resp.reason, resp.headers, None)
            chunks = []
            total = 0
            # read1 returns after a single receive, so the deadline
            # is re-checked between receives: a slow-drip response
            # (a byte at a time, each within the socket timeout)
            # cannot hold the read open past the deadline the way a
            # fill-the-buffer read would.
            read_chunk = resp.read1 if hasattr(resp, "read1") else resp.read
            while True:
                if time.monotonic() > deadline:
                    raise TimeoutError("fetch exceeded its total time budget")
                if conn.sock is not None:
                    # Re-clamp per read: each receive window is the
                    # smaller of the caller's timeout and the time
                    # left in the budget, so a drip followed by a
                    # stall ends at the deadline, not a full socket
                    # timeout after the last byte.
                    conn.sock.settimeout(max(0.05, min(timeout, deadline - time.monotonic())))
                chunk = read_chunk(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > _MAX_FETCH_BYTES:
                    raise ValueError("response exceeds the fetch size limit")
                chunks.append(chunk)
            charset = resp.headers.get_content_charset() or "utf-8"
            return b"".join(chunks).decode(charset, errors="ignore")
        finally:
            conn.close()
    raise ValueError("too many redirects")


#: Total wall-clock budget for one _http_get call, across every
#: attempt and redirect: no fetch may run longer than this.
_TOTAL_FETCH_SECONDS = 90.0


def _http_get(url: str, timeout: float = _HTTP_TIMEOUT) -> str:
    _check_url_shape(url)
    deadline = time.monotonic() + _TOTAL_FETCH_SECONDS
    last_exc: Exception | None = None
    attempts = 1 if "duckduckgo.com" in url else 3
    for attempt in range(attempts):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("fetch exceeded its total time budget")
        try:
            return _fetch_once(url, min(timeout, remaining), deadline=deadline)
        except (ValueError, TimeoutError):
            raise
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code not in (429, 500, 502, 503, 504):
                raise
        except Exception as exc:  # transient network errors
            last_exc = exc
        if attempt < attempts - 1:
            # The backoff never sleeps past the budget: the last
            # attempt starts (and immediately fails its deadline
            # check) at the deadline instead of after it.
            time.sleep(min(1.5 * (attempt + 1), max(0.0, deadline - time.monotonic())))
    raise last_exc if last_exc else RuntimeError(f"fetch failed: {url}")


@dataclass
class _EvidencePage:
    url: str
    title: str
    text: str
    backend: str


def _backend_wikipedia(query: str) -> list[_EvidencePage]:
    pages: list[_EvidencePage] = []
    # More languages than iteration 1: the fetchable evidence for an
    # object often lives in another language's article (the 355 ml
    # can's 122.7 mm height is stated in the English "Drink can"
    # article and several other languages' can articles, while the
    # German article documents the 330 ml can).
    for lang in ("en", "de", "nl", "es", "it", "pt"):
        api = (
            f"https://{lang}.wikipedia.org/w/api.php?action=query&list=search"
            f"&srsearch={urllib.parse.quote_plus(query)}&srlimit=4&format=json"
        )
        try:
            data = json.loads(_http_get(api))
        except Exception:
            continue
        for hit in data.get("query", {}).get("search", [])[:2]:
            title = hit["title"]
            url = f"https://{lang}.wikipedia.org/wiki/" + urllib.parse.quote(
                title.replace(" ", "_")
            )
            try:
                text = html_to_text(_http_get(url))
            except Exception:
                continue
            pages.append(_EvidencePage(url, title, text, f"wikipedia-{lang}"))
    return pages


def _backend_gsmarena(query: str) -> list[_EvidencePage]:
    pages: list[_EvidencePage] = []
    search_url = (
        "https://www.gsmarena.com/results.php3?sName="
        + urllib.parse.quote_plus(query)
    )
    try:
        listing = _http_get(search_url)
    except Exception:
        return pages
    links = []
    for href in re.findall(r'href="([a-z0-9_]+-\d+\.php)"', listing):
        if href not in links:
            links.append(href)
    for href in links[:2]:
        url = "https://www.gsmarena.com/" + href
        try:
            text = html_to_text(_http_get(url))
        except Exception:
            continue
        pages.append(_EvidencePage(url, href, text, "gsmarena"))
    return pages


def _backend_bing_rss(query: str) -> list[_EvidencePage]:
    pages: list[_EvidencePage] = []
    url = (
        "https://www.bing.com/search?format=rss&mkt=en-US&q="
        + urllib.parse.quote_plus(query)
    )
    try:
        feed = _http_get(url)
    except Exception:
        return pages
    items = re.findall(
        r"<item><title>(.*?)</title><link>(.*?)</link><description>(.*?)</description>",
        feed,
        re.S,
    )
    fetched = 0
    for title, link, desc in items:
        link = _html_unescape(link.strip())
        title = _html_unescape(re.sub("<[^>]+>", "", title)).strip()
        desc = _html_unescape(re.sub("<[^>]+>", "", desc)).strip()
        # The snippet itself is evidence; record it even if the page fetch fails.
        pages.append(_EvidencePage(link, title, desc, "bing-rss-snippet"))
        if fetched < 3 and link.startswith("http") and "bing.com" not in link:
            try:
                text = html_to_text(_http_get(link))
                pages.append(_EvidencePage(link, title, text, "bing-rss"))
                fetched += 1
            except Exception:
                pass
    return pages


def _backend_duckduckgo(query: str) -> list[_EvidencePage]:
    pages: list[_EvidencePage] = []
    url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote_plus(query)
    try:
        listing = _http_get(url)
    except Exception:
        return pages
    if "anomaly" in listing.lower() or "result__a" not in listing:
        return pages
    results = re.findall(
        r'class="result__a" href="([^"]+)"[^>]*>(.*?)</a>', listing, re.S
    )
    for href, title in results[:4]:
        href = _html_unescape(href)
        parsed = urllib.parse.urlparse(href)
        qs = urllib.parse.parse_qs(parsed.query)
        if "uddg" in qs:
            href = qs["uddg"][0]
        title = _html_unescape(re.sub("<[^>]+>", "", title)).strip()
        try:
            text = html_to_text(_http_get(href))
        except Exception:
            continue
        pages.append(_EvidencePage(href, title, text, "duckduckgo"))
    return pages


_BACKENDS = (_backend_wikipedia, _backend_gsmarena, _backend_bing_rss,
             _backend_duckduckgo)


# ---------------------------------------------------------------------------
# Specification-page tier (iteration 3)
#
# The primary backends above lean on encyclopaedia and phone-spec
# pages, which are fetchable from most networks but often leave a
# pooled distribution resting on a SINGLE supported source page
# (iteration 2 measured exactly that for both the standard door and
# the 355 ml can: accurate medians, one source, "low" confidence).
# Independent corroboration lives on dimension-reference, standards,
# manufacturer and retailer specification pages.  Those pages are
# discovered, not hardcoded, through three routes:
#
# 1. Marginalia (search.marginalia.nu), an independent small-web
#    index that -- unlike the large engines -- answers from this
#    network and indexes exactly the niche dimension-reference sites
#    this tier wants.  It throttles bursts with a "wait a moment"
#    page, which is detected and treated as no results.
# 2. Bing RSS and DuckDuckGo HTML result links for specification-
#    oriented variants of the caller's query.  (Surveyed in
#    iteration 3 and kept for what they are worth: from this network
#    Bing RSS matches little more than the query's first token and
#    DuckDuckGo times out, but both routes are cheap and other
#    networks may answer them properly.)
# 3. Link following: external links out of the pages the primary
#    backends already fetched (encyclopaedia articles link to
#    industry and standards pages -- the drink-can article, for
#    example, links to a can-maker dimension reference).
#
# The large general engines were all surveyed from this network in
# iteration 3 and are unusable here: Google returns no extractable
# result links, Brave answers 429, Ecosia and Entireweb and
# InfoSpace answer 403, Yahoo answers 500, DDG times out, SearXNG
# public instances refuse or throttle, and metasearch front ends
# (Dogpile, 4get, Swisscows, dimensions.com) return script shells
# with no server-rendered results.  Result links that look like
# dimension / size / specification pages are ranked first and the
# top pages are fetched as ordinary evidence pages, with their real
# page titles captured for the relevance filter.  Nothing about
# this tier is specific to one object: the same mechanism finds can
# dimension charts, door size guides and switch plate references.
# The relevance filter in distribution_from_pages applies to these
# pages exactly as to any other page, so a spec page about the
# wrong object is excluded, not pooled.
# ---------------------------------------------------------------------------

_SPEC_QUERY_SUFFIXES = ("dimensions", "size chart", "specifications",
                        "size guide")
_SPEC_LINK_HINTS = ("dimension", "size", "spec", "chart", "guide",
                    "measurement", "dimension")
_SPEC_SKIP_DOMAINS = (
    "wikipedia.org", "wikimedia.org", "gsmarena.com", "bing.com",
    "duckduckgo.com", "microsoft.com", "google.com", "youtube.com",
    "facebook.com", "instagram.com", "pinterest.com", "amazon.",
    "ebay.", "reddit.com", "marginalia.nu", "search.marginalia.nu",
)


def _spec_candidate_links(
    query: str, seed_pages: list[_EvidencePage] | None = None
) -> list[tuple[str, str]]:
    """Discover candidate specification pages for a query.

    Runs the caller's query and specification-oriented variants of it
    through the search routes that return result links (Marginalia,
    Bing RSS, DuckDuckGo HTML), follows external links out of the
    seed pages the primary backends already fetched, and returns
    (url, title) pairs ranked by how strongly the URL or title
    signals a dimension / specification page.  Search-engine and
    encyclopaedia domains are skipped: the primary backends already
    cover those.
    """
    seen: set[str] = set()
    links: list[tuple[str, str]] = []

    def add(link: str, title: str) -> None:
        link = link.strip()
        if not link:
            return
        if "web.archive.org/web/*/" in link:
            return  # wildcard index page, not a snapshot
        link = _canonical_url(link)
        if link not in seen:
            seen.add(link)
            links.append((link, title))

    # Route 1: Marginalia, base query only (it throttles bursts).
    marg_url = ("https://search.marginalia.nu/search?query="
                + urllib.parse.quote_plus(query))
    try:
        marg = _http_get(marg_url)
    except Exception:
        marg = ""
    if marg and "wait a moment" not in marg.lower():
        for href in re.findall(r'href="(https?://[^"]+)"', marg):
            add(_html_unescape(href), "")
    marg_count = len(links)

    # Route 3 (cheap to collect early): external links out of the
    # seed pages, kept only when the URL itself signals relevance --
    # a query token or a specification hint in the path.
    head = _query_head_tokens(query)
    for page in (seed_pages or [])[:3]:
        if "wikipedia.org" not in page.url and "wikimedia.org" not in page.url:
            continue
        # Seed pages carry extracted text, not markup; their outgoing
        # links were not retained, so this route uses the raw article
        # HTML fetched once here.
        try:
            raw = _http_get(page.url)
        except Exception:
            continue
        for href in re.findall(r'href="(https?://[^"]+)"', raw):
            href = _html_unescape(href)
            path = urllib.parse.urlparse(href).path.lower()
            tokens = set(re.findall(r"[a-zäöüß]{3,}|\d+", path))
            if (head & tokens) or any(h in path for h in _SPEC_LINK_HINTS):
                add(href, "")

    queries = [query] + [f"{query} {suffix}"
                         for suffix in _SPEC_QUERY_SUFFIXES]
    for variant in queries:
        rss_url = (
            "https://www.bing.com/search?format=rss&mkt=en-US&q="
            + urllib.parse.quote_plus(variant)
        )
        try:
            feed = _http_get(rss_url)
        except Exception:
            feed = ""
        items = re.findall(
            r"<item><title>(.*?)</title><link>(.*?)</link>"
            r"<description>(.*?)</description>",
            feed,
            re.S,
        )
        for title, link, _desc in items:
            link = _html_unescape(link.strip())
            title = _html_unescape(re.sub("<[^>]+>", "", title)).strip()
            add(link, title)
        if variant != query:
            continue  # DuckDuckGo is slow to fail; one attempt route-wide
        ddg_url = ("https://html.duckduckgo.com/html/?q="
                   + urllib.parse.quote_plus(variant))
        try:
            listing = _http_get(ddg_url)
        except Exception:
            continue
        if "anomaly" in listing.lower() or "result__a" not in listing:
            continue
        for href, title in re.findall(
            r'class="result__a" href="([^"]+)"[^>]*>(.*?)</a>',
            listing, re.S,
        ):
            href = _html_unescape(href)
            parsed = urllib.parse.urlparse(href)
            qs = urllib.parse.parse_qs(parsed.query)
            if "uddg" in qs:
                href = qs["uddg"][0]
            title = _html_unescape(re.sub("<[^>]+>", "", title)).strip()
            add(href, title)

    def usable(link: str) -> bool:
        if not link.startswith("http") or link.lower().endswith(".pdf"):
            return False
        host = urllib.parse.urlparse(link).netloc.lower()
        return not any(skip in host for skip in _SPEC_SKIP_DOMAINS)

    def rank(item: tuple[str, str]) -> int:
        link, title = item
        hay = (link + " " + title).lower()
        hints = sum(1 for hint in _SPEC_LINK_HINTS if hint in hay)
        head_hits = len(_query_head_tokens(query) & set(
            re.findall(r"[a-zäöüß]{3,}|\d+", hay)))
        return -(3 * head_hits + hints)

    # The sort is stable, so collection order (Marginalia, seed-page
    # links, then the search routes) breaks ties between equally
    # relevant candidates.
    return sorted(
        (item for item in links if usable(item[0])), key=rank
    )


def _backend_spec_pages(
    query: str, seed_pages: list[_EvidencePage] | None = None
) -> list[_EvidencePage]:
    """Fetch the top discovered specification pages for a query."""
    pages: list[_EvidencePage] = []
    for link, title in _spec_candidate_links(query, seed_pages)[:20]:
        if len(pages) >= 8:
            break
        backend = "spec-search"
        try:
            raw = _http_get(link)
        except Exception:
            # Dead or moved specification pages are common (the
            # drink-can article's own industry dimension reference
            # answers 404 today).  Fall back to the closest Wayback
            # snapshot; the evidence keeps the ORIGINAL url, because
            # the archive copy is the same source, not a new one.
            try:
                avail = json.loads(_http_get(
                    "https://archive.org/wayback/available?url="
                    + urllib.parse.quote(link, safe=""),
                    timeout=20,
                ))
                snapshot = (
                    avail.get("archived_snapshots", {})
                    .get("closest", {})
                    .get("url")
                )
                if not snapshot:
                    continue
                raw = _http_get(snapshot)
                backend = "spec-search-archive"
            except Exception:
                continue
        text = html_to_text(raw)
        if len(text) < 400:
            continue
        if not extract_dimensions(text, link):
            # No dimension of any kind on the page: it cannot
            # corroborate anything, and keeping it would spend the
            # page budget on noise the discovery routes return a lot
            # of (forums, news, product marketing).
            continue
        if not title:
            match = re.search(r"<title[^>]*>(.*?)</title>", raw, re.S | re.I)
            if match:
                title = _html_unescape(
                    re.sub("<[^>]+>", "", match.group(1))
                ).strip()
        pages.append(_EvidencePage(link, title, text, backend))
    return pages


def _canonical_url(url: str) -> str:
    """Canonical form of a URL for source counting.

    A Wayback Machine copy of a page is the same source as the
    original page, not an independent corroboration: unwrap
    web.archive.org snapshot URLs to the archived original.
    """
    match = re.match(
        r"https?://web\.archive\.org/web/\d+[a-z_\-]*/(https?://.+)$",
        url,
    )
    if match:
        return match.group(1)
    return url


def _cluster_mentions(
    mentions: list[DimensionMention], query: str, strict: bool = True
) -> list[DimensionMention]:
    """Pick the self-consistent cluster of mentions for this query.

    Mentions whose context names a distinguishing number from the query
    (for example the "330" in "330 ml can") are preferred, because spec
    pages list sibling sizes side by side.  Values are then grouped in
    log space (5 percent chain tolerance) and the largest group wins.
    A rival group at least half its size and more than 10 percent away
    means the sources contradict each other.
    """
    numbers = [t for t in re.findall(r"\d+(?:\.\d+)?", query)]
    if numbers:
        tagged = [
            m for m in mentions
            if any(n in m.context for n in numbers)
        ]
        if tagged:
            mentions = tagged
    if not mentions:
        return []
    # Anchored grouping: a value joins the group only if it is within
    # 5 percent of the group's FIRST (smallest) value.  Chain grouping
    # (each value within 5 percent of its neighbour) lets a group drift
    # -- 1.981, 2.000, 2.032, 2.045 m chain into one "cluster" whose
    # median can sit at an end value no source actually states as the
    # standard size.
    ordered = sorted(mentions, key=lambda m: m.value_m)
    groups: list[list[DimensionMention]] = [[ordered[0]]]
    for mention in ordered[1:]:
        if math.log(mention.value_m / groups[-1][0].value_m) <= math.log(1.05):
            groups[-1].append(mention)
        else:
            groups.append([mention])
    groups.sort(key=len, reverse=True)
    best = groups[0]
    if strict and len(groups) > 1:
        rival = groups[1]
        ratio = max(rival[0].value_m, best[0].value_m) / min(
            rival[0].value_m, best[0].value_m
        )
        if (
            len(best) >= 2
            and len(rival) >= 2
            and len(rival) >= 0.5 * len(best)
            and ratio > 1.10
        ):
            raise LookupFailure(
                "contradictory sizes across sources: "
                f"{best[0].value_m:.4g} m ({len(best)} mentions) vs "
                f"{rival[0].value_m:.4g} m ({len(rival)} mentions)"
            )
    return best


_QUERY_STOPWORDS = {
    "dimension", "dimensions", "size", "sizes", "the", "and", "for",
    "with", "standard",  # "standard" appears on nearly every sizes page
}
_KIND_WORDS = {w for words in _KIND_KEYWORDS.values() for w in words} | set(
    _KIND_KEYWORDS
)


def _query_head_tokens(query: str) -> set[str]:
    """The query's object-identifying tokens (dimension words removed)."""
    return {
        t
        for t in re.findall(r"[a-zäöüß]{3,}|\d+", query.lower())
        if t not in _QUERY_STOPWORDS and t not in _KIND_WORDS
    }


def _page_support(
    query: str, page: _EvidencePage, cluster: list[DimensionMention]
) -> int:
    """How strongly a page supports the queried object, as a score.

    Iteration 1 defect: the pooled builder merged any page cluster
    that merely AGREED numerically with the primary cluster, so an
    agreeing-but-irrelevant page (a vehicle page whose standing
    height happens to sit near a door's height) contaminated the door
    distribution and shifted its median.  Agreement is not relevance.
    Support is therefore scored from evidence that the page is about
    the queried object at all: query head tokens in the URL path
    (weight 3), in the page title (weight 2), and in the contexts of
    the cluster's own mentions (weight 1).
    """
    head = _query_head_tokens(query)
    if not head:
        return 3  # nothing to judge relevance against; do not filter
    url_path = urllib.parse.urlparse(page.url).path.lower()
    url_tokens = set(re.findall(r"[a-zäöüß]{3,}|\d+", url_path.replace("-", " ").replace("_", " ")))
    title_tokens = set(re.findall(r"[a-zäöüß]{3,}|\d+", page.title.lower()))
    context_tokens: set[str] = set()
    for mention in cluster:
        context_tokens |= set(
            re.findall(r"[a-zäöüß]{3,}|\d+", mention.context.lower())
        )
    return (
        3 * len(head & url_tokens)
        + 2 * len(head & title_tokens)
        + 1 * len(head & context_tokens)
    )


def distribution_from_pages(
    query: str,
    dimension: str,
    pages: list[_EvidencePage],
) -> SizeDistribution:
    """Build a size distribution from fetched evidence pages.

    Clustering is page-first: a single page that lists many models or
    variants must not outvote the object's own specification page.
    Each page's self-consistent cluster is then judged for RELEVANCE
    to the query (see :func:`_page_support`): clusters from pages that
    do not support the queried object are excluded and recorded in
    the result's ``excluded`` list, however well they agree numerically
    with the consensus.  The primary cluster is the best-supported one,
    corroborated by other supported clusters within 5 percent;
    supported clusters further away are excluded as disagreements
    (or, if one out-scores the primary while disagreeing by more than
    25 percent, reported as a contradiction).
    """
    seen_canonical: set[str] = set()
    unique_pages: list[_EvidencePage] = []
    for page in pages:
        canonical = _canonical_url(page.url)
        if canonical in seen_canonical:
            continue  # an archive copy of an already-counted source
        seen_canonical.add(canonical)
        unique_pages.append(page)
    pages = unique_pages

    per_page: list[tuple[_EvidencePage, list[DimensionMention]]] = []
    for page in pages:
        page_mentions = [
            m for m in extract_dimensions(page.text, page.url)
            if dimension is None or m.kind == dimension
        ]
        if page_mentions:
            cluster = _cluster_mentions(page_mentions, query, strict=False)
            if cluster:
                per_page.append((page, cluster))
    if not per_page:
        raise LookupFailure(
            f"no {dimension or 'any'} dimension found in "
            f"{len(pages)} fetched pages for query {query!r}"
        )

    excluded: list[dict] = []
    scored = [
        (page, cluster, _page_support(query, page, cluster))
        for page, cluster in per_page
    ]
    supported = [entry for entry in scored if entry[2] >= 3]
    if supported:
        for page, cluster, support in scored:
            if support < 3:
                excluded.append({
                    "url": page.url,
                    "median_m": float(np.median([m.value_m for m in cluster])),
                    "support": support,
                    "reason": "page does not support the queried object "
                              "(query terms absent from its URL, title and "
                              "mention contexts)",
                })
    else:
        # Nothing reaches the support bar: keep only the best-supported
        # cluster rather than pooling unsupported pages together.
        scored.sort(key=lambda entry: entry[2], reverse=True)
        supported = scored[:1]
        for page, cluster, support in scored[1:]:
            excluded.append({
                "url": page.url,
                "median_m": float(np.median([m.value_m for m in cluster])),
                "support": support,
                "reason": "below the relevance bar; only the best-supported "
                          "page was used",
            })

    def median_of(cluster: list[DimensionMention]) -> float:
        return float(np.median([m.value_m for m in cluster]))

    def score(entry) -> float:
        page, cluster, support = entry
        median = median_of(cluster)
        corroborators = sum(
            1
            for other_page, other_cluster, _ in supported
            if other_page is not page
            and max(median, median_of(other_cluster))
            / min(median, median_of(other_cluster)) <= 1.05
        )
        distinct = len({round(math.log(m.value_m) / 0.01) for m in cluster})
        return support + 2 * corroborators + min(distinct, 3)

    supported.sort(key=score, reverse=True)
    primary_page, primary_cluster, primary_support = supported[0]
    primary_median = median_of(primary_cluster)
    primary_score = score(supported[0])
    cluster = list(primary_cluster)
    for page, other, support in supported[1:]:
        other_median = median_of(other)
        ratio = max(other_median, primary_median) / min(
            other_median, primary_median
        )
        if ratio <= 1.05:
            cluster.extend(other)
        elif ratio > 1.25 and score((page, other, support)) > primary_score:
            raise LookupFailure(
                "contradictory sizes across sources: "
                f"{primary_median:.4g} m ({len(primary_cluster)} mentions) vs "
                f"{other_median:.4g} m ({len(other)} mentions)"
            )
        else:
            excluded.append({
                "url": page.url,
                "median_m": other_median,
                "support": support,
                "reason": "supported page whose size disagrees with the "
                          "consensus cluster by more than 5 percent",
            })
    values = np.array([m.value_m for m in cluster], dtype=float)
    median = float(np.median(values))
    log_values = np.log(values)
    spread = float(np.std(log_values)) if len(values) > 1 else 0.0
    sources = []
    seen = set()
    for mention in cluster:
        canonical = _canonical_url(mention.source_url)
        if canonical not in seen:
            seen.add(canonical)
            per_source = [
                m.value_m for m in cluster
                if _canonical_url(m.source_url) == canonical
            ]
            sources.append({
                "url": canonical,
                "values_m": sorted(set(round(v, 5) for v in per_source)),
            })
    n_sources = len(sources)
    if n_sources >= 3:
        floor, confidence = 0.010, "high"
    elif n_sources == 2:
        floor, confidence = 0.020, "medium"
    else:
        floor, confidence = 0.035, "low"
    sigma = max(spread, floor)
    family = "lognormal" if sigma > 0.08 else "student_t"
    return SizeDistribution(
        query=query,
        dimension=dimension or "any",
        median_m=median,
        sigma_log=sigma,
        family=family,
        sources=sources,
        n_mentions=len(cluster),
        confidence=confidence,
        retrieved_at=time.time(),
        excluded=excluded,
    )


# Small built-in fallback catalog of extremely standard sizes.  Used ONLY
# when the web lookup fails and the caller explicitly allows the fallback;
# every entry carries its source and is flagged in reports.
CATALOG: dict[tuple[str, str], dict] = {
    ("door height", "height"): {
        "median_m": 2.032,
        "sigma_log": 0.012,
        "source": "https://en.wikipedia.org/wiki/Door",
    },
    ("interior door height", "height"): {
        "median_m": 2.032,
        "sigma_log": 0.012,
        "source": "https://en.wikipedia.org/wiki/Door",
    },
    ("door width", "width"): {
        "median_m": 0.813,
        "sigma_log": 0.015,
        "source": "https://en.wikipedia.org/wiki/Door",
    },
}


def _catalog_fallback(query: str, dimension: str) -> SizeDistribution | None:
    low = query.lower()
    for (key, dim), entry in CATALOG.items():
        if dim == dimension and key in low:
            return SizeDistribution(
                query=query,
                dimension=dimension,
                median_m=entry["median_m"],
                sigma_log=entry["sigma_log"],
                family="student_t",
                sources=[{"url": entry["source"], "values_m": [entry["median_m"]]}],
                n_mentions=1,
                confidence="low",
                source_type="catalog_fallback",
                retrieved_at=time.time(),
            )
    return None


def _cache_path(cache_dir: str) -> str:
    return os.path.join(cache_dir, "ruler_cache.json")


def _load_cache(cache_dir: str) -> dict:
    path = _cache_path(cache_dir)
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def _save_cache(cache_dir: str, cache: dict) -> None:
    os.makedirs(cache_dir, exist_ok=True)
    path = _cache_path(cache_dir)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(cache, fh, indent=1)
    os.replace(tmp, path)


def default_cache_dir() -> str:
    return os.path.join(
        os.path.expanduser("~"), ".cache", "splat2world", "accidental_rulers"
    )


def lookup_size(
    query: str,
    dimension: str = "height",
    *,
    cache_dir: str | None = None,
    offline: bool = False,
    refresh: bool = False,
    allow_catalog: bool = False,
    backends=None,
) -> SizeDistribution:
    """Look up the real-world size distribution of an object on the web.

    Results are cached on disk under ``cache_dir`` keyed by query and
    dimension.  ``offline=True`` serves only the cache and raises
    :class:`LookupFailure` on a miss.  ``refresh=True`` ignores the
    cached entry.  ``allow_catalog=True`` permits the small built-in
    fallback catalog when the web lookup fails; the result is then
    flagged ``source_type="catalog_fallback"``.
    """
    cache_dir = cache_dir or default_cache_dir()
    key = f"{query.strip().lower()}|{dimension}"
    cache = _load_cache(cache_dir)
    if not refresh and key in cache:
        return SizeDistribution.from_dict(cache[key])
    if offline:
        raise LookupFailure(
            f"offline mode: no cached size for query {query!r} ({dimension})"
        )
    pages: list[_EvidencePage] = []
    errors = []
    for backend in (backends or _BACKENDS):
        try:
            pages.extend(backend(query))
        except Exception as exc:  # backends are best-effort by design
            errors.append(f"{backend.__name__}: {exc}")
    dist: SizeDistribution | None = None
    failure: LookupFailure | None = None
    try:
        dist = distribution_from_pages(query, dimension, pages)
    except LookupFailure as exc:
        failure = exc
    if backends is None and (dist is None or len(dist.sources) < 2):
        # Thin evidence: consult the specification-page tier for
        # independent corroboration before settling.  The richer
        # distribution wins only if it rests on more supported
        # sources; a failed or thinner rebuild changes nothing.
        try:
            spec_pages = _backend_spec_pages(query, seed_pages=pages)
        except Exception as exc:
            errors.append(f"_backend_spec_pages: {exc}")
            spec_pages = []
        if spec_pages:
            try:
                richer = distribution_from_pages(
                    query, dimension, pages + spec_pages
                )
            except LookupFailure:
                richer = None
            if richer is not None and (
                dist is None or len(richer.sources) > len(dist.sources)
            ):
                dist = richer
                failure = None
    if dist is None:
        assert failure is not None
        if allow_catalog:
            fallback = _catalog_fallback(query, dimension)
            if fallback is not None:
                cache[key] = fallback.to_dict()
                _save_cache(cache_dir, cache)
                return fallback
        detail = f" ({'; '.join(errors)})" if errors else ""
        raise LookupFailure(f"{failure}{detail}") from failure
    cache[key] = dist.to_dict()
    _save_cache(cache_dir, cache)
    return dist


# ---------------------------------------------------------------------------
# Scale solver
# ---------------------------------------------------------------------------


@dataclass
class RulerObservation:
    """One ruler measured in a scene's relative geometry.

    ``relative_span`` is the ruler's measured size in the reconstruction's
    arbitrary units.  ``size`` is the looked-up real-world distribution;
    alternatively ``known_size_m`` (with ``known_sigma_log`` and
    ``known_source``) supplies a size directly, bypassing the web lookup
    -- the documented route for offline scenes and for solver tests.
    """

    name: str
    query: str = ""
    dimension: str = "height"
    relative_span: float = 0.0
    span_rel_uncertainty: float = 0.0
    size: SizeDistribution | None = None
    known_size_m: float | None = None
    known_sigma_log: float = 0.01
    known_source: str = ""

    def effective_size(self) -> SizeDistribution:
        if self.size is not None:
            return self.size
        if self.known_size_m:
            return SizeDistribution(
                query=self.query or self.name,
                dimension=self.dimension,
                median_m=float(self.known_size_m),
                sigma_log=float(self.known_sigma_log),
                family="student_t",
                sources=[{"url": self.known_source,
                          "values_m": [float(self.known_size_m)]}],
                n_mentions=1,
                confidence="high",
                source_type="supplied",
            )
        raise ValueError(
            f"ruler {self.name!r} has neither a looked-up size nor a known size"
        )

    def effective_sigma(self, size: SizeDistribution) -> float:
        return math.hypot(size.sigma_log, max(self.span_rel_uncertainty, 0.0))


@dataclass
class ScaleResult:
    accepted: bool
    scale_m_per_unit: float | None
    log_scale: float | None
    posterior_std_log: float | None
    used: list[dict] = field(default_factory=list)
    rejected_rulers: list[dict] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    leave_one_out: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "accepted": self.accepted,
            "scale_m_per_unit": self.scale_m_per_unit,
            "scale_rel_std": (
                math.expm1(self.posterior_std_log)
                if self.posterior_std_log is not None
                else None
            ),
            "posterior_std_log": self.posterior_std_log,
            "rulers_used": self.used,
            "rulers_rejected": self.rejected_rulers,
            "leave_one_out": self.leave_one_out,
            "reasons": self.reasons,
        }


def _posterior(active: list[tuple[RulerObservation, SizeDistribution]]):
    """Grid evaluation of the log-space posterior over theta = log s."""
    centres = []
    for obs, size in active:
        centres.append(size.log_median - math.log(obs.relative_span))
    lo = min(centres) - 1.5
    hi = max(centres) + 1.5
    grid = np.linspace(lo, hi, 20001)
    logpost = np.zeros_like(grid)
    for obs, size in active:
        sigma = obs.effective_sigma(size)
        # Evaluate the ruler's size density at the size implied by theta,
        # with the measurement uncertainty folded into the width.
        implied = grid + math.log(obs.relative_span)
        sub = SizeDistribution(
            query=size.query, dimension=size.dimension,
            median_m=size.median_m, sigma_log=sigma,
            family=size.family, df=size.df,
            components=list(size.components),
        )
        logpost = logpost + np.asarray(sub.logpdf(implied), dtype=float)
    logpost -= logpost.max()
    post = np.exp(logpost)
    total = np.trapezoid(post, grid)
    post /= total
    mean = float(np.trapezoid(grid * post, grid))
    var = float(np.trapezoid((grid - mean) ** 2 * post, grid))
    map_theta = float(grid[int(np.argmax(post))])
    return map_theta, math.sqrt(max(var, 0.0))


def solve_scale(
    observations: list[RulerObservation],
    *,
    accept_std_log: float = 0.05,
    outlier_z: float = 3.0,
    min_rulers: int = 2,
) -> ScaleResult:
    """Solve for the metric scale of a scene from ruler observations.

    Returns a :class:`ScaleResult`.  The scale is only ``accepted`` when
    at least ``min_rulers`` rulers survive outlier rejection and the
    posterior standard deviation in log space is at most
    ``accept_std_log`` (0.05 is about 5 percent scale uncertainty).
    """
    reasons: list[str] = []
    rejected: list[dict] = []
    active: list[tuple[RulerObservation, SizeDistribution]] = []
    for obs in observations:
        if obs.relative_span <= 0:
            rejected.append({"name": obs.name, "reason": "non-positive relative span"})
            continue
        try:
            size = obs.effective_size()
        except ValueError as exc:
            rejected.append({"name": obs.name, "reason": str(exc)})
            continue
        active.append((obs, size))

    if len(active) < min_rulers:
        reasons.append(
            f"only {len(active)} usable ruler(s); need at least {min_rulers}"
        )
        return ScaleResult(False, None, None, None, [], rejected, reasons)

    while True:
        map_theta, std_log = _posterior(active)
        worst = None
        worst_z = 0.0
        rows = []
        for obs, size in active:
            implied_log = map_theta + math.log(obs.relative_span)
            z = (implied_log - size.log_median) / obs.effective_sigma(size)
            rows.append((obs, size, z))
            if abs(z) > worst_z:
                worst_z = abs(z)
                worst = (obs, size, z)
        if worst is not None and worst_z > outlier_z and len(active) > min_rulers:
            obs, size, z = worst
            rejected.append({
                "name": obs.name,
                "reason": f"outlier: residual {z:+.2f} sigma from consensus",
                "implied_size_m": math.exp(map_theta + math.log(obs.relative_span)),
                "looked_up_size_m": size.median_m,
            })
            active = [(o, s) for o, s in active if o is not obs]
            continue
        break

    used = []
    unresolved_outlier = False
    for obs, size, z in rows:
        if abs(z) > outlier_z:
            unresolved_outlier = True
        used.append({
            "name": obs.name,
            "query": obs.query,
            "dimension": obs.dimension,
            "relative_span": obs.relative_span,
            "size_median_m": size.median_m,
            "size_sigma_log": size.sigma_log,
            "size_family": size.family,
            "size_confidence": size.confidence,
            "size_source_type": size.source_type,
            "sources": size.sources,
            "residual_sigma": z,
            "implied_scale": math.exp(size.log_median) / obs.relative_span,
        })

    accepted = True
    if unresolved_outlier:
        accepted = False
        reasons.append(
            "a ruler still disagrees with the consensus beyond "
            f"{outlier_z} sigma and cannot be dropped without falling "
            f"below the minimum of {min_rulers} rulers"
        )
    if std_log > accept_std_log:
        accepted = False
        reasons.append(
            f"posterior scale uncertainty {std_log:.3f} in log space "
            f"exceeds the acceptance threshold {accept_std_log:.3f}"
        )
    if accepted:
        reasons.append(
            f"{len(used)} rulers agree; posterior scale uncertainty "
            f"{std_log:.3f} in log space is within the "
            f"{accept_std_log:.3f} threshold"
        )

    # Leave-one-out audit (iteration 3): the MAGE project page's own
    # demo exposes exactly this surface -- every ruler votes a scale
    # on its own (the "implied_scale" field of each used row), and
    # removing a ruler re-solves without it.  Recording the re-solved
    # scale per ruler makes each ruler's influence on the combined
    # answer auditable after the fact, without re-running anything.
    leave_one_out: list[dict] = []
    if len(active) >= 2:
        combined = math.exp(map_theta)
        for obs, size in active:
            rest = [(o, s) for o, s in active if o is not obs]
            loo_theta, loo_std = _posterior(rest)
            loo_scale = math.exp(loo_theta)
            leave_one_out.append({
                "removed_ruler": obs.name,
                "scale_without_m_per_unit": loo_scale,
                "posterior_std_log_without": loo_std,
                "change_percent": 100.0 * (loo_scale - combined) / combined,
            })

    return ScaleResult(
        accepted=accepted,
        scale_m_per_unit=math.exp(map_theta) if accepted else None,
        log_scale=map_theta,
        posterior_std_log=std_log,
        used=used,
        rejected_rulers=rejected,
        reasons=reasons,
        leave_one_out=leave_one_out,
    )


# ---------------------------------------------------------------------------
# Measurement helpers
# ---------------------------------------------------------------------------


def span_from_point_map(point_map: np.ndarray, p1, p2) -> float:
    """Relative 3D span between two image endpoints on a point map.

    ``point_map`` is an H x W x 3 array of relative 3D points (the output
    format of monocular geometry models such as MoGe).  ``p1`` and
    ``p2`` are (x, y) pixel coordinates.  Returns the Euclidean distance
    between the two unprojected points, in the map's relative units.
    """
    arr = np.asarray(point_map, dtype=float)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("point_map must have shape (H, W, 3)")
    a = arr[int(p1[1]), int(p1[0])]
    b = arr[int(p2[1]), int(p2[0])]
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("endpoint falls on an invalid point-map pixel")
    return float(np.linalg.norm(b - a))


def span_from_depth(depth: np.ndarray, intrinsics: dict, p1, p2) -> float:
    """Relative 3D span between two pixels of a relative depth map.

    ``intrinsics`` carries fx, fy, cx, cy in pixels.  Each endpoint is
    unprojected with its depth value and the 3D distance is returned in
    the depth map's relative units.
    """
    arr = np.asarray(depth, dtype=float)
    fx, fy = float(intrinsics["fx"]), float(intrinsics["fy"])
    cx, cy = float(intrinsics["cx"]), float(intrinsics["cy"])

    def unproject(p):
        x, y = int(p[0]), int(p[1])
        z = arr[y, x]
        return np.array([(x - cx) * z / fx, (y - cy) * z / fy, z])

    a, b = unproject(p1), unproject(p2)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("endpoint falls on an invalid depth pixel")
    return float(np.linalg.norm(b - a))


def _bilinear_sample(point_map: np.ndarray, xy) -> np.ndarray:
    """Bilinearly interpolated 3D point at fractional pixel ``xy``."""
    arr = np.asarray(point_map, dtype=float)
    x, y = float(xy[0]), float(xy[1])
    x0, y0 = int(math.floor(x)), int(math.floor(y))
    x1 = min(x0 + 1, arr.shape[1] - 1)
    y1 = min(y0 + 1, arr.shape[0] - 1)
    x0, y0 = max(x0, 0), max(y0, 0)
    dx, dy = x - x0, y - y0
    return (
        arr[y0, x0] * (1 - dx) * (1 - dy)
        + arr[y0, x1] * dx * (1 - dy)
        + arr[y1, x0] * (1 - dx) * dy
        + arr[y1, x1] * dx * dy
    )


# ---------------------------------------------------------------------------
# Hole-tolerant corner sampling (iteration 22)
#
# A footprint measurement samples the outline corners bilinearly
# to build its in-plane axes and its corner outline.  On a rendered
# mesh point map a corner can sit at the edge of a hole: the centre
# pixel is a valid surface point, but one of the four bilinear
# neighbours is a hole (NaN), so the bilinear sample is NaN even
# though good data is a pixel away.  The NaN propagates into the
# fitted axes, and the first linear-algebra call downstream (the
# warp analysis least-squares fit) fails with "SVD did not
# converge in Linear Least Squares" -- the failure iteration 21
# recorded for the automatic outline route on the pipeline mesh.
# The plane fit itself is not the problem: it fits a grid of
# bilinear samples from inside the outline, finite-filtered before
# the fit, and on that mesh case it is well conditioned (singular
# values 113 / 45 / 14).  _corner_point keeps the bilinear sample
# whenever it is finite -- every measurement that succeeds without
# the fallback is computed from exactly the same points -- and
# only when it is not, repairs the sample from the very pixels it
# reads: a bilinear sample is poisoned by any hole in its 2x2
# cell (a NaN neighbour contributes NaN even at zero weight), so
# the nearest finite pixel of that cell substitutes, and the
# substitution is reported so the measurement can record what
# was repaired.  The repair is deliberately confined to the
# corner's own cell: a corner over a hole patch, whose cell is
# all holes, still raises, as it did before, with the real
# reason named.  That confinement is measured, not aesthetic --
# on the pipeline mesh the hand-picked outline at zero shrink
# has a corner whose own pixel is a hole and whose nearest
# finite pixel is 3.0 px away; repairing across the patch reads
# spans of 27.61 / 28.48 where the shrink ladder's clean-corner
# measurement reads 27.04 / 20.04, so callers that shrink an
# outline until its corners sample cleanly keep their meaning.
# ---------------------------------------------------------------------------


def _corner_point(point_map: np.ndarray, xy):
    """Point at pixel ``xy`` with a bounded hole fallback.

    Returns ``(point, substitution_px)``: the bilinear sample and
    ``None`` when it is finite; otherwise the nearest finite
    pixel of the sample's own bilinear cell and that pixel's
    distance from ``xy`` in pixels (0.0 when ``xy`` is exactly a
    finite pixel whose cell contains a hole).  Raises when every
    pixel of the cell is a hole.
    """
    arr = np.asarray(point_map, dtype=float)
    point = _bilinear_sample(arr, xy)
    if np.all(np.isfinite(point)):
        return point, None
    x, y = float(xy[0]), float(xy[1])
    x0, y0 = int(math.floor(x)), int(math.floor(y))
    x1 = min(x0 + 1, arr.shape[1] - 1)
    y1 = min(y0 + 1, arr.shape[0] - 1)
    x0, y0 = max(x0, 0), max(y0, 0)
    best = None
    for yy in (y0, y1):
        for xx in (x0, x1):
            if np.all(np.isfinite(arr[yy, xx])):
                dist = math.hypot(xx - x, yy - y)
                if best is None or dist < best[0]:
                    best = (dist, xx, yy)
    if best is None:
        raise ValueError(
            "corner falls on an invalid point-map region: none of "
            "the corner's bilinear neighbour pixels is finite")
    return arr[best[2], best[1]], float(best[0])


def _robust_plane_fit(points: np.ndarray, rounds: int = 3):
    """Least-squares plane through ``points`` with MAD trimming.

    Returns ``(origin, normal, residual_std)``.  Trimming keeps a
    dominant surface (for example a laptop deck sampled inside its
    outline) from being dragged by the minority of samples that fall
    on neighbouring surfaces.
    """
    pts = np.asarray(points, dtype=float)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < 10:
        raise ValueError("not enough finite points to fit a plane")
    origin = pts.mean(axis=0)
    normal = np.linalg.svd(pts - origin, full_matrices=False)[2][-1]
    keep = pts
    for _ in range(rounds):
        dist = (keep - origin) @ normal
        mad = float(np.median(np.abs(dist - np.median(dist)))) * 1.4826
        trimmed = keep[np.abs(dist) < max(3.0 * mad, 1e-12)]
        if len(trimmed) < 10:
            break
        keep = trimmed
        origin = keep.mean(axis=0)
        normal = np.linalg.svd(keep - origin, full_matrices=False)[2][-1]
    residual_std = float(np.std((keep - origin) @ normal))
    return origin, normal, residual_std


# ---------------------------------------------------------------------------
# Hollow / wrong-plane outline diagnostic (iteration 6)
#
# A footprint measurement is only as good as the plane it fits.  On a
# hollow object (a glass-front cabinet, a vented grille) an outline
# around the whole object fits its "plane" from whatever interior
# surfaces fill the outline, and the spans come out on a mixture of
# surfaces instead of the object's face.  Iteration 5 measured that
# failure by hand on the pipeline cooler scene; this diagnostic makes
# it automatic.  Two numbers are reported with every footprint
# measurement:
#
# * ``plane_residual_rel`` -- the plane fit's residual standard
#   deviation divided by the mean measured span.  Measured values:
#   solid faces sit at or below 0.011 (laptop deck on two real
#   capture frames 0.003, cooler frame post 0.011), while
#   mixed-surface fits sit at or above 0.094 (cooler whole front
#   0.115, cooler vented grille band 0.094).
# * ``fit_on_plane_fraction`` -- the fraction of the plane-fit
#   samples that lie within the footprint tolerance of the fitted
#   plane.  Solid faces measure 0.64 and up; the mixed-surface fits
#   measure 0.09.
#
# ``suspect_outline`` is set when the residual ratio exceeds
# SUSPECT_RESIDUAL_REL (0.04 -- above every measured solid face by
# more than 3x, below every measured mixed-surface fit by more than
# 2x), or when the on-plane fraction is under
# SUSPECT_FIT_FRACTION (0.25) together with a residual ratio above
# half the threshold.  The warning never changes the spans; it tells
# the caller the outline probably bounds a hollow or mixed surface
# and a solid part outline (or a different ruler) should be used.
# ---------------------------------------------------------------------------

SUSPECT_RESIDUAL_REL = 0.04
SUSPECT_FIT_FRACTION = 0.25


def _outline_diagnostic(residual_std, mean_span, fit_distances, tol):
    """Hollow / wrong-plane diagnostic for one footprint fit."""
    residual_rel = (
        float(residual_std) / float(mean_span) if mean_span > 0 else None
    )
    fraction = None
    if fit_distances is not None and tol and tol > 0:
        dist = np.asarray(fit_distances, dtype=float)
        dist = dist[np.isfinite(dist)]
        if len(dist):
            fraction = float(np.mean(dist < tol))
    suspect = False
    reason = None
    if residual_rel is not None and residual_rel > SUSPECT_RESIDUAL_REL:
        suspect = True
        reason = (
            f"plane residual is {residual_rel:.3f} of the mean span "
            f"(threshold {SUSPECT_RESIDUAL_REL}); the fitted plane "
            "looks like a mixture of surfaces, not one solid face -- "
            "the outline may bound a hollow object; measure a solid "
            "part outline instead"
        )
    elif (
        fraction is not None
        and fraction < SUSPECT_FIT_FRACTION
        and residual_rel is not None
        and residual_rel > SUSPECT_RESIDUAL_REL / 2.0
    ):
        suspect = True
        reason = (
            f"only {fraction:.2f} of the plane-fit samples lie on "
            "the fitted plane and the residual ratio is "
            f"{residual_rel:.3f}; the outline may bound a hollow "
            "object; measure a solid part outline instead"
        )
    return {
        "plane_residual_rel": residual_rel,
        "fit_on_plane_fraction": fraction,
        "suspect_outline": suspect,
        "suspect_reason": reason,
    }


# ---------------------------------------------------------------------------
# Coherent-warp diagnostic and warp-aware footprint spans (iteration 8)
#
# The iteration-6 diagnostic reads the plane residual, which cannot
# tell random lumpiness from a coherent warp.  Iteration 7 measured
# the difference on the two pipeline reconstructions of the same
# capture: the 98-frame deck is lumpy (residual ratio 0.058, no
# structure), while the full-run deck is twisted into a saddle
# (signed distances -3.5 to +2.3 units across the outline, the
# gradient flipping sign along the width), and the planar footprint
# over-measures its depth spans by about a third, so the solver
# accepted only by rejecting both depth rulers.
#
# _warp_analysis fits, alongside the plane, a quadratic surface
# (plane plus u^2, u v, v^2 terms in the fitted plane's own in-plane
# coordinates) to the same fit samples, after one MAD-trim round in
# the style of _robust_plane_fit, and reports:
#
# * ``warp_peak_to_peak`` / ``warp_rel`` -- the fitted warp part's
#   peak-to-peak deviation across the outline, absolute and relative
#   to the mean span;
# * ``warp_residual_reduction`` -- the fraction of the plane
#   residual the quadratic terms remove.  Coherent warp is
#   *explained* by a low-order surface; random lumpiness is not.
#
# Measured on the laptop deck in the three real cases:
#
#   case              warp_rel   reduction   reading
#   LiDAR point map     0.008       0.04     planar (true to <1 mm)
#   98-frame mesh       0.174       0.21     lumpy, not coherent
#   full-run mesh       0.113       0.38     coherent saddle warp
#
# ``suspect_warp`` requires warp_rel above WARP_REL_THRESHOLD
# (0.04) AND the reduction above WARP_REDUCTION_THRESHOLD (0.30):
# amplitude alone would fire on the lumpy 98-frame deck, whose
# large but incoherent deviations a quadratic cannot explain, and
# reduction alone would fire on a smooth but negligible bow.
# Together they separate the measured cases.
#
# Warp-aware measurement (``warp_aware=True``, or the default
# ``None``: auto, active exactly when ``suspect_warp`` fires)
# changes three things versus the planar footprint:
#
# 1. selection keeps the points within ``tol`` of the fitted
#    quadratic *surface*, not of the plane, so a warped face is
#    selected whole instead of as the band where it crosses the
#    plane;
# 2. spans are extents of the selected points flattened onto the
#    plane -- their in-plane coordinates -- i.e. the warp is
#    removed as a normal displacement field (a bent-but-not-
#    stretched face keeps its true extents in those coordinates);
# 3. the extents are gated to the outline in in-plane coordinates,
#    expanded by WARP_GATE_EXPAND.  The planar point-map routes
#    select their region in pixel space and never gate in plane
#    coordinates; on the full-run mesh that admits near-plane
#    neighbouring surfaces (desk, mat, surfaces seen through mesh
#    holes) whose projections land far outside the outline -- over
#    half of the planar-selected points project outside the
#    expanded outline box there, and they, not the deck, set the
#    depth extent.  The gate expansion (0.25) is wider than the
#    planar region expansion (0.12) because the outline is built
#    from corner samples displaced inboard (iteration 4 measured
#    5-20 mm on a real map); 0.25 is the value at which the two
#    unwarped real cases keep their planar spans (the LiDAR map is
#    unchanged, the 98-frame mesh within 2 percent) while the
#    warped case's spans recover toward consistency.
#
# The planar spans are always computed; when the warp-aware spans
# replace them, the planar ones are kept under ``spans_planar`` and
# ``warp_mode`` records which was reported ("planar" or
# "warp-aware").  With ``warp_aware=False`` the measurement is the
# planar one exactly as before, with the warp numbers still
# reported.
# ---------------------------------------------------------------------------

WARP_REL_THRESHOLD = 0.04
WARP_REDUCTION_THRESHOLD = 0.30
WARP_GATE_EXPAND = 0.25


def _quad_design(uv):
    """Design matrix [1, u, v, u^2, u v, v^2] for (N, 2) ``uv``."""
    uv = np.asarray(uv, dtype=float)
    u, v = uv[:, 0], uv[:, 1]
    return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v],
                    axis=1)


def _surface_value(coeffs, uv):
    """Value of a fitted plane+quadratic surface at ``uv``."""
    return _quad_design(uv) @ coeffs


def _warp_part_value(coeffs, uv):
    """The quadratic (warp) part of a fitted surface at ``uv``."""
    uv = np.asarray(uv, dtype=float)
    return (coeffs[3] * uv[:, 0] ** 2
            + coeffs[4] * uv[:, 0] * uv[:, 1]
            + coeffs[5] * uv[:, 1] ** 2)


def _warp_analysis(fit_samples, origin, normal, basis_u, basis_v,
                   outline_uv, mean_span):
    """Quantify coherent warp in a footprint plane fit.

    Fits a plane and a plane+quadratic surface, in the plane's
    in-plane coordinates, to ``fit_samples`` (the samples the plane
    was fitted from), with one MAD-trim round on the graph-plane
    residuals so a minority of off-surface samples cannot
    manufacture a warp.  Returns ``(info, coeffs)``: the reported
    warp numbers and the full surface coefficients (``None`` when
    there are too few samples to fit).
    """
    info = {
        "warp_peak_to_peak": None,
        "warp_rel": None,
        "warp_residual_reduction": None,
        "warp_plane_residual_std": None,
        "warp_quad_residual_std": None,
        "suspect_warp": False,
        "suspect_warp_reason": None,
    }
    pts = np.asarray(fit_samples, dtype=float)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < 30 or not mean_span or float(mean_span) <= 0:
        return info, None
    rel = pts - origin
    uv = np.stack([rel @ basis_u, rel @ basis_v], axis=1)
    w = rel @ normal
    design = _quad_design(uv)
    lin, *_ = np.linalg.lstsq(design[:, :3], w, rcond=None)
    resid = w - design[:, :3] @ lin
    mad = float(np.median(np.abs(resid - np.median(resid)))) * 1.4826
    keep = np.abs(resid) < max(3.0 * mad, 1e-12)
    if int(keep.sum()) >= 30:
        uv, w = uv[keep], w[keep]
        design = _quad_design(uv)
    lin, *_ = np.linalg.lstsq(design[:, :3], w, rcond=None)
    plane_std = float(np.std(w - design[:, :3] @ lin))
    coeffs, *_ = np.linalg.lstsq(design, w, rcond=None)
    # Trim on the quadratic residuals as well, and refit: a small
    # patch of foreign points inside the outline (a surface seen
    # through a hole, sitting near the plane where the warp says
    # the face should be displaced) otherwise bends the fitted
    # surface toward itself at exactly its own location and then
    # passes the surface-selection test with the corrupted fit.
    for _ in range(2):
        resid_q = w - design @ coeffs
        mad_q = (float(np.median(np.abs(resid_q - np.median(resid_q))))
                 * 1.4826)
        keep_q = np.abs(resid_q) < max(3.0 * mad_q, 1e-12)
        if int(keep_q.sum()) < 30 or bool(keep_q.all()):
            break
        uv, w = uv[keep_q], w[keep_q]
        design = _quad_design(uv)
        coeffs, *_ = np.linalg.lstsq(design, w, rcond=None)
    # Both residual scales on the final trimmed sample set, so the
    # reduction compares like with like.
    lin, *_ = np.linalg.lstsq(design[:, :3], w, rcond=None)
    plane_std = float(np.std(w - design[:, :3] @ lin))
    quad_std = float(np.std(w - design @ coeffs))
    reduction = (1.0 - quad_std / plane_std) if plane_std > 0 else 0.0
    outline_uv = np.asarray(outline_uv, dtype=float)
    lo, hi = outline_uv.min(axis=0), outline_uv.max(axis=0)
    gu = np.linspace(lo[0], hi[0], 21)
    gv = np.linspace(lo[1], hi[1], 21)
    grid = np.stack(np.meshgrid(gu, gv), axis=-1).reshape(-1, 2)
    warp_vals = _warp_part_value(coeffs, grid)
    peak = float(warp_vals.max() - warp_vals.min())
    warp_rel = peak / float(mean_span)
    info.update({
        "warp_peak_to_peak": peak,
        "warp_rel": warp_rel,
        "warp_residual_reduction": float(reduction),
        "warp_plane_residual_std": plane_std,
        "warp_quad_residual_std": quad_std,
    })
    if (warp_rel > WARP_REL_THRESHOLD
            and reduction > WARP_REDUCTION_THRESHOLD):
        info["suspect_warp"] = True
        info["suspect_warp_reason"] = (
            f"the fitted surface warps {warp_rel:.3f} of the mean "
            f"span peak-to-peak across the outline and a quadratic "
            f"surface explains {reduction:.2f} of the plane residual "
            f"(thresholds {WARP_REL_THRESHOLD} and "
            f"{WARP_REDUCTION_THRESHOLD}); the face is coherently "
            "warped, not planar -- the warp-aware spans (surface "
            "selection, flattened extents, outline gate) are the "
            "ones to use"
        )
    return info, coeffs


def _warp_aware_spans(region, origin, normal, basis_u, basis_v,
                      outline2d, coeffs, tol, trim, edges,
                      gate_expand=WARP_GATE_EXPAND):
    """Spans of ``region`` points measured through a fitted warp.

    Keeps the points within ``tol`` of the fitted quadratic
    surface, flattens them to their in-plane coordinates, gates
    them to the outline expanded by ``gate_expand`` in those
    coordinates, and returns ``(spans, kept_count, proj)`` with
    the trimmed extents and the gated flattened points (the
    edge-line estimator's input), or ``(None, 0, None)`` when
    too few points survive.  With ``edges`` given, each span is
    the extent along that outline edge's in-plane direction
    (the polygon definition); with ``edges=None`` the two spans
    are the extents along the two basis axes themselves (the
    rectangle definition, matching its planar spans).
    """
    rel = region - origin
    uv_all = np.stack([rel @ basis_u, rel @ basis_v], axis=1)
    w_all = rel @ normal
    on_surf = np.abs(w_all - _surface_value(coeffs, uv_all)) < tol
    proj = uv_all[on_surf]
    centroid = _polygon_centroid_2d(outline2d)
    gate = centroid + (outline2d - centroid) * (1.0 + gate_expand)
    proj = proj[_points_in_polygon(proj[:, 0], proj[:, 1], gate)]
    if len(proj) < 50:
        return None, 0, None
    if edges is None:
        spans = [float(np.quantile(proj[:, k], 1.0 - trim)
                       - np.quantile(proj[:, k], trim))
                 for k in range(2)]
        return spans, int(len(proj)), proj
    spans = []
    for i, j in edges:
        axis = outline2d[j] - outline2d[i]
        length = float(np.linalg.norm(axis))
        if length <= 0:
            raise ValueError("degenerate outline edge")
        vals = proj @ (axis / length)
        spans.append(float(np.quantile(vals, 1.0 - trim)
                           - np.quantile(vals, trim)))
    return spans, int(len(proj)), proj


# ---------------------------------------------------------------------------
# Arc-corrected trimmed spans (iteration 11)
#
# The warp-aware trimmed extents are measured in the fitted
# surface's flattened (in-plane) coordinates: they are chord
# lengths.  Where the warp is a bend -- the surface displaced
# along its normal without stretching -- the object's true
# extent along an axis is the arc length of the surface over
# that chord, and the flattened extent under-measures it by
# the surface's arc/chord ratio along that axis.  Iteration 10
# measured the fitted full-run surface bending almost entirely
# along the depth axis (mean |dw/dv| about three times
# |dw/du|, the v^2 coefficient dominant) with a depth arc
# factor of about 1.09 against the width's 1.006: the depth
# trimmed span, scaled by its arc factor, lands within a few
# percent of the reference-implied true span, while the width
# span's shortfall is not an arc effect at all.
#
# _arc_chord_factor formalises the ratio: the mean, over the
# outline, of sqrt(1 + (dw/dt)^2) with t the coordinate along
# the requested direction -- each surface curve along that
# direction has arc/chord equal to the mean of the same
# integrand along itself, so the outline mean is the average
# line ratio.  The factors are computed on a grid over the
# outline, the same domain _warp_analysis integrates the
# warp over.  (Iteration 10's probe values, 1.0055 / 1.0863,
# are not reproduced exactly by any single domain tried in
# iteration 11 -- outline box 1.0046 / 1.0486, trimmed-extent
# box 1.0050 / 1.0615, wide-gate box 1.0050 / 1.0743, all on
# the rectangle fit -- but every conclusion below is
# identical under all of them.)
#
# The arc-corrected trimmed estimator scales each warp-aware
# trimmed span by its direction's factor.  Measured on the
# full-run pipeline mesh (four rulers, the warp-aware test's
# protocol): implied-scale spread 1.061, against the trimmed
# 1.106 and the edge-line 1.086 -- the tightest agreement of
# the three -- but the accepted scale errs +7.4 percent
# against the trajectory reference, where the edge-line
# solve errs -3.0 percent.  The correction removes the depth
# axis's flattening shortfall; what remains is the outline
# gate's shortfall on both axes (the gate clips the trimmed
# extents against an outline whose corner samples sit
# inboard, a multiplicative loss no surface correction
# restores), which the edge-line estimator bypasses by
# fitting the edges themselves.  On the synthetic saddle,
# where the warp is by construction a pure bend and the
# outline is exact, the correction does what it promises:
# trimmed -2.4 / -3.4 percent becomes -2.1 / -2.8 (the
# factors there are small, 1.002 / 1.005, because a twist's
# gradients are small; the correction grows with the fitted
# gradient).
#
# Policy: the arc-corrected spans are always reported in
# warp-aware mode (``spans_arc_trimmed``, and
# ``span_a_arc_trimmed`` / ``span_b_arc_trimmed`` on the
# rectangle route, with ``arc_chord_factors``) and
# ``estimator="arc-trimmed"`` selects them, but they are
# never the default -- the edge-line spans stay the
# reported ones in warp-aware mode, on the measured
# comparison above.  In planar mode there is no warp-aware
# measurement to correct: the fields are None and an
# explicit "arc-trimmed" request falls back to the trimmed
# extents, as a declined edge-line fit does.
# ---------------------------------------------------------------------------


def _arc_chord_factor(coeffs, outline_uv, direction):
    """Arc/chord ratio of a fitted warp surface along a direction.

    ``coeffs`` are a fitted plane+quadratic surface's
    coefficients (see :func:`_warp_analysis`), ``outline_uv``
    the outline in the surface's in-plane coordinates, and
    ``direction`` the (not necessarily unit) in-plane
    direction the ratio is wanted for.  The ratio is the
    mean of ``sqrt(1 + (dw/dt)^2)`` over a grid over the
    outline's bounding box, with ``dw/dt`` the surface's
    gradient along the direction: the average local stretch
    of the surface over its flattened projection along that
    direction.
    """
    coeffs = np.asarray(coeffs, dtype=float)
    outline = np.asarray(outline_uv, dtype=float)
    d = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(d))
    if norm <= 0:
        raise ValueError("degenerate arc/chord direction")
    d = d / norm
    lo, hi = outline.min(axis=0), outline.max(axis=0)
    gu = np.linspace(lo[0], hi[0], 41)
    gv = np.linspace(lo[1], hi[1], 41)
    grid = np.stack(np.meshgrid(gu, gv), axis=-1).reshape(-1, 2)
    dw_du = (coeffs[1] + 2.0 * coeffs[3] * grid[:, 0]
             + coeffs[4] * grid[:, 1])
    dw_dv = (coeffs[2] + coeffs[4] * grid[:, 0]
             + 2.0 * coeffs[5] * grid[:, 1])
    g = dw_du * d[0] + dw_dv * d[1]
    return float(np.mean(np.sqrt(1.0 + g * g)))


def _arc_corrected_spans(coeffs, outline_uv, directions, spans):
    """Scale trimmed spans by the fitted surface's arc/chord factors.

    Returns ``(corrected_spans, factors)``: each span in
    ``spans`` multiplied by the arc/chord factor along the
    matching direction in ``directions``.
    """
    factors = [_arc_chord_factor(coeffs, outline_uv, d)
               for d in directions]
    return ([float(s) * f for s, f in zip(spans, factors)],
            factors)


def rectangle_spans_from_point_map(
    point_map: np.ndarray,
    corners,
    *,
    expand: float = 0.12,
    tol_frac: float = 0.025,
    trim: float = 0.001,
    inset: float = 0.10,
    warp_aware: bool | None = None,
    estimator: str | None = None,
) -> dict:
    """Measure both spans of a rectangular planar ruler on a point map.

    ``corners`` are the ruler's four corners as (x, y) pixel
    coordinates in perimeter order; the first edge (corner 0 to
    corner 1) defines span A and the adjacent edge (corner 1 to
    corner 2) defines span B.  The corner-to-corner chords
    (:func:`span_from_point_map`) are returned as ``raw_span_a`` /
    ``raw_span_b`` for comparison.

    Why this exists: on a real low-resolution point map the corner
    pixels are the *worst* samples of the object -- their depth mixes
    the object with whatever lies behind it, which displaces the
    unprojected corner points along the view direction and biases
    every chord that touches a corner (measured on a real LiDAR
    capture: width chord -4.0 percent, depth chords -10.3 and
    -7.6 percent, while the deck interior is planar to about a
    millimetre).  Walking a single edge outward to find its exit was
    also implemented and measured on that capture and rejected: it
    improved one chord, degraded two others, and its result swung
    with the deviation tolerance, because along the side edges the
    surface leaves the object's plane gradually (hinge, stand, desk)
    rather than at a detectable discontinuity.

    This function instead measures the object's *footprint* on its
    own fitted surface plane:

    1. fit the surface plane robustly from samples inside the quad,
    2. take every point-map point inside the quad outline (expanded
       by ``expand`` about its centroid) whose distance to the plane
       is below ``tol_frac`` times the mean raw span -- boundary
       pixels displaced off the plane are excluded by construction,
    3. project those points onto the two in-plane axes defined by
       the quad's edges and report the ``trim``-quantile range of
       each projection as the span.

    The defaults (``expand`` 0.12, ``tol_frac`` 0.025, ``trim``
    0.001) sit in the middle of the parameter plateau measured on
    the real capture, not at its optimum: across tol_frac
    0.02--0.03 and trim 0--0.002 the two spans stayed within
    about +/-2 percent of the true sizes.  Known limitation: a
    neighbouring surface coplanar with the ruler and inside the
    expanded outline would inflate the footprint; the outline is
    the only guard, so corners should hug the object.

    The result also carries the coherent-warp diagnostic
    (``warp_rel``, ``warp_residual_reduction``, ``suspect_warp``).
    With ``warp_aware`` left as ``None`` (auto), a fit flagged as
    coherently warped is re-measured through the fitted quadratic
    surface -- surface selection, flattened extents, and an
    in-plane outline gate -- and those spans are reported, with
    the planar ones kept under ``spans_planar`` and ``warp_mode``
    set to "warp-aware".  ``warp_aware=True`` forces that mode,
    ``False`` pins the planar measurement.

    Two span estimators are computed from the selected points
    (iteration 9): the trimmed projection extents above, and the
    edge-line estimator (:func:`_edge_line_spans`), which fits
    each edge's position from the boundary band of the selected
    points and takes extents over the fitted corners, so the
    extents no longer depend on the picked corners or on the
    outline gate's extremes.  Both are reported
    (``span_a_trimmed`` / ``span_a_edge_line`` and the B pair);
    ``estimator`` names the one ``span_a`` / ``span_b`` came
    from.  The default policy reports the coverage-supported
    spans in warp-aware mode (iteration 12: per axis, the
    separation between the opposite fitted edge lines over the
    range where both rest on genuine boundary slices --
    ``span_a_coverage`` / ``span_b_coverage`` with their
    ``coverage_support`` fractions and the
    ``low_coverage_support`` warning -- with the edge-line
    span as the per-axis fallback where coverage declines)
    and the trimmed spans in planar mode, where the coverage
    spans ride alongside; ``estimator`` set to "edge-line",
    "trimmed" or "coverage" overrides the policy.  A third
    estimator, the arc-corrected trimmed spans (iteration 11,
    :func:`_arc_corrected_spans`), is reported alongside in
    warp-aware mode as ``span_a_arc_trimmed`` /
    ``span_b_arc_trimmed`` with their ``arc_chord_factors``,
    and ``estimator="arc-trimmed"`` selects them; they are
    never the default (on the full-run pipeline mesh they
    tighten the rulers' agreement past the edge-line spans
    but solve less accurately, because the outline gate's
    shortfall, which the correction does not address,
    dominates there -- see ACCIDENTAL_RULERS.md, iteration
    11).
    """
    arr = np.asarray(point_map, dtype=float)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("point_map must have shape (H, W, 3)")
    quad = [np.array(c, dtype=float) for c in corners]
    if len(quad) != 4:
        raise ValueError("corners must contain exactly four (x, y) points")

    def quad_point(t, u):
        top = quad[0] * (1 - t) + quad[1] * t
        bottom = quad[3] * (1 - t) + quad[2] * t
        return top * (1 - u) + bottom * u

    grid = []
    steps = np.linspace(inset, 1.0 - inset, 21)
    for t in steps:
        for u in steps:
            point = _bilinear_sample(arr, quad_point(t, u))
            if np.all(np.isfinite(point)):
                grid.append(point)
    origin, normal, residual_std = _robust_plane_fit(np.array(grid))

    corner_points = []
    corner_substitutions = []
    for index, c in enumerate(quad):
        point, sub_px = _corner_point(arr, c)
        corner_points.append(point)
        if sub_px is not None:
            corner_substitutions.append(
                {"corner": index, "distance_px": sub_px})
    axis_a = corner_points[1] - corner_points[0]
    axis_a = axis_a - normal * float(np.dot(axis_a, normal))
    axis_a = axis_a / float(np.linalg.norm(axis_a))
    axis_b = np.cross(normal, axis_a)
    if float(np.dot(axis_b, corner_points[2] - corner_points[1])) < 0:
        axis_b = -axis_b

    raw_edges = []
    for i in range(4):
        try:
            raw_edges.append(span_from_point_map(
                arr, quad[i], quad[(i + 1) % 4]))
        except ValueError:
            # The edge endpoint pixel is itself a hole; the
            # corner-point chord (with any hole substitution
            # applied) is the only reading available.
            raw_edges.append(float(np.linalg.norm(
                corner_points[(i + 1) % 4] - corner_points[i])))
    raw_span_a = (raw_edges[0] + raw_edges[2]) / 2.0
    raw_span_b = (raw_edges[1] + raw_edges[3]) / 2.0
    tol = tol_frac * (raw_span_a + raw_span_b) / 2.0

    centroid = np.mean(quad, axis=0)
    expanded = [centroid + (c - centroid) * (1.0 + expand) for c in quad]
    ys, xs = np.mgrid[0 : arr.shape[0], 0 : arr.shape[1]]
    flat_x = xs.ravel().astype(float)
    flat_y = ys.ravel().astype(float)
    sides = []
    for i in range(4):
        a = expanded[i]
        edge = expanded[(i + 1) % 4] - a
        sides.append(edge[0] * (flat_y - a[1]) - edge[1] * (flat_x - a[0]))
    side_stack = np.stack(sides)
    inside = (side_stack >= 0).all(axis=0) | (side_stack <= 0).all(axis=0)
    region = arr.reshape(-1, 3)[inside]
    region = region[np.all(np.isfinite(region), axis=1)]
    if len(region) < 50:
        raise ValueError("too few point-map points inside the quad outline")
    on_plane = region[np.abs((region - origin) @ normal) < tol]
    if len(on_plane) < 50:
        raise ValueError("too few on-plane points inside the quad outline")
    proj_a = (on_plane - origin) @ axis_a
    proj_b = (on_plane - origin) @ axis_b
    span_a = float(np.quantile(proj_a, 1 - trim) - np.quantile(proj_a, trim))
    span_b = float(np.quantile(proj_b, 1 - trim) - np.quantile(proj_b, trim))
    fit_distances = np.abs((np.array(grid) - origin) @ normal)
    diagnostic = _outline_diagnostic(
        residual_std, (span_a + span_b) / 2.0, fit_distances, tol)
    outline_uv = np.stack(
        [(np.array(corner_points) - origin) @ axis_a,
         (np.array(corner_points) - origin) @ axis_b], axis=1)
    warp_info, warp_coeffs = _warp_analysis(
        np.array(grid), origin, normal, axis_a, axis_b, outline_uv,
        (span_a + span_b) / 2.0)
    warp_mode = "planar"
    spans_planar = None
    used_points = int(len(on_plane))
    trimmed_a, trimmed_b = span_a, span_b
    arc_trimmed = None
    arc_factors = None
    active_proj = np.stack([proj_a, proj_b], axis=1)
    edge_proj = active_proj
    if warp_coeffs is not None and (
            warp_aware is True
            or (warp_aware is None and warp_info["suspect_warp"])):
        warp_spans, warp_count, warp_proj = _warp_aware_spans(
            region, origin, normal, axis_a, axis_b, outline_uv,
            warp_coeffs, tol, trim, None)
        if warp_spans is not None:
            spans_planar = [span_a, span_b]
            trimmed_a, trimmed_b = warp_spans
            arc_trimmed, arc_factors = _arc_corrected_spans(
                warp_coeffs, outline_uv, [(1.0, 0.0), (0.0, 1.0)],
                [trimmed_a, trimmed_b])
            active_proj = warp_proj
            used_points = warp_count
            warp_mode = "warp-aware"
            _el_spans, _el_count, edge_proj_wide = _warp_aware_spans(
                region, origin, normal, axis_a, axis_b, outline_uv,
                warp_coeffs, tol, trim, None,
                gate_expand=EDGE_LINE_GATE_EXPAND)
            if edge_proj_wide is not None:
                edge_proj = edge_proj_wide
    edge_line = _edge_line_spans(
        edge_proj, outline_uv, [(1.0, 0.0), (0.0, 1.0)],
        coverage=True)
    coverage = (edge_line["coverage"]
                if edge_line is not None else None)
    # Support distribution (iteration 23): the share of the
    # selected points in the emptiest of eight bins along each
    # axis, over the span's own trimmed range.  A solid object
    # fills its outline along both axes; an outline that bounds
    # a sliver or a neighbouring surface leaves whole bins
    # nearly empty.  Reported per axis as the minimum bin
    # share (a uniform distribution reads 0.125); the outline
    # arbitration in auto_solve_rulers uses it as a late
    # tiebreak, behind span self-consistency and anchor
    # agreement.
    support_min_share = []
    for axis in range(2):
        vals = active_proj[:, axis]
        share = None
        if len(vals) >= 50:
            lo_q = float(np.quantile(vals, trim))
            hi_q = float(np.quantile(vals, 1.0 - trim))
            if hi_q > lo_q:
                hist, _ = np.histogram(vals, bins=8,
                                       range=(lo_q, hi_q))
                if hist.sum() > 0:
                    share = float(hist.min() / hist.sum())
        support_min_share.append(share)
    (span_a, span_b), estimator_name = _pick_estimator_spans(
        estimator, warp_mode, [trimmed_a, trimmed_b], edge_line,
        arc_trimmed=arc_trimmed, coverage=coverage)
    low_cov, low_cov_reason = _low_coverage_support(coverage)
    result = {
        "span_a": span_a,
        "span_b": span_b,
        "span_a_trimmed": float(trimmed_a),
        "span_b_trimmed": float(trimmed_b),
        "span_a_edge_line": (float(edge_line["spans"][0])
                             if edge_line is not None else None),
        "span_b_edge_line": (float(edge_line["spans"][1])
                             if edge_line is not None else None),
        "span_a_arc_trimmed": (float(arc_trimmed[0])
                               if arc_trimmed is not None else None),
        "span_b_arc_trimmed": (float(arc_trimmed[1])
                               if arc_trimmed is not None else None),
        "arc_chord_factors": arc_factors,
        "estimator": estimator_name,
        "edge_line_corners": (edge_line["corners"].tolist()
                              if edge_line is not None else None),
        "edge_line_fits": (edge_line["edge_fits"]
                           if edge_line is not None else None),
        "span_a_coverage": (coverage[0]["span"]
                            if coverage is not None else None),
        "span_b_coverage": (coverage[1]["span"]
                            if coverage is not None else None),
        "support_min_share_a": support_min_share[0],
        "support_min_share_b": support_min_share[1],
        "coverage_support_a": (coverage[0]["support"]
                               if coverage is not None else None),
        "coverage_support_b": (coverage[1]["support"]
                               if coverage is not None else None),
        "low_coverage_support": low_cov,
        "low_coverage_support_reason": low_cov_reason,
        **diagnostic,
        **warp_info,
        "warp_mode": warp_mode,
        "raw_span_a": float(raw_span_a),
        "raw_span_b": float(raw_span_b),
        "raw_edges": [float(s) for s in raw_edges],
        "corner_substitutions": corner_substitutions,
        "plane_residual_std": residual_std,
        "plane_tol": float(tol),
        "on_plane_points": used_points,
        "region_points": int(len(region)),
    }
    if spans_planar is not None:
        result["spans_planar"] = spans_planar
    return result


# ---------------------------------------------------------------------------
# Polygon footprint spans (iteration 5)
#
# rectangle_spans_from_point_map (iteration 4) measures a rectangular
# ruler from the extent of the on-plane points inside its outline.
# The functions here generalise that footprint idea in two directions:
#
# * polygon_spans_from_point_map: the outline is any planar polygon
#   (n corners in perimeter order) on a point map -- books, paper
#   sheets, signs, tiles with cut corners, L-shaped panels.  The
#   inside test is an even-odd ray-casting point-in-polygon test,
#   which stays correct for concave outlines; the rectangle path's
#   half-plane test is only valid for convex quads.
# * polygon_spans_from_points: the same measurement directly on an
#   unstructured point cloud (for example the vertices of a
#   reconstructed PLY scene), with the outline supplied as 3D points
#   near the ruler's corners and the plane fitted from cloud points
#   near the outline (corners and edge segments).
#
# In both cases a span is reported per outline edge: the trimmed
# quantile range of the on-plane projections along that edge's
# in-plane axis, i.e. the object's extent in the edge's direction --
# the quantity a looked-up width / height / depth is compared with.
# ---------------------------------------------------------------------------


def _points_in_polygon(xs, ys, poly):
    """Even-odd ray-casting point-in-polygon test (vectorised).

    ``poly`` is an (n, 2) array of vertices in perimeter order.  The
    even-odd rule is correct for concave outlines (the notch of an
    L-shape is outside), unlike a half-plane sign test, which is only
    valid for convex polygons.
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    inside = np.zeros(np.broadcast(xs, ys).shape, dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = float(poly[i][0]), float(poly[i][1])
        x2, y2 = float(poly[(i + 1) % n][0]), float(poly[(i + 1) % n][1])
        crosses = (y1 > ys) != (y2 > ys)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_int = x1 + (ys - y1) * (x2 - x1) / (y2 - y1)
        inside ^= crosses & (xs < x_int)
    return inside


def _polygon_centroid_2d(poly):
    """Area centroid of a simple polygon (vertex mean if degenerate)."""
    poly = np.asarray(poly, dtype=float)
    x, y = poly[:, 0], poly[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    area = 0.5 * float(np.sum(cross))
    if abs(area) < 1e-15:
        return poly.mean(axis=0)
    cx = float(np.sum((x + np.roll(x, -1)) * cross)) / (6.0 * area)
    cy = float(np.sum((y + np.roll(y, -1)) * cross)) / (6.0 * area)
    return np.array([cx, cy])


def _resolve_edges(edges, n):
    """Normalise the ``edges`` argument: adjacent pairs by default."""
    if edges is None:
        return [(i, (i + 1) % n) for i in range(n)]
    out = []
    for pair in edges:
        i, j = int(pair[0]), int(pair[1])
        if not (0 <= i < n and 0 <= j < n) or i == j:
            raise ValueError(
                f"invalid outline edge ({i}, {j}) for {n} corners")
        out.append((i, j))
    if not out:
        raise ValueError("edges must name at least one outline edge")
    return out


# ---------------------------------------------------------------------------
# Edge-line extent estimation (iteration 9)
#
# The footprint spans above are trimmed projection extents: the
# extreme footprint points set them, after the 0.1 percent trim.
# In warp-aware mode those points first pass the in-plane outline
# gate (the outline expanded by WARP_GATE_EXPAND about its
# centroid), and iteration 8 measured what that costs on the
# full-run pipeline mesh: the gate's outline is built from corner
# samples that sit inboard of the true edges, so the gate -- a
# scaled copy of a slightly wrong quad -- cuts the footprint
# extents short of the true edges, and the warp-aware solve
# carries a consistent +9.6 percent bias against the trajectory
# reference even though its four rulers agree with each other.
# The planar LiDAR cases do not suffer from this (their corner
# samples are not measurably inboard, and their trimmed extents
# are exact to -0.02 / -0.11 percent); the gate is the accused
# party, not the trimmed estimator itself.
#
# _edge_line_spans removes the extents' dependence on the picked
# corners.  The supplied outline still defines the region, the
# plane / surface fit, and which points belong to the ruler; but
# each edge's *position* is fitted from the footprint points near
# that edge, and the corners become intersections of the fitted
# edge lines.  A span is then the extent of the fitted corners
# along the requested edge's direction -- for a rectangle, exactly
# the distance between the two opposite edge lines along that
# axis.  Because the fit uses boundary points along the whole
# edge, most of which sit well inside any reasonable gate, the
# fitted line extrapolates the edge's position to the corners
# the gate clipped.
#
# Estimator policy (measured in iteration 9, see
# ACCIDENTAL_RULERS.md): the edge-line spans are the reported
# spans in warp-aware mode, where the gate is in play; in planar
# mode the trimmed extents stay the reported spans (they are the
# validated exact ones on the LiDAR maps, and the planar point
# set has no gate -- its known failure, foreign on-plane points
# beyond an edge, poisons an edge's boundary band at least as
# directly as it poisons the extents).  In warp-aware mode the
# edge-line fit is computed on the surface-selected points
# gated at EDGE_LINE_GATE_EXPAND (0.5), wider than the trimmed
# extents' WARP_GATE_EXPAND (0.25): at 0.25 the near-edge band
# itself is deleted along much of the real mesh's front and
# hinge edges, and no estimator can recover points that are
# not there; the line fit, unlike the trimmed extent, is not
# set by the global extremes the wider gate admits.  Both
# estimators' spans are always reported: ``spans_trimmed`` and
# ``spans_edge_line`` (``span_a_trimmed`` / ``span_a_edge_line``
# and the B pair on the rectangle route), with ``estimator``
# naming the one the reported spans came from.
# ``estimator="edge-line"`` or ``"trimmed"`` on any measurement
# call overrides the policy.
# ---------------------------------------------------------------------------

EDGE_LINE_SLICES = 14
EDGE_LINE_MIN_SLICES = 5
EDGE_LINE_MIN_POINTS = 30
EDGE_LINE_MAX_SLOPE = 0.5
# In warp-aware mode the trimmed extents are computed on the
# WARP_GATE_EXPAND gate, but the edge-line estimator is fitted
# on a wider-gated copy of the same surface-selected points:
# at the 0.25 gate the near-edge band itself is deleted along
# much of the full-run mesh's front and hinge edges (measured:
# the edge-line depth span came out *shorter* than the clipped
# trimmed one), while the line fit -- unlike the trimmed
# extent -- localises each edge from its band and is not set
# by the global extremes the wider gate admits.  0.5 is the
# width at which the full-run mesh's trimmed depth extent
# crosses its true value; the estimator's own gate is set
# there, and the synthetic saddle's through-hole points
# (0.36 of the depth beyond the front edge) stay outside it.
EDGE_LINE_GATE_EXPAND = 0.5


# ---------------------------------------------------------------------------
# Coverage-supported spans (iteration 12)
#
# The edge-line span is the extent of the *fitted corners* along
# the span axis.  Iteration 11's diagnosis of the full-run
# pipeline mesh showed what that costs when part of an edge is
# missing: the deck's front-left is absent as on-surface
# geometry, the front edge's fitted line is a compromise between
# the true edge (present over the right-hand band only) and the
# boundary of the missing region, and the fitted corners --
# intersections extrapolated over the missing range -- inherit
# the compromise.  But a rectangle's depth is the same at every
# width position, so it does not need the missing corner: it can
# be read as the separation between the two opposite edge lines
# over the positions where BOTH lines rest on genuine boundary
# slices, instead of from corners that span the missing range.
#
# _coverage_spans (called from _edge_line_spans when the caller
# asks for it -- the rectangle route, whose spans are extents
# along the fitted plane's basis axes and so have opposite edge
# pairs; the polygon routes' spans are extents along the
# outline's own edge directions, which have no opposite-line
# separation analogue, and do not compute it) evaluates, on a
# grid over the fitted corners' range along the axis's
# perpendicular, the cross-section separation between the two
# edge lines the section crosses, and reports the median
# separation over the positions where both crossed edges are
# supported, plus the support fraction (the supported share of
# the full range).
#
# A slice supports its edge's line when its boundary estimate
# (a) sits within a band around the fitted line -- not truncated
# below it (the surface ends before the line there) and not
# floating above it (foreign points) -- and (b) reaches the
# edge's envelope level: its estimate, detrended by the fitted
# slope clamped to COVERAGE_DETREND_MAX_SLOPE, is within
# COVERAGE_ENV_DROP of the edge's top-decile detrended level.
# Test (b) is what separates the genuine band from a tear the
# compromise line was dragged through: on the full-run mesh's
# front edge the tear slices sit *on* the fitted line (residuals
# -0.12 to -0.33, against the genuine slices' +0.99 / +1.44) but
# 3.7 to 4.4 units below the envelope level, while the genuine
# right-band slices pass both tests and no other slice does.
# The detrend clamp exists because a compromise slope is itself
# an artefact of the level mixture: the fixture's front line
# fits at -0.352 and the real mesh's at -0.198, where the
# genuine edges' slopes against their picked outlines measure
# at most 0.09 in every case on record; detrending by the
# unclamped compromise slope inflates the far tear slices'
# levels back over the envelope threshold.
#
# Measured (iteration 12 diagnosis, see ACCIDENTAL_RULERS.md):
# on the full-run mesh the coverage depth separation is 18.640
# against the reference-implied true 19.005 (-1.9 percent),
# where the corner extent reads 20.653 (+8.7 percent); the
# width's mutual support collapses to 0.005 (the left side
# edge's middle slices fail both tests -- its fitted line sits
# 1.6 units above its own boundary estimates there), so the
# width coverage span declines and the edge-line span stands.
# Support fractions: full-run width 0.005 / depth 0.090;
# 98-frame mesh 0.124 / 0.094 (planar mode, reported only);
# LiDAR frames 250 and 120: 0.767 / 0.834 and 0.321 / 0.709;
# synthetic clean / contaminated / saddle fixtures 0.67-0.86.
# COVERAGE_MIN_SUPPORT (0.05) sits between the full-run
# depth's 0.090 (admitted, and it is the accurate readout) and
# the width's 0.005 (declined); COVERAGE_SUPPORT_WARN (0.30)
# sits below every LiDAR and synthetic fraction (minimum
# 0.321) and above both full-run fractions, so the warning
# fires exactly on the mesh whose support is fragmentary.
#
# Policy (measured, same discipline as iterations 9 and 11):
# with coverage spans admitted per axis over the floor, the
# full-run solve (rectangle coverage depth + edge-line width,
# polygon edge-line) accepts at -0.6 percent against the
# trajectory reference with implied-scale spread 1.068,
# against the edge-line baseline's -3.0 percent and 1.086,
# all four rulers retained -- so in warp-aware mode the
# coverage spans are the reported ones on the rectangle
# route, per axis, with the edge-line span as the per-axis
# fallback where coverage declines.  In planar mode the
# trimmed extents stay reported and the coverage spans ride
# alongside (on the 98-frame mesh and LiDAR frame 120 the
# planar coverage spans are *worse* than the edge-line ones
# on one axis each -- the construction is a warp-aware-mode
# remedy, like the edge-line estimator before it).
# ``estimator="coverage"`` selects the coverage spans (with
# the same per-axis fallback) in either mode.
#
# The secondary term from the same diagnosis -- refitting an
# edge's line on its supported slices only, so truncated
# slices stop anchoring the fit -- was measured and NOT
# adopted: where a refit can run it moves the line toward the
# slice coverage at the complete end (full-run side edge:
# 0.39 to 0.54 against a coverage limit of 0.56), but the
# decisive front edge has only 2 of 14 supported slices,
# below any defensible refit minimum, and the coverage
# readout already delivers the improvement without touching
# the validated line fit.
# ---------------------------------------------------------------------------

COVERAGE_RESID_LO = 0.04
COVERAGE_RESID_HI = 0.075
COVERAGE_ENV_DROP = 0.05
COVERAGE_ENV_QUANTILE = 0.90
COVERAGE_DETREND_MAX_SLOPE = 0.15
COVERAGE_MIN_SUPPORT = 0.05
COVERAGE_SUPPORT_WARN = 0.30
COVERAGE_GRID = 401
COVERAGE_MIN_POINTS = 8

# Bent-edge flag threshold (iteration 13): an edge fit whose
# slice estimates scatter around the fitted line by more than
# this fraction of the mean span (residual RMS) is reported as
# bent -- the straight-line model is a fiction for it.  The
# measured basis and the diagnosis behind the flag are in the
# iteration-13 section of ACCIDENTAL_RULERS.md and in the
# comment at the diagnostic in _edge_line_spans.
BENT_EDGE_RESID_REL = 0.04


def _edge_line_spans(proj, outline2d, span_axes, *, coverage=False):
    """Estimate footprint spans from fitted edge lines.

    ``proj`` is the (N, 2) array of selected footprint points in
    the measurement plane's coordinates (the same point set the
    trimmed extents are computed from, already flattened in
    warp-aware mode); ``outline2d`` the (n, 2) outline in the
    same coordinates; ``span_axes`` the directions the spans are
    measured along (the outline edges' directions on the
    polygon routes, matching those routes' span definition; the
    fitted plane's basis axes on the rectangle route, matching
    its spans -- the outline's own edge directions cannot be
    used there, because displaced corner samples skew them
    against the basis and the width leaks into the depth extent
    at first order in the skew angle, measured on the frame-120
    LiDAR case: outline-corner extent 0.222 along the side
    edge's direction against a true depth of 0.161).  Returns a
    dict with ``spans`` (one per axis), ``corners`` (the fitted
    corners as an (n, 2) array) and ``edge_fits``
    (per-outline-edge diagnostics, including the bent-edge
    figures below) and ``coverage`` (the
    coverage-supported spans from :func:`_coverage_spans`,
    computed only when the caller passes ``coverage=True``;
    otherwise None), or ``None`` when any
    outline edge cannot be fitted -- the estimator is
    all-or-nothing, because every span is an extent over all
    fitted corners, and a silently substituted outline corner
    would reintroduce exactly the corner dependence this
    estimator removes.

    Formulation.  For each outline edge, take the footprint
    points in the slab along the edge (their coordinate along
    the edge within the edge's extent, widened slightly),
    restrict to the band near the edge (the top quartile of the
    signed distances across the edge within the slab), and
    slice the band into ``EDGE_LINE_SLICES`` bins over the
    central 90 percent of the band's own extent along the edge.
    In each bin, estimate the edge's position across the edge
    from the outermost points: samples of a surface that ends
    at a boundary under-report the boundary, the largest by
    about one top gap, so the estimate is the largest signed
    distance plus half the gap to the second largest -- the
    midpoint of the interval the boundary must lie in for a
    regular sampling lattice, and within half a top gap of the
    boundary for uniform random samples.  Fit a robust straight
    line to the per-bin estimates along the edge (a symmetric
    MAD-trimmed round, then asymmetric envelope rounds --
    below).  Adjacent fitted lines intersect at the fitted
    corners.

    The line fit is deliberately asymmetric after its first
    round: a gate (or any outline-based selection) that cuts
    into the footprint truncates the affected bins' estimates
    *below* the true edge line, never above it, so the final
    rounds refit on the bins with the largest residuals -- the
    least truncated ones -- rather than averaging cut and
    uncut bins into a line that sits inside the object
    (measured on the full-run pipeline mesh: the symmetric fit
    put the fitted front and hinge lines at a 15.9-unit depth
    extent, where the true span is 19.0 units and the
    widest-gated trimmed extent reaches 19.6).  Foreign points
    beyond an edge bias bins the other way, and the same
    selection prefers them; that is the accepted trade in
    warp-aware mode, where the surface selection has already
    removed most foreign points, and it is why the trimmed
    extents -- which make the opposite trade -- stay the
    reported spans in planar mode.

    The bins are anchored to the band points' own extent along
    the edge, not to the outline's: the outline's corner samples
    can sit a measurable distance from the footprint in the
    measurement plane (iteration 4's displaced corner
    projections), which shifts an outline edge's line and slab
    but not its direction, and the fitted offset absorbs the
    shift.  Points are *not* assigned to their nearest outline
    edge -- under a displaced outline that assignment starves
    the short edges (measured on the contaminated synthetic
    rectangle: one edge received 98 of 5,848 points and the
    estimator had to decline).  A fitted edge whose slope
    against the outline direction exceeds
    ``EDGE_LINE_MAX_SLOPE`` is not an edge line at all -- the
    fit has tracked a different surface -- and the estimator
    declines rather than report it.

    Failure assumptions, stated plainly: the object's edges are
    straight in the measurement plane (a curved or chamfered
    edge is fitted as its chord); the footprint points reach
    the true edge along most of each edge's central length (an
    edge occluded or missing along most of its length leaves
    too few usable bins and the estimator declines, returning
    None); foreign points lying on the fitted surface just
    beyond an edge, if dense along the whole edge, would pull
    that edge's line outward -- the outline and the surface
    selection are the only defences, as everywhere in the
    footprint method, and sparse foreign points are trimmed by
    the robust fit.
    """
    proj = np.asarray(proj, dtype=float)
    outline = np.asarray(outline2d, dtype=float)
    n = len(outline)
    if len(proj) < EDGE_LINE_MIN_POINTS or n < 3:
        return None
    centroid = _polygon_centroid_2d(outline)
    lines = []
    edge_fits = []
    edge_data = []
    for e in range(n):
        a = outline[e]
        b = outline[(e + 1) % n]
        ab = b - a
        length = float(np.linalg.norm(ab))
        if length <= 0:
            return None
        d = ab / length
        nrm = np.array([d[1], -d[0]])
        if float(nrm @ (0.5 * (a + b) - centroid)) < 0:
            nrm = -nrm
        t = (proj - a) @ d
        s = (proj - a) @ nrm
        keep = (t >= -0.05 * length) & (t <= 1.05 * length)
        t, s = t[keep], s[keep]
        if len(t) < EDGE_LINE_MIN_POINTS:
            return None
        band = s >= float(np.quantile(s, 0.75))
        t_b, s_b = t[band], s[band]
        if len(t_b) < EDGE_LINE_MIN_POINTS:
            return None
        t_lo = float(np.quantile(t_b, 0.02))
        t_hi = float(np.quantile(t_b, 0.98))
        if t_hi - t_lo < 0.3 * length:
            return None
        mid = 0.5 * (t_lo + t_hi)
        half = 0.45 * (t_hi - t_lo)
        bounds = np.linspace(mid - half, mid + half,
                             EDGE_LINE_SLICES + 1)
        est_t, est_s = [], []
        slice_recs = []
        for k in range(EDGE_LINE_SLICES):
            lo_b, hi_b = bounds[k], bounds[k + 1]
            if k == EDGE_LINE_SLICES - 1:
                m = (t_b >= lo_b) & (t_b <= hi_b)
            else:
                m = (t_b >= lo_b) & (t_b < hi_b)
            ss = np.sort(s_b[m])[::-1]
            if len(ss) < 3:
                slice_recs.append({"t_lo": float(lo_b),
                                   "t_hi": float(hi_b),
                                   "t_c": 0.5 * (lo_b + hi_b),
                                   "est_s": None})
                continue
            est_t.append(0.5 * (lo_b + hi_b))
            est_s.append(float(ss[0] + 0.5 * (ss[0] - ss[1])))
            slice_recs.append({"t_lo": float(lo_b),
                               "t_hi": float(hi_b),
                               "t_c": 0.5 * (lo_b + hi_b),
                               "est_s": float(ss[0] + 0.5 * (ss[0] - ss[1]))})
        if len(est_t) < EDGE_LINE_MIN_SLICES:
            return None
        est_t = np.array(est_t)
        est_s = np.array(est_s)
        # Round 1: symmetric fit with a MAD trim, which removes
        # wild bins in both directions.  Rounds 2-3: refit on the
        # bins with the largest residuals -- gate-truncated bins
        # sit below the true edge line, so the least-truncated
        # bins are the top ones (see the docstring).
        alpha = beta = 0.0
        tt_, ss_ = est_t, est_s
        design = np.stack([np.ones_like(tt_), tt_], axis=1)
        sol, *_ = np.linalg.lstsq(design, ss_, rcond=None)
        alpha, beta = float(sol[0]), float(sol[1])
        resid = ss_ - (alpha + beta * tt_)
        mad = (float(np.median(np.abs(resid - np.median(resid))))
               * 1.4826)
        keep_r = np.abs(resid) < max(3.0 * mad, 1e-12)
        if (int(keep_r.sum()) >= EDGE_LINE_MIN_SLICES
                and not bool(keep_r.all())):
            tt_, ss_ = tt_[keep_r], ss_[keep_r]
        for _ in range(2):
            design = np.stack([np.ones_like(tt_), tt_], axis=1)
            sol, *_ = np.linalg.lstsq(design, ss_, rcond=None)
            alpha, beta = float(sol[0]), float(sol[1])
            resid_all = est_s - (alpha + beta * est_t)
            keep_n = max(EDGE_LINE_MIN_SLICES,
                         int(np.ceil(0.55 * len(est_t))))
            order = np.argsort(resid_all)[::-1][:keep_n]
            new_t, new_s = est_t[order], est_s[order]
            if len(new_t) == len(tt_) and bool(
                    (np.sort(new_t) == np.sort(tt_)).all()):
                tt_, ss_ = new_t, new_s
                break
            tt_, ss_ = new_t, new_s
        if abs(beta) > EDGE_LINE_MAX_SLOPE:
            return None
        direction = d + beta * nrm
        line_n = np.array([direction[1], -direction[0]])
        if float(line_n @ nrm) < 0:
            line_n = -line_n
        line_k = float(line_n @ (a + alpha * nrm))
        lines.append((line_n, line_k))
        edge_fits.append({
            "edge": [int(e), int((e + 1) % n)],
            "offset": alpha,
            "slope": beta,
            "slices_used": int(len(tt_)),
            "points": int(len(t)),
        })
        beta_detrend = float(np.clip(beta, -COVERAGE_DETREND_MAX_SLOPE,
                                     COVERAGE_DETREND_MAX_SLOPE))
        for rec in slice_recs:
            if rec["est_s"] is None:
                rec["resid"] = None
                rec["val"] = None
            else:
                rec["resid"] = float(rec["est_s"]
                                     - (alpha + beta * rec["t_c"]))
                rec["val"] = float(rec["est_s"]
                                   - beta_detrend * rec["t_c"])
        edge_data.append({
            "line_n": line_n, "line_k": line_k, "a": a, "d": d,
            "nrm": nrm, "slices": slice_recs,
        })
    corners_fit = []
    for i in range(n):
        m1, k1 = lines[i - 1]
        m2, k2 = lines[i]
        mat = np.stack([m1, m2])
        det = float(np.linalg.det(mat))
        scale = float(np.linalg.norm(m1) * np.linalg.norm(m2))
        if scale <= 0 or abs(det) < 1e-6 * scale:
            return None
        corners_fit.append(np.linalg.solve(mat, np.array([k1, k2])))
    corners_fit = np.array(corners_fit)
    spans = []
    for axis in span_axes:
        axis = np.asarray(axis, dtype=float)
        norm = float(np.linalg.norm(axis))
        if norm <= 0:
            return None
        vals = corners_fit @ (axis / norm)
        spans.append(float(vals.max() - vals.min()))
    mean_span = float(np.mean(spans))
    # Bent-edge diagnostic (iteration 13).  Each edge fit also
    # reports how far its own slice boundary estimates scatter
    # around the fitted line: ``slice_resid_rms`` (and
    # ``slice_resid_rms_rel``, relative to the mean span),
    # ``slice_est_range`` (the estimates' full range), and
    # ``bent_edge``, set when the relative RMS exceeds
    # BENT_EDGE_RESID_REL.  The full-run pipeline mesh's side
    # edge [3, 0] is the measured case behind this: its slice
    # estimates are stepped (+0.5 at both ends, -1.25 over the
    # back third, -6.9 over a middle stretch -- the mesh's own
    # vertices and face centroids reproduce the same plateaus,
    # so the reconstruction's boundary is genuinely not
    # straight there), its fitted line necessarily sits about
    # 1.6 units above the recessed middle plateaus, and its
    # width-axis coverage support collapses for exactly that
    # reason.  The envelope rounds move that edge's line by
    # only about 0.02 of offset from the symmetric fit, and
    # slab-wide estimates equal the band's in every slice, so
    # neither the fitter nor the band selection is the cause
    # and no fitter change follows: the flag is diagnostic
    # only and changes no span, support count or policy.  The
    # threshold sits between the straight edges on record
    # (relative RMS at most 0.019: the synthetic fixtures at
    # 0.002-0.007, the LiDAR frames' edges at 0.003-0.019) and
    # the bent or torn ones (at least 0.068: the trapezoid
    # fixture's torn edge at 0.074, the full-run mesh's two
    # side edges and its torn front edge at 0.068-0.167).
    for fit, ed in zip(edge_fits, edge_data):
        resids = [rec["resid"] for rec in ed["slices"]
                  if rec["resid"] is not None]
        ests = [rec["est_s"] for rec in ed["slices"]
                if rec["est_s"] is not None]
        rms = (float(np.sqrt(np.mean(np.square(resids))))
               if resids else None)
        fit["slice_resid_rms"] = rms
        fit["slice_resid_rms_rel"] = (
            float(rms / mean_span)
            if rms is not None and mean_span > 0 else None)
        fit["slice_est_range"] = (
            float(max(ests) - min(ests)) if len(ests) >= 2 else None)
        fit["bent_edge"] = bool(
            fit["slice_resid_rms_rel"] is not None
            and fit["slice_resid_rms_rel"] > BENT_EDGE_RESID_REL)
    coverage_spans = None
    if coverage:
        coverage_spans = _coverage_spans(
            edge_data, corners_fit, span_axes, mean_span)
        if coverage_spans is not None:
            for fit, cov in zip(edge_fits, _edge_support_counts(
                    edge_data, mean_span)):
                fit["slices_supported"] = cov
    return {"spans": spans, "corners": corners_fit,
            "edge_fits": edge_fits, "coverage": coverage_spans}


def _edge_support_counts(edge_data, mean_span):
    """Per-edge count of slices passing the coverage support test."""
    counts = []
    for ed in edge_data:
        vals = [rec["val"] for rec in ed["slices"]
                if rec["est_s"] is not None]
        if not vals:
            counts.append(0)
            continue
        env_ref = float(np.quantile(vals, COVERAGE_ENV_QUANTILE))
        counts.append(int(sum(
            1 for rec in ed["slices"]
            if _slice_supported(rec, env_ref, mean_span))))
    return counts


def _slice_supported(rec, env_ref, mean_span):
    """Whether one edge slice genuinely supports its fitted line.

    The combined test of the coverage section header: the
    slice's boundary estimate sits within the residual band
    around the fitted line (not truncated below it, not foreign
    above it) and reaches the edge's envelope level (its
    slope-detrended estimate within COVERAGE_ENV_DROP of the
    edge's top-decile detrended level, ``env_ref``).
    """
    if rec["est_s"] is None:
        return False
    if not (-COVERAGE_RESID_LO * mean_span <= rec["resid"]
            <= COVERAGE_RESID_HI * mean_span):
        return False
    return rec["val"] >= env_ref - COVERAGE_ENV_DROP * mean_span


def _coverage_spans(edge_data, corners, span_axes, mean_span):
    """Coverage-supported spans from fitted edge lines.

    For each span axis, sample cross-sections of the fitted
    outline on a grid over the fitted corners' range along the
    axis's perpendicular: at each grid position the section
    crosses two outline edges, and the separation is the
    distance between those edges' fitted lines along the axis.
    A position is supported when both crossed edges have a
    supporting slice (see :func:`_slice_supported`) whose
    along-perpendicular interval covers it.  Returns a list,
    one entry per axis, of ``{"span": ..., "support": ...}``:
    the median separation over the supported positions (None
    when too few positions are supported) and the supported
    fraction of the full range.  Returns None when the fitted
    outline is not convex -- a concave outline's
    cross-sections are not single intervals and the
    construction does not apply.  See the coverage section
    header for the measured basis.
    """
    corners = np.asarray(corners, dtype=float)
    n = len(corners)
    turns = []
    for i in range(n):
        e1 = corners[(i + 1) % n] - corners[i]
        e2 = corners[(i + 2) % n] - corners[(i + 1) % n]
        turns.append(float(e1[0] * e2[1] - e1[1] * e2[0]))
    turns = np.array(turns)
    scale = float(np.max(np.abs(corners))) if len(corners) else 0.0
    if np.any(turns > 1e-9 * max(scale, 1.0)) and np.any(
            turns < -1e-9 * max(scale, 1.0)):
        return None
    out = []
    for axis in span_axes:
        axis = np.asarray(axis, dtype=float)
        axis = axis / float(np.linalg.norm(axis))
        perp = np.array([-axis[1], axis[0]])
        sup = []
        for ed in edge_data:
            vals = [rec["val"] for rec in ed["slices"]
                    if rec["est_s"] is not None]
            env_ref = (float(np.quantile(vals, COVERAGE_ENV_QUANTILE))
                       if vals else None)
            ivs = []
            if env_ref is not None:
                for rec in ed["slices"]:
                    if not _slice_supported(rec, env_ref, mean_span):
                        continue
                    p_est = (ed["a"] + rec["t_c"] * ed["d"]
                             + rec["est_s"] * ed["nrm"])
                    pc = float(p_est @ perp)
                    hw = (0.5 * (rec["t_hi"] - rec["t_lo"])
                          * abs(float(ed["d"] @ perp)))
                    ivs.append((pc - hw, pc + hw))
            sup.append(ivs)
        cp = corners @ perp
        grid = np.linspace(float(cp.min()), float(cp.max()),
                           COVERAGE_GRID)
        seps = []
        n_supported = 0
        for p in grid:
            crossed = []
            for e in range(n):
                c0, c1 = cp[e], cp[(e + 1) % n]
                if c0 == c1:
                    continue
                if (c0 - p) * (c1 - p) <= 0:
                    crossed.append(e)
            if len(crossed) != 2:
                continue
            ws = []
            for e in crossed:
                nn = edge_data[e]["line_n"]
                denom = float(nn @ axis)
                if abs(denom) < 1e-9:
                    ws = None
                    break
                ws.append((edge_data[e]["line_k"]
                           - p * float(nn @ perp)) / denom)
            if ws is None:
                continue
            if all(any(a_ <= p <= b_ for a_, b_ in sup[e])
                   for e in crossed):
                n_supported += 1
                seps.append(abs(ws[1] - ws[0]))
        support = n_supported / len(grid)
        span = (float(np.median(seps))
                if n_supported >= COVERAGE_MIN_POINTS else None)
        out.append({"span": span, "support": float(support)})
    return out


def _pick_estimator_spans(estimator, warp_mode, trimmed, edge_line,
                          arc_trimmed=None, coverage=None):
    """Choose the reported spans between the span estimators.

    Returns ``(spans, estimator_name)``.  An explicit
    ``estimator`` ("edge-line", "trimmed", "arc-trimmed" or
    "coverage") wins; the default policy (``None``) reports
    the coverage spans in warp-aware mode where they are
    admitted (per axis over the support floor, the edge-line
    span as the per-axis fallback -- iteration 12's measured
    policy, see the coverage section header), else the
    edge-line spans in warp-aware mode -- where the outline
    gate clips the trimmed extents (iteration 8's +9.6
    percent bias) -- and the trimmed spans in planar mode,
    where they are the validated ones.  The arc-corrected
    trimmed spans (iteration 11) are never the default: on
    the full-run pipeline mesh they agree with each other
    more tightly than the edge-line spans but solve less
    accurately (see :func:`_arc_corrected_spans`).  When the
    requested estimator is unavailable -- the edge-line
    estimator declined, or the arc-corrected spans do not
    exist outside warp-aware mode -- the trimmed spans are
    reported either way.
    """
    if estimator is not None and estimator not in (
            "edge-line", "trimmed", "arc-trimmed", "coverage"):
        raise ValueError(
            f"unknown estimator {estimator!r}: expected "
            "'edge-line', 'trimmed', 'arc-trimmed' or 'coverage'")
    if estimator == "trimmed":
        return trimmed, "trimmed"
    if estimator == "edge-line":
        if edge_line is not None:
            return edge_line["spans"], "edge-line"
        return trimmed, "trimmed"
    if estimator == "arc-trimmed":
        if arc_trimmed is not None:
            return list(arc_trimmed), "arc-trimmed"
        return trimmed, "trimmed"
    if estimator == "coverage" or (
            estimator is None and warp_mode == "warp-aware"):
        spans, used = _coverage_pick(coverage, edge_line, trimmed)
        if used:
            return spans, "coverage"
        if estimator == "coverage":
            return spans, ("edge-line" if edge_line is not None
                           else "trimmed")
    if warp_mode == "warp-aware" and edge_line is not None:
        return edge_line["spans"], "edge-line"
    return trimmed, "trimmed"


def _coverage_pick(coverage, edge_line, trimmed):
    """Per-axis coverage spans with edge-line / trimmed fallback.

    An axis takes its coverage span when one was computed and
    its support fraction clears COVERAGE_MIN_SUPPORT;
    otherwise it falls back to the edge-line span (or the
    trimmed span when the edge-line estimator declined).
    Returns ``(spans, used_coverage)``.
    """
    spans = []
    used = False
    for i in range(len(trimmed)):
        cov = coverage[i] if coverage is not None else None
        if (cov is not None and cov["span"] is not None
                and cov["support"] >= COVERAGE_MIN_SUPPORT):
            spans.append(cov["span"])
            used = True
        elif edge_line is not None:
            spans.append(edge_line["spans"][i])
        else:
            spans.append(trimmed[i])
    return spans, used


def _low_coverage_support(coverage):
    """(flag, reason) for coverage support below the warn floor.

    ``coverage`` is the per-axis list from
    :func:`_coverage_spans` (or None).  The flag fires when any
    axis's support fraction is under COVERAGE_SUPPORT_WARN --
    on the measured cases that is exactly the full-run
    pipeline mesh (0.005 / 0.090), never the LiDAR maps or the
    synthetic fixtures (minimum 0.321).
    """
    if coverage is None:
        return False, None
    low = [(i, cov["support"]) for i, cov in enumerate(coverage)
           if cov["support"] < COVERAGE_SUPPORT_WARN]
    if not low:
        return False, None
    detail = ", ".join(f"axis {i} support {s:.3f}" for i, s in low)
    return True, (
        f"coverage support is low ({detail}; warning threshold "
        f"{COVERAGE_SUPPORT_WARN}): over most of the span's range "
        "the opposite edge lines do not both rest on genuine "
        "boundary slices -- part of an edge is missing or "
        "truncated -- so the support fraction, not just the "
        "span value, should be trusted accordingly")


def _footprint_core(region_points, outline2d, origin, normal, basis_u,
                    basis_v, *, tol, trim, expand, edges,
                    pre_filtered=False, residual_std=None,
                    fit_distances=None, fit_samples=None,
                    warp_aware=None, estimator=None):
    """Shared footprint measurement on candidate points.

    Keeps the points that lie within ``tol`` of the fitted plane and
    project inside the outline expanded by ``expand`` about its area
    centroid, then reports, per requested edge, the ``trim``-quantile
    range of the projections along that edge's in-plane axis.  With
    ``pre_filtered`` the caller has already restricted the points to
    the expanded outline in its own (exact) coordinate space, and the
    in-plane inside test -- whose outline comes from sampled corner
    points that silhouette contamination can pull inward -- is
    skipped.
    """
    region = np.asarray(region_points, dtype=float)
    region = region[np.all(np.isfinite(region), axis=1)]
    if len(region) < 50:
        raise ValueError("too few candidate points in the outline region")
    on_plane = region[np.abs((region - origin) @ normal) < tol]
    if len(on_plane) < 50:
        raise ValueError("too few on-plane points in the outline region")
    proj = np.stack([(on_plane - origin) @ basis_u,
                     (on_plane - origin) @ basis_v], axis=1)
    if not pre_filtered:
        centroid = _polygon_centroid_2d(outline2d)
        expanded = centroid + (outline2d - centroid) * (1.0 + expand)
        keep = _points_in_polygon(proj[:, 0], proj[:, 1], expanded)
        proj = proj[keep]
    if len(proj) < 50:
        raise ValueError("too few on-plane points inside the outline")
    def _spans_of(proj_arr):
        out = []
        for i, j in edges:
            axis = outline2d[j] - outline2d[i]
            length = float(np.linalg.norm(axis))
            if length <= 0:
                raise ValueError("degenerate outline edge")
            vals = proj_arr @ (axis / length)
            out.append(float(np.quantile(vals, 1.0 - trim)
                             - np.quantile(vals, trim)))
        return out

    spans = _spans_of(proj)
    diagnostic = None
    if residual_std is not None:
        diagnostic = _outline_diagnostic(
            residual_std, float(np.mean(spans)), fit_distances, tol)
    warp_info, warp_coeffs = None, None
    if fit_samples is not None and residual_std is not None:
        warp_info, warp_coeffs = _warp_analysis(
            fit_samples, origin, normal, basis_u, basis_v, outline2d,
            float(np.mean(spans)))
    warp_mode = "planar"
    spans_planar = None
    used_points = int(len(proj))
    trimmed = spans
    arc_trimmed = None
    arc_factors = None
    active_proj = proj
    edge_proj = proj
    if warp_coeffs is not None and (
            warp_aware is True
            or (warp_aware is None and warp_info["suspect_warp"])):
        warp_spans, warp_count, warp_proj = _warp_aware_spans(
            region, origin, normal, basis_u, basis_v, outline2d,
            warp_coeffs, tol, trim, edges)
        if warp_spans is not None:
            spans_planar = spans
            trimmed = warp_spans
            directions = []
            for i, j in edges:
                axis = outline2d[j] - outline2d[i]
                directions.append(
                    axis / float(np.linalg.norm(axis)))
            arc_trimmed, arc_factors = _arc_corrected_spans(
                warp_coeffs, outline2d, directions, trimmed)
            active_proj = warp_proj
            used_points = warp_count
            warp_mode = "warp-aware"
            _el_spans, _el_count, edge_proj_wide = _warp_aware_spans(
                region, origin, normal, basis_u, basis_v, outline2d,
                warp_coeffs, tol, trim, edges,
                gate_expand=EDGE_LINE_GATE_EXPAND)
            if edge_proj_wide is not None:
                edge_proj = edge_proj_wide
    edge_line = _edge_line_spans(
        edge_proj, outline2d,
        [outline2d[j] - outline2d[i] for i, j in edges])
    coverage = (edge_line["coverage"]
                if edge_line is not None else None)
    spans, estimator_name = _pick_estimator_spans(
        estimator, warp_mode, trimmed, edge_line,
        arc_trimmed=arc_trimmed, coverage=coverage)
    result = {
        "spans": spans,
        "spans_trimmed": trimmed,
        "spans_edge_line": (edge_line["spans"]
                            if edge_line is not None else None),
        "spans_coverage": ([cov["span"] for cov in coverage]
                           if coverage is not None else None),
        "coverage_support": ([cov["support"] for cov in coverage]
                             if coverage is not None else None),
        "spans_arc_trimmed": arc_trimmed,
        "arc_chord_factors": arc_factors,
        "estimator": estimator_name,
        "edge_line_corners": (edge_line["corners"].tolist()
                              if edge_line is not None else None),
        "edge_line_fits": (edge_line["edge_fits"]
                           if edge_line is not None else None),
        "edges": [list(e) for e in edges],
        "span_a": spans[0],
        "span_b": spans[1] if len(spans) > 1 else None,
        "region_points": int(len(region)),
        "on_plane_points": used_points,
        "plane_tol": float(tol),
        "warp_mode": warp_mode,
    }
    if diagnostic is not None:
        result.update(diagnostic)
    if warp_info is not None:
        result.update(warp_info)
    if spans_planar is not None:
        result["spans_planar"] = spans_planar
    return result


def polygon_spans_from_point_map(
    point_map,
    corners,
    *,
    expand: float = 0.12,
    tol_frac: float = 0.025,
    trim: float = 0.001,
    inset: float = 0.10,
    edges=None,
    warp_aware: bool | None = None,
    estimator: str | None = None,
) -> dict:
    """Measure per-edge spans of a planar polygonal ruler on a point map.

    ``corners`` are (x, y) pixel coordinates in perimeter order, at
    least three.  The ruler's plane is fitted robustly from the map
    points inside the outline eroded by ``inset`` of the outline's
    smaller bounding-box side (so silhouette blends at the boundary
    stay out of the fit), then the footprint core measures the extent
    of the on-plane points inside the expanded outline along each
    requested edge's axis (all adjacent edge pairs by default).

    Returns the footprint core's dict plus ``raw_edges`` (the
    corner-to-corner chord lengths, for comparison) and
    ``plane_residual_std``.  The core's dict carries the span
    estimators (``spans_trimmed``, ``spans_edge_line`` and, in
    warp-aware mode, ``spans_arc_trimmed`` with their
    ``arc_chord_factors``) and ``estimator``, the one the
    reported ``spans`` came from -- see
    :func:`_edge_line_spans` for the policy; the ``estimator``
    argument ("edge-line", "trimmed" or "arc-trimmed")
    overrides it.
    """
    arr = np.asarray(point_map, dtype=float)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("point_map must have shape (H, W, 3)")
    poly_px = np.array([np.asarray(c, dtype=float) for c in corners])
    n = len(poly_px)
    if n < 3:
        raise ValueError("corners must contain at least three (x, y) points")
    edge_list = _resolve_edges(edges, n)
    corner_points = []
    corner_substitutions = []
    for index, c in enumerate(poly_px):
        point, sub_px = _corner_point(arr, tuple(c))
        corner_points.append(point)
        if sub_px is not None:
            corner_substitutions.append(
                {"corner": index, "distance_px": sub_px})
    raw_edges = [float(np.linalg.norm(corner_points[j] - corner_points[i]))
                 for i, j in edge_list]

    ys, xs = np.mgrid[0:arr.shape[0], 0:arr.shape[1]]
    flat_x = xs.ravel().astype(float)
    flat_y = ys.ravel().astype(float)
    inside = _points_in_polygon(flat_x, flat_y, poly_px).reshape(arr.shape[:2])

    # Erode the inside mask by k pixels (exact box erosion through an
    # integral image) so the plane fit never sees silhouette blends.
    span_px = min(poly_px[:, 0].max() - poly_px[:, 0].min(),
                  poly_px[:, 1].max() - poly_px[:, 1].min())
    k = max(1, int(round(inset * float(span_px))))
    h, w = inside.shape
    integral = np.pad(inside.astype(np.int64),
                      ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    y0 = np.clip(np.arange(h) - k, 0, h)
    y1 = np.clip(np.arange(h) + k + 1, 0, h)
    x0 = np.clip(np.arange(w) - k, 0, w)
    x1 = np.clip(np.arange(w) + k + 1, 0, w)
    sums = (integral[np.ix_(y1, x1)] - integral[np.ix_(y0, x1)]
            - integral[np.ix_(y1, x0)] + integral[np.ix_(y0, x0)])
    areas = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    eroded = inside & (sums == areas)
    fit_mask = eroded if int(eroded.sum()) >= 50 else inside
    samples = arr[fit_mask]
    samples = samples[np.all(np.isfinite(samples), axis=1)]
    if len(samples) > 4000:
        samples = samples[:: int(np.ceil(len(samples) / 4000))]
    origin, normal, residual_std = _robust_plane_fit(samples)

    basis_u = corner_points[1] - corner_points[0]
    basis_u = basis_u - normal * float(np.dot(basis_u, normal))
    norm_u = float(np.linalg.norm(basis_u))
    if norm_u <= 0:
        raise ValueError("the first two corners do not define a plane axis")
    basis_u = basis_u / norm_u
    basis_v = np.cross(normal, basis_u)
    outline2d = np.stack([(np.array(corner_points) - origin) @ basis_u,
                          (np.array(corner_points) - origin) @ basis_v],
                         axis=1)
    centroid_px = _polygon_centroid_2d(poly_px)
    expanded_px = centroid_px + (poly_px - centroid_px) * (1.0 + expand)
    region_mask = _points_in_polygon(flat_x, flat_y,
                                     expanded_px).reshape(arr.shape[:2])
    tol = tol_frac * float(np.mean(raw_edges))
    fit_distances = np.abs((samples - origin) @ normal)
    result = _footprint_core(arr[region_mask], outline2d, origin, normal,
                             basis_u, basis_v, tol=tol, trim=trim,
                             expand=expand, edges=edge_list,
                             pre_filtered=True, residual_std=residual_std,
                             fit_distances=fit_distances,
                             fit_samples=samples, warp_aware=warp_aware,
                             estimator=estimator)
    result["raw_edges"] = raw_edges
    result["plane_residual_std"] = float(residual_std)
    result["corner_substitutions"] = corner_substitutions
    return result


def polygon_spans_from_points(
    points,
    corners,
    *,
    expand: float = 0.12,
    tol_frac: float = 0.025,
    trim: float = 0.001,
    fit_radius_frac: float = 0.30,
    edges=None,
    warp_aware: bool | None = None,
    estimator: str | None = None,
) -> dict:
    """Measure per-edge spans of a planar polygonal ruler in a point cloud.

    The cloud variant of the footprint method, for unstructured
    points such as the vertices of a reconstructed PLY scene.
    ``corners`` are (x, y, z) points near the ruler's outline corners
    in perimeter order (at least three).  The ruler's plane is fitted
    robustly from the cloud points near the outline -- within
    ``fit_radius_frac`` of the mean raw edge length of any corner or
    outline edge segment -- then the footprint core measures the
    extent of the on-plane points inside the expanded outline along
    each requested edge's axis (all adjacent edge pairs by default).

    Returns the footprint core's dict plus ``raw_edges`` (the
    corner-to-corner chord lengths, for comparison) and
    ``plane_residual_std``.  The span estimators are reported
    (``spans_trimmed`` / ``spans_edge_line`` /
    ``spans_arc_trimmed`` / ``estimator``), as in
    :func:`polygon_spans_from_point_map`.
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    corner_arr = np.array([np.asarray(c, dtype=float) for c in corners])
    n = len(corner_arr)
    if n < 3:
        raise ValueError(
            "corners must contain at least three (x, y, z) points")
    edge_list = _resolve_edges(edges, n)
    raw_edges = [float(np.linalg.norm(corner_arr[j] - corner_arr[i]))
                 for i, j in edge_list]
    mean_edge = float(np.mean(raw_edges))
    radius = fit_radius_frac * mean_edge

    # Distance from every point to the nearest outline feature
    # (corner or edge segment) selects the plane-fit candidates.
    d2_min = np.full(len(pts), np.inf)
    for i in range(n):
        a = corner_arr[i]
        b = corner_arr[(i + 1) % n]
        ab = b - a
        denom = float(ab @ ab)
        if denom > 0:
            tt = np.clip(((pts - a) @ ab) / denom, 0.0, 1.0)
        else:
            tt = np.zeros(len(pts))
        closest = a + tt[:, None] * ab
        d2_min = np.minimum(d2_min, np.sum((pts - closest) ** 2, axis=1))
    fit_points = pts[d2_min < radius ** 2]
    if len(fit_points) < 10:
        order = np.argsort(d2_min)
        fit_points = pts[order[: max(64, 4 * n)]]
    if len(fit_points) > 20000:
        fit_points = fit_points[:: int(np.ceil(len(fit_points) / 20000))]
    fit_set = np.concatenate([corner_arr, fit_points])
    origin, normal, residual_std = _robust_plane_fit(fit_set)

    basis_u = corner_arr[1] - corner_arr[0]
    basis_u = basis_u - normal * float(np.dot(basis_u, normal))
    norm_u = float(np.linalg.norm(basis_u))
    if norm_u <= 0:
        raise ValueError("the first two corners do not define a plane axis")
    basis_u = basis_u / norm_u
    basis_v = np.cross(normal, basis_u)
    outline2d = np.stack([(corner_arr - origin) @ basis_u,
                           (corner_arr - origin) @ basis_v], axis=1)
    tol = tol_frac * mean_edge
    fit_distances = np.abs((fit_set - origin) @ normal)
    result = _footprint_core(pts, outline2d, origin, normal, basis_u,
                             basis_v, tol=tol, trim=trim, expand=expand,
                             edges=edge_list, residual_std=residual_std,
                             fit_distances=fit_distances,
                             fit_samples=fit_set, warp_aware=warp_aware,
                             estimator=estimator)
    result["raw_edges"] = raw_edges
    result["plane_residual_std"] = float(residual_std)
    return result


def load_ply_points(path: str) -> np.ndarray:
    """Load a PLY file's vertex positions as an (N, 3) float array.

    Supports ascii and binary (little- or big-endian) PLY with scalar
    vertex properties -- the layouts written by Open3D, COLMAP
    exporters, Gaussian-splatting trainers and this repository's own
    pipeline.  Face elements, when present, are ignored.  The vertex
    element must be the first element in the file, the layout every
    writer above produces.
    """
    with open(path, "rb") as fh:
        raw = fh.read()
    header_end = raw.find(b"end_header")
    if header_end < 0:
        raise ValueError("not a PLY file (no end_header)")
    header = raw[:header_end].decode("ascii", errors="strict")
    body_start = header_end + len(b"end_header")
    if raw[body_start:body_start + 1] == b"\r":
        body_start += 1
    if raw[body_start:body_start + 1] == b"\n":
        body_start += 1
    body = raw[body_start:]

    fmt = None
    vertex_count = None
    properties: list[tuple[str, str]] = []
    first_element = True
    in_vertex = False
    for line in header.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            in_vertex = first_element and parts[1] == "vertex"
            first_element = False
            if in_vertex:
                vertex_count = int(parts[2])
        elif parts[0] == "property" and in_vertex:
            if parts[1] == "list":
                raise ValueError(
                    "PLY vertex list properties are not supported")
            properties.append((parts[1], parts[2]))
    if vertex_count is None:
        raise ValueError("PLY vertex element must come first and exist")
    names = [name for _, name in properties]
    for axis in ("x", "y", "z"):
        if axis not in names:
            raise ValueError(f"PLY vertex element has no {axis!r} property")

    if fmt == "ascii":
        lines = body.decode("ascii").splitlines()
        out = np.empty((vertex_count, 3))
        xi, yi, zi = names.index("x"), names.index("y"), names.index("z")
        for i in range(vertex_count):
            values = lines[i].split()
            out[i] = (float(values[xi]), float(values[yi]),
                      float(values[zi]))
        return out
    if fmt not in ("binary_little_endian", "binary_big_endian"):
        raise ValueError(f"unsupported PLY format {fmt!r}")
    endian = "<" if fmt == "binary_little_endian" else ">"
    dtype = np.dtype([(name, endian + _PLY_TYPES[t][0])
                      for t, name in properties])
    arr = np.frombuffer(body, dtype=dtype, count=vertex_count)
    return np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(float)


# ---------------------------------------------------------------------------
# PLY scaling
# ---------------------------------------------------------------------------

_PLY_TYPES = {
    "char": ("b", 1), "uchar": ("B", 1), "short": ("h", 2),
    "ushort": ("H", 2), "int": ("i", 4), "uint": ("I", 4),
    "float": ("f", 4), "double": ("d", 8),
    "int8": ("b", 1), "uint8": ("B", 1), "int16": ("h", 2),
    "uint16": ("H", 2), "int32": ("i", 4), "uint32": ("I", 4),
    "float32": ("f", 4), "float64": ("d", 8),
}


def scale_ply(input_path: str, output_path: str, scale: float) -> int:
    """Write a copy of a PLY file with vertex x/y/z multiplied by ``scale``.

    Supports ascii and binary_little_endian PLY with scalar vertex
    properties.  The input file is never modified.  Returns the vertex
    count.
    """
    with open(input_path, "rb") as fh:
        raw = fh.read()
    header_end = raw.find(b"end_header")
    if header_end < 0:
        raise ValueError("not a PLY file (no end_header)")
    header_bytes = raw[:header_end]
    header = header_bytes.decode("ascii", errors="strict")
    body_start = header_end + len(b"end_header")
    if raw[body_start:body_start + 1] == b"\r":
        body_start += 1
    if raw[body_start:body_start + 1] == b"\n":
        body_start += 1
    body = raw[body_start:]

    fmt = None
    vertex_count = None
    properties: list[tuple[str, str]] = []  # (type, name) scalar props of vertex
    in_vertex = False
    has_list_property = False
    for line in header.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                vertex_count = int(parts[2])
        elif parts[0] == "property" and in_vertex:
            if parts[1] == "list":
                has_list_property = True
            else:
                properties.append((parts[1], parts[2]))
    if vertex_count is None:
        raise ValueError("PLY has no vertex element")
    names = [name for _, name in properties]
    for axis in ("x", "y", "z"):
        if axis not in names:
            raise ValueError(f"PLY vertex element has no {axis!r} property")

    if fmt == "ascii":
        lines = body.decode("ascii").splitlines()
        out_lines = list(lines)
        for i in range(vertex_count):
            values = lines[i].split()
            for axis in ("x", "y", "z"):
                idx = names.index(axis)
                values[idx] = repr(float(values[idx]) * scale)
            out_lines[i] = " ".join(values)
        with open(output_path, "wb") as fh:
            fh.write(header_bytes + b"end_header\n")
            fh.write(("\n".join(out_lines) + "\n").encode("ascii"))
        return vertex_count

    if fmt != "binary_little_endian":
        raise ValueError(f"unsupported PLY format {fmt!r}")
    if has_list_property:
        raise ValueError("PLY vertex list properties are not supported")

    fmt_chars = "<" + "".join(_PLY_TYPES[t][0] for t, _ in properties)
    record_size = struct.calcsize(fmt_chars)
    out = bytearray(body)
    for i in range(vertex_count):
        offset = i * record_size
        record = list(struct.unpack_from(fmt_chars, body, offset))
        for axis in ("x", "y", "z"):
            idx = names.index(axis)
            record[idx] = record[idx] * scale
        struct.pack_into(fmt_chars, out, offset, *record)
    with open(output_path, "wb") as fh:
        fh.write(header_bytes + b"end_header\n")
        fh.write(bytes(out))
    return vertex_count


# ---------------------------------------------------------------------------
# Agent-facing web search and evidence store
#
# The primary workflow is agentic: an agent (for example Muse, through
# the MCP server in accidental_rulers_mcp.py) formulates ruler queries,
# calls web_search, reads fetched pages itself, confirms candidate sizes
# from extract_dimensions, and records the confirmed values with
# record_evidence.  The distribution builder then works only from that
# recorded, source-carrying evidence.  Nothing in this section asserts
# that a scraped number is true; confirmation is the agent's job.
# ---------------------------------------------------------------------------


def _search_wikipedia(query: str) -> list[dict]:
    results = []
    # Search-only (no page fetches), so a wide language sweep is cheap:
    # ten languages.  An agent adapts the query language to where the
    # evidence lives; this returns candidates in all of them.
    for lang in ("en", "de", "nl", "es", "it", "pt", "fr", "sv", "pl", "ja"):
        api = (
            f"https://{lang}.wikipedia.org/w/api.php?action=query&list=search"
            f"&srsearch={urllib.parse.quote_plus(query)}&srlimit=5&format=json"
        )
        try:
            data = json.loads(_http_get(api))
        except Exception:
            continue
        for hit in data.get("query", {}).get("search", [])[:4]:
            title = hit["title"]
            results.append({
                "title": title,
                "url": f"https://{lang}.wikipedia.org/wiki/"
                       + urllib.parse.quote(title.replace(" ", "_")),
                "snippet": re.sub(r"\s+", " ", _html_unescape(
                    re.sub("<[^>]+>", " ", hit.get("snippet", "")))).strip(),
                "backend": f"wikipedia-{lang}",
            })
    return results


def _search_gsmarena(query: str) -> list[dict]:
    results = []
    url = ("https://www.gsmarena.com/results.php3?sName="
           + urllib.parse.quote_plus(query))
    try:
        listing = _http_get(url)
    except Exception:
        return results
    seen = set()
    for href in re.findall(r'href="([a-z0-9_]+-\d+\.php)"', listing):
        if href in seen:
            continue
        seen.add(href)
        results.append({
            "title": href.rsplit("-", 1)[0].replace("_", " "),
            "url": "https://www.gsmarena.com/" + href,
            "snippet": "",
            "backend": "gsmarena",
        })
    return results[:5]


def _search_bing_rss(query: str) -> list[dict]:
    results = []
    url = ("https://www.bing.com/search?format=rss&mkt=en-US&q="
           + urllib.parse.quote_plus(query))
    try:
        feed = _http_get(url)
    except Exception:
        return results
    for title, link, desc in re.findall(
        r"<item><title>(.*?)</title><link>(.*?)</link><description>(.*?)</description>",
        feed, re.S,
    ):
        results.append({
            "title": _html_unescape(re.sub("<[^>]+>", "", title)).strip(),
            "url": _html_unescape(link.strip()),
            "snippet": _html_unescape(re.sub("<[^>]+>", "", desc)).strip(),
            "backend": "bing-rss",
        })
    return results[:8]


def _search_duckduckgo(query: str) -> list[dict]:
    results = []
    url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote_plus(query)
    try:
        listing = _http_get(url)
    except Exception:
        return results
    if "anomaly" in listing.lower() or "result__a" not in listing:
        return results
    for href, title in re.findall(
        r'class="result__a" href="([^"]+)"[^>]*>(.*?)</a>', listing, re.S
    )[:8]:
        href = _html_unescape(href)
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
        if "uddg" in qs:
            href = qs["uddg"][0]
        results.append({
            "title": _html_unescape(re.sub("<[^>]+>", "", title)).strip(),
            "url": href,
            "snippet": "",
            "backend": "duckduckgo",
        })
    return results


_SEARCH_BACKENDS = (_search_wikipedia, _search_gsmarena, _search_bing_rss,
                    _search_duckduckgo)


def web_search(query: str, backends=None) -> dict:
    """Search the free web (no API key) and return structured results.

    Returns ``{"query": ..., "results": [{title, url, snippet, backend}],
    "errors": [...]}``.  Backends are best-effort: a blocked or failed
    backend is reported in ``errors`` and the others still run.
    """
    results: list[dict] = []
    errors: list[str] = []
    seen_urls = set()
    for backend in (backends or _SEARCH_BACKENDS):
        try:
            found = backend(query)
        except Exception as exc:
            errors.append(f"{backend.__name__}: {exc}")
            continue
        if not found:
            errors.append(f"{backend.__name__}: no results")
        for item in found:
            if item["url"] not in seen_urls:
                seen_urls.add(item["url"])
                results.append(item)
    return {"query": query, "results": results, "errors": errors}


def fetch_page(url: str, max_chars: int = 60000) -> dict:
    """Fetch a web page and return its plain text for an agent to read."""
    text = html_to_text(_http_get(url))
    truncated = len(text) > max_chars
    return {
        "url": url,
        "text": text[:max_chars],
        "truncated": truncated,
        "chars": len(text),
    }


def _evidence_path(store_dir: str) -> str:
    return os.path.join(store_dir, "evidence.json")


def record_evidence(
    store_dir: str,
    object_name: str,
    dimension: str,
    value_m: float,
    source_url: str,
    note: str = "",
) -> dict:
    """Record one agent-confirmed size observation with its source.

    Evidence is append-only in ``<store_dir>/evidence.json``.  Only
    values a reader has confirmed against the source belong here; the
    extraction helper's raw candidates do not.
    """
    if value_m <= 0:
        raise ValueError("value_m must be positive")
    if not source_url:
        raise ValueError("a source URL is required for evidence")
    os.makedirs(store_dir, exist_ok=True)
    path = _evidence_path(store_dir)
    records = []
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                records = json.load(fh)
        except (OSError, json.JSONDecodeError):
            records = []
    record = {
        "object": object_name,
        "dimension": dimension,
        "value_m": float(value_m),
        "source_url": source_url,
        "note": note,
        "recorded_at": time.time(),
    }
    records.append(record)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=1)
    os.replace(tmp, path)
    return record


def list_evidence(
    store_dir: str, object_name: str | None = None, dimension: str | None = None
) -> list[dict]:
    path = _evidence_path(store_dir)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        records = json.load(fh)
    return [
        r for r in records
        if (object_name is None or r["object"] == object_name)
        and (dimension is None or r["dimension"] == dimension)
    ]


def distribution_from_evidence(
    store_dir: str, object_name: str, dimension: str
) -> SizeDistribution:
    """Build the log-space size distribution from recorded evidence.

    Values are clustered in log space (5 percent chain tolerance).
    One cluster: a narrow Student's t when the values agree, widening
    to a log-normal when they spread.  Several well-separated clusters
    (a product sold in discrete sizes): a mixture, with the primary
    (most-evidenced) component reported as the median.
    """
    records = list_evidence(store_dir, object_name, dimension)
    if not records:
        raise LookupFailure(
            f"no recorded evidence for {object_name!r} ({dimension}); "
            "search, fetch, extract and record evidence first"
        )
    ordered = sorted(records, key=lambda r: r["value_m"])
    clusters: list[list[dict]] = [[ordered[0]]]
    for record in ordered[1:]:
        # Anchored grouping (within 5 percent of the cluster's first
        # value), not chain grouping -- see _cluster_mentions.
        if math.log(record["value_m"] / clusters[-1][0]["value_m"]) <= math.log(1.05):
            clusters[-1].append(record)
        else:
            clusters.append([record])

    def cluster_stats(cluster):
        values = np.array([r["value_m"] for r in cluster], dtype=float)
        sources = sorted({r["source_url"] for r in cluster})
        spread = float(np.std(np.log(values))) if len(values) > 1 else 0.0
        if len(sources) >= 3:
            floor = 0.010
        elif len(sources) == 2:
            floor = 0.015
        else:
            floor = 0.025
        return {
            "median": float(np.median(values)),
            "sigma": max(spread, floor),
            "spread": spread,
            "sources": sources,
            "count": len(cluster),
        }

    stats = [cluster_stats(c) for c in clusters]
    stats.sort(key=lambda s: (s["count"], len(s["sources"])), reverse=True)
    primary = stats[0]
    total = sum(s["count"] for s in stats)
    sources = []
    for s in stats:
        for url in s["sources"]:
            values = sorted({
                round(r["value_m"], 5) for r in records
                if r["source_url"] == url
                and abs(math.log(r["value_m"] / s["median"])) <= math.log(1.05)
            })
            sources.append({"url": url, "values_m": values})
    separated = False
    if len(stats) > 1:
        ratio = max(stats[1]["median"], primary["median"]) / min(
            stats[1]["median"], primary["median"]
        )
        separated = ratio > 1.10
    if separated:
        components = [
            (s["count"] / total, math.log(s["median"])) for s in stats
        ]
        return SizeDistribution(
            query=object_name,
            dimension=dimension,
            median_m=primary["median"],
            sigma_log=primary["sigma"],
            family="student_t",
            components=components,
            sources=sources,
            n_mentions=total,
            confidence="medium" if len(primary["sources"]) > 1 else "low",
            source_type="recorded_evidence",
            retrieved_at=time.time(),
        )
    family = "lognormal" if primary["spread"] > 0.05 else "student_t"
    return SizeDistribution(
        query=object_name,
        dimension=dimension,
        median_m=primary["median"],
        sigma_log=primary["sigma"],
        family=family,
        sources=sources,
        n_mentions=total,
        confidence=(
            "high" if len(primary["sources"]) >= 3
            else "medium" if len(primary["sources"]) == 2
            else "low"
        ),
        source_type="recorded_evidence",
        retrieved_at=time.time(),
    )


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Ruler candidates: labels from a human, an agent, or the detector
#
# The implemented candidate step turns object labels into lookup
# queries (propose_ruler_queries below): supply labels seen in a
# scene ("door", "soda can", "IKEA BILLY bookcase") and get back, per
# label, the dimensions worth measuring and a ready-made lookup query
# for each.  Labels can come from a human, from an agent viewing the
# scene, or -- since iteration 16 -- from the optional local
# text-prompted detector (detect_rulers, further below), which also
# returns a bounding box per candidate.  The repository's own
# detector is WildDet3D / WildTrack3D (see wildtrack3d_adapter.py):
# a text-prompted video tracking model that needs its own weights
# and a GPU environment; it is not wired into this module, and
# automatic_detection_status() reports both routes honestly.
# ---------------------------------------------------------------------------

_RULER_DIMENSION_HINTS: dict[str, list[str]] = {
    "door": ["height", "width"],
    "soda can": ["height", "diameter"],
    "beverage can": ["height", "diameter"],
    "can": ["height", "diameter"],
    "bottle": ["height", "diameter"],
    "light switch": ["width", "height"],
    "switch plate": ["width", "height"],
    "outlet": ["width", "height"],
    "bookcase": ["width", "height"],
    "bookshelf": ["width", "height"],
    "phone": ["height", "width"],
    "smartphone": ["height", "width"],
    "laptop": ["width", "depth"],
    "monitor": ["width", "height"],
    "chair": ["height", "width"],
    "table": ["height", "width", "length"],
    "desk": ["height", "width", "length"],
    "car": ["length", "width", "height"],
    "sign": ["width", "height"],
    "brick": ["length", "height"],
    "paper": ["width", "length"],
    "ceiling tile": ["width", "length"],
    "window": ["width", "height"],
    "person": ["height"],
    "road marking": ["length"],
    "lane marking": ["length"],
    "road line": ["length"],
}


def propose_ruler_queries(labels: list[str]) -> list[dict]:
    """Turn scene object labels into lookup queries (manual-prompt path).

    For each label, returns one entry per dimension worth measuring,
    with a ready-made web lookup query.  Known ruler classes use the
    hint table above; an unknown label falls back to height and width.
    This proposes candidates only -- it does not assert any size.
    """
    proposals: list[dict] = []
    for label in labels:
        clean = " ".join(str(label).split()).strip()
        if not clean:
            continue
        low = clean.lower()
        dimensions = None
        for key, dims in _RULER_DIMENSION_HINTS.items():
            if key in low:
                dimensions = dims
                break
        if dimensions is None:
            dimensions = ["height", "width"]
        for dimension in dimensions:
            proposals.append({
                "object": clean,
                "dimension": dimension,
                "query": f"{clean} {dimension}",
            })
    return proposals


def automatic_detection_status() -> dict:
    """Report whether automatic ruler detection can run here, honestly.

    Two routes are reported.  The repository's own detector
    (WildDet3D, imported lazily by wildtrack3d_adapter.py) is not
    wired into this module.  The optional local detector
    (GroundingDINO in a separate environment; see detect_rulers) IS
    wired, and is reported available only when its environment is
    configured and its check -- actually loading the model in that
    environment -- has passed.  This function never fakes a
    detection result.
    """
    import importlib.util

    checked = (
        "wilddet3d", "torch", "groundingdino", "ultralytics",
        "transformers", "owlvit", "open_clip", "segment_anything",
        "sam2", "mmdet", "detectron2", "cv2",
    )
    importable = {
        name: importlib.util.find_spec(name) is not None
        for name in checked
    }
    local = detection_check()
    available = bool(local.get("verified"))
    if available:
        reason = (
            "local detector verified in its separate environment "
            f"({local.get('environment')}): model {local.get('model')}, "
            f"torch {local.get('torch')}, transformers "
            f"{local.get('transformers')}, model load "
            f"{local.get('load_s')} s measured in the check subprocess. "
            "detect_rulers / ruler_detect run it on CPU; boxes are "
            "starting outlines only (see detect_rulers)"
        )
    else:
        reason = (
            "local detection unavailable: "
            + str(local.get("reason", "not configured"))
            + ".  No text-prompted detection stack is importable from "
              "this module's own environment either (checked modules "
              "below); use propose_ruler_queries with labels supplied "
              "by a human or an agent viewing the scene"
        )
    return {
        "available": available,
        "detector": (
            f"GroundingDINO ({DETECTION_MODEL_ID}) via Transformers, "
            "local CPU, separate environment"
            if available else
            "none available (WildDet3D is the repository's detector "
            "and is not wired into this module)"
        ),
        "local_detection": local,
        "wilddet3d_importable": importable["wilddet3d"],
        "torch_importable": importable["torch"],
        "checked_modules": importable,
        "reason": reason,
    }



# ---------------------------------------------------------------------------
# Optional local detection (iteration 16)
#
# A text-prompted open-vocabulary detector can take the candidate
# step's first half: given an image and label prompts, it returns a
# bounding box per candidate.  The measured route is GroundingDINO
# (IDEA-Research/grounding-dino-base, Apache License 2.0) run locally
# on CPU through Hugging Face Transformers, in a SEPARATE Python
# environment named by the ACCIDENTAL_RULERS_DETECT_DIR environment
# variable, because the detector stack (PyTorch + Transformers) is
# heavyweight and this module's core must import and pass every test
# without it.  The repository ships detection_runner.py, which that
# environment's interpreter executes; this module talks to it over a
# subprocess and JSON.  Measured on the real capture frames (see
# ACCIDENTAL_RULERS.md for the full table): the base model localises
# the scene laptop and keyboard at intersection-over-union 0.81 to
# 0.94 against the hand-picked outlines, at about one second per
# prompt per frame on CPU.  The tiny model was measured first and is
# not used: its true boxes score 0.15 to 0.25, below any usable
# threshold, so at the standard 0.25 threshold it returns nothing.
#
# Detection proposes; it never measures.  A bounding box is an
# approximate starting outline only -- its corners are not the
# object's corners in perspective -- so the workflow stays: detection
# (or a human, or an agent viewing the scene) proposes candidates,
# corners are then picked on the object itself, and the footprint
# tools measure.
# ---------------------------------------------------------------------------

DETECTION_MODEL_ID = "IDEA-Research/grounding-dino-base"
DETECTION_THRESHOLD = 0.25
DETECTION_ENV_VAR = "ACCIDENTAL_RULERS_DETECT_DIR"


class DetectionFailure(Exception):
    """The optional local detector could not run."""


_detection_check_cache: dict = {}
_detection_check_failures: dict = {}
DETECTION_CHECK_NEGATIVE_TTL_S = 60.0


def detection_environment() -> str | None:
    """Directory of the optional detector environment, or None.

    The environment is configured, never assumed: the
    ACCIDENTAL_RULERS_DETECT_DIR environment variable must name a
    directory containing bin/python (the detector environment's
    interpreter) for detection to be offered at all.
    """
    path = os.environ.get(DETECTION_ENV_VAR, "").strip()
    if path and os.path.isfile(os.path.join(path, "bin", "python")):
        return path
    return None


def _run_detection_runner(args: list[str], timeout: float) -> dict:
    env_dir = detection_environment()
    if env_dir is None:
        raise DetectionFailure(
            f"detector environment not configured: set {DETECTION_ENV_VAR}")
    runner = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "detection_runner.py")
    env = dict(os.environ)
    hf_home = os.path.join(env_dir, "hf-cache")
    if os.path.isdir(hf_home):
        env.setdefault("HF_HOME", hf_home)
    proc = subprocess.run(
        [os.path.join(env_dir, "bin", "python"), runner, *args],
        capture_output=True, text=True, timeout=timeout, env=env)
    if proc.returncode != 0:
        raise DetectionFailure(
            f"detection runner failed ({proc.returncode}): "
            f"{proc.stderr.strip()[-500:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def detection_check() -> dict:
    """Verify the optional detector by actually loading its model.

    Runs the runner's check mode in the detector environment, which
    imports PyTorch and Transformers there and loads the model
    weights; a verified result therefore means the load path ran,
    not merely that files exist.  A verified result is cached per
    environment directory for the life of the process.  A failed
    result is cached only briefly (DETECTION_CHECK_NEGATIVE_TTL_S):
    an MCP server started before the detector environment existed
    must recover once the environment appears, not stay blind for
    its whole life (iteration 17).
    """
    env_dir = detection_environment()
    if env_dir is None:
        return {"configured": False, "verified": False,
                "reason": "detector environment not configured: set "
                          f"{DETECTION_ENV_VAR} to the detector "
                          "environment directory (see "
                          "ACCIDENTAL_RULERS.md, Ruler candidates)"}
    if env_dir in _detection_check_cache:
        return _detection_check_cache[env_dir]
    failed = _detection_check_failures.get(env_dir)
    if (failed is not None
            and time.monotonic() - failed[0]
            < DETECTION_CHECK_NEGATIVE_TTL_S):
        return failed[1]
    try:
        out = _run_detection_runner(["--check"], timeout=900)
        result = {
            "configured": True,
            "verified": bool(out and out.get("ok")),
            "environment": env_dir,
            **(out or {}),
        }
        if not result["verified"]:
            result.setdefault(
                "reason", "detector check ran but did not verify")
    except Exception as exc:  # subprocess, timeout, JSON, runner
        result = {
            "configured": True, "verified": False,
            "environment": env_dir,
            "reason": f"detector check failed: {exc}",
        }
    if result["verified"]:
        _detection_check_cache[env_dir] = result
        _detection_check_failures.pop(env_dir, None)
    else:
        _detection_check_failures[env_dir] = (time.monotonic(), result)
    return result


def detect_rulers(image_path, prompts, threshold: float = DETECTION_THRESHOLD) -> dict:
    """Detect candidate rulers in an image with the local detector.

    ``prompts`` are plain object labels (\"laptop\", \"keyboard\").
    Returns, per label, the boxes found (xyxy pixel coordinates in
    the image), their scores, and -- for labels with at least one
    box -- the propose_ruler_queries output, so a detection flows
    straight into the normal lookup workflow.  When the detector
    environment is not configured or fails its check, returns
    ``available: False`` with the reason; a detection result is
    never fabricated.
    """
    check = detection_check()
    if not check.get("verified"):
        return {"available": False, "image": str(image_path),
                "reason": check.get("reason", "detector unavailable"),
                "detections": []}
    out = _run_detection_runner(
        ["--image", str(image_path),
         "--prompts", ",".join(str(p) for p in prompts),
         "--threshold", str(threshold)],
        timeout=1800)
    detections = []
    for label, entry in (out.get("detections") or {}).items():
        detections.append({
            "label": label,
            "boxes_xyxy": entry["boxes"],
            "scores": entry["scores"],
            "infer_s": entry.get("infer_s"),
            "proposals": (propose_ruler_queries([label])
                          if entry["boxes"] else []),
        })
    return {
        "available": True,
        "image": str(image_path),
        "model": out.get("model"),
        "device": out.get("device"),
        "threshold": threshold,
        "image_size": out.get("image_size"),
        "load_s": out.get("load_s"),
        "detections": detections,
        "note": "boxes are approximate outlines only; their "
                "corners are not the object's corners in perspective. "
                "Either pick corners on the object itself before "
                "measuring with the footprint tools, or feed the "
                "boxes to auto_solve_rulers, which measures in each "
                "box's own principal-axis frame and arbitrates "
                "between candidate boxes (see its docstring)",
    }


# ---------------------------------------------------------------------------
# Colour-image outlines from edge lines (iteration 20)
#
# Iterations 18 and 19 measured two walls for the keyboard's
# automatic route, both in the depth domain: board and desk do
# not separate by height at the capture's depth resolution, and
# the board's on-plane density is a central strip rather than a
# plateau, so a density-bounded rectangle reads a core of the
# board.  The remaining signal is the board's edge lines in the
# colour image, at 7.5x the depth resolution in each axis.  The
# detector environment's runner gains an outline mode: LSD line
# segments inside the detector box (OpenCV), then a pure-math
# quadrilateral selection (the two dominant near-parallel long
# edges, the end edge at one extreme of the long direction, and
# either a second end edge or the box boundary where the object
# leaves the frame).  The selected outline feeds the existing
# rectangle footprint measurement on the point map, with a
# small expansion (OUTLINE_EXPAND): edge lines lie on the
# object's boundary itself, where the footprint's default
# expansion -- sized for hand-picked outlines drawn inside the
# object -- admits a strip of the surrounding surface and
# inflates the span.  Measured on the capture's proof frames
# (expansion 0 / 0.03 / 0.12 -> keyboard depth read on the
# metric map): frame 250 0.1316 / 0.1347 / 0.1387 m and frame
# 120 0.1310 / 0.1344 / 0.1373 m against the manufacturer's
# 0.1348 m, so 0.03 is the route's operating point.
# ---------------------------------------------------------------------------

OUTLINE_EXPAND = 0.03

# Iteration 23: a non-incumbent outline candidate whose quad
# lies (nearly) wholly inside the incumbent outline's quad is
# a sub-region of the incumbent's object -- an interior
# rectangle bounded by texture lines -- not an alternative
# outline of the object, and it does not take part in the
# measurement arbitration.  Measured on the pipeline
# photograph's external-keyboard box, where the laptop prompt
# also returns a box: every interior candidate the generation
# proposed there is 100 percent covered by the incumbent (the
# board's own outline), and one of them -- a keycap-region
# sub-rectangle -- reads implied scales spread 0.13 in log
# space against the laptop's stated size, inside the
# self-consistency ceiling, so without this rule it wins the
# arbitration on the wrong object's box and its scale poisons
# the anchor for the keyboard's own attempt.  On the same
# photograph's true laptop box, the deck candidates the
# iteration exists for are only about 55 percent covered by
# the incumbent sliver -- they extend beyond it -- so the rule
# leaves them rankable.
OUTLINE_CANDIDATE_MAX_INCUMBENT_COVERAGE = 0.90


def _quad_coverage(inner, outer) -> float:
    """Fraction of one quad's area covered by another quad.

    Sutherland-Hodgman clipping of ``inner`` against ``outer``'s
    half-planes (``outer`` taken as convex, either winding);
    both are [x, y] corner lists in perimeter order.  Returns
    0.0 for a degenerate inner quad.
    """
    def _area(poly):
        return abs(sum(
            poly[i][0] * poly[(i + 1) % len(poly)][1]
            - poly[(i + 1) % len(poly)][0] * poly[i][1]
            for i in range(len(poly)))) / 2.0

    inner = [[float(x), float(y)] for x, y in inner]
    outer = [[float(x), float(y)] for x, y in outer]
    inner_area = _area(inner)
    if inner_area <= 0.0 or len(outer) < 3:
        return 0.0
    signed = sum(
        outer[i][0] * outer[(i + 1) % len(outer)][1]
        - outer[(i + 1) % len(outer)][0] * outer[i][1]
        for i in range(len(outer)))
    orient = 1.0 if signed >= 0 else -1.0
    poly = inner
    for i in range(len(outer)):
        if not poly:
            break
        ax, ay = outer[i]
        bx, by = outer[(i + 1) % len(outer)]
        ex, ey = bx - ax, by - ay

        def _side(p):
            return orient * (ex * (p[1] - ay) - ey * (p[0] - ax))

        clipped = []
        for j in range(len(poly)):
            cur, nxt = poly[j], poly[(j + 1) % len(poly)]
            sc, sn = _side(cur), _side(nxt)
            if sc >= 0:
                clipped.append(cur)
            if (sc >= 0) != (sn >= 0):
                t = sc / (sc - sn)
                clipped.append([cur[0] + t * (nxt[0] - cur[0]),
                                cur[1] + t * (nxt[1] - cur[1])])
        poly = clipped
    if len(poly) < 3:
        return 0.0
    return min(1.0, _area(poly) / inner_area)


def detect_outline(image_path, box=None, prompt=None) -> dict:
    """Find one object's outline from its colour-image edge lines.

    Runs the detector environment's outline mode (see the
    section header): LSD segments inside ``box`` (image pixels,
    xyxy) are selected into a quadrilateral by
    detection_runner.select_outline_quad.  Without ``box``, the
    runner first detects ``prompt``'s top-scoring box.  Returns
    the quad in image pixels, in the perimeter order the
    footprint tools expect (first edge = the object's near end /
    short edge), whether the far side is truncated at the box
    boundary, and the selection diagnostics.  Iteration 23 adds
    ``candidates``: the alternative quadrilaterals the runner's
    candidate generation proposes alongside the incumbent
    (which remains the top-level ``quad``), each with its
    ``selection`` record, for callers that arbitrate between
    outlines by measuring them.  When the detector
    environment is not configured or the runner fails, returns
    ``available: False`` with the reason; when the runner runs
    but no quadrilateral can be selected, returns
    ``available: True, found: False`` with the selection's
    reason.  An outline is never fabricated.
    """
    if box is None and not prompt:
        raise ValueError("detect_outline needs a box or a prompt")
    if detection_environment() is None:
        return {"available": False, "found": False,
                "image": str(image_path),
                "reason": "detector environment not configured: set "
                          f"{DETECTION_ENV_VAR}"}
    args = ["--outline", "--image", str(image_path)]
    if box is not None:
        args += ["--box", ",".join(str(float(v)) for v in box)]
    else:
        args += ["--prompt", str(prompt)]
    try:
        out = _run_detection_runner(args, timeout=1800)
    except Exception as exc:  # subprocess, timeout, JSON, runner
        return {"available": False, "found": False,
                "image": str(image_path),
                "reason": f"outline runner failed: {exc}"}
    if not out.get("ok"):
        return {"available": True, "found": False,
                "image": str(image_path),
                "box": out.get("box"),
                "reason": out.get("reason", "no outline selected"),
                "segments_detected": out.get("segments_detected")}
    return {
        "available": True,
        "found": True,
        "image": str(image_path),
        "box": out.get("box"),
        "detector_score": out.get("detector_score"),
        "image_size": out.get("image_size"),
        "quad": out.get("quad"),
        "truncated": out.get("truncated"),
        "candidates": out.get("candidates"),
        "opencv": out.get("opencv"),
        "segments_detected": out.get("segments_detected"),
        "segments_used": out.get("segments_used"),
        "long_direction_deg": out.get("long_direction_deg"),
        "long_edge_separation_px": out.get("long_edge_separation_px"),
        "end_edge_length": out.get("end_edge_length"),
    }


# ---------------------------------------------------------------------------
# Box footprint spans and the automatic detection-to-solve path
# (iteration 17)
#
# Iteration 16 wired the optional local detector (detect_rulers):
# it returns axis-aligned bounding boxes per prompt, and the docs
# were explicit that a box is only a starting outline -- its
# corners are not the object's corners in perspective, and the top
# scoring box is not reliably the right object (on the real
# capture frames the laptop prompt's top box can sit on the
# keyboard).  This section closes the loop from detection to
# solve, with no hand-picked corner anywhere:
#
# * box_spans_from_point_map measures a planar ruler from a
#   detector box.  The box's own axes are meaningless (the object
#   sits rotated inside it), so the measurement works in the
#   object's own frame: fit the surface plane from grid samples
#   in the box's centre (the detector box is centred on its
#   object, so the centre samples are the object's), select the
#   region points on that plane, keep the largest dense cluster
#   of them in the plane's principal-axis frame (sparse stray
#   points off the object -- desk points pulled toward the
#   object's plane by the depth filter near its edges -- form
#   small or isolated clusters and drop out), refit the plane on
#   the cluster, reselect, and read the extents along the
#   principal axes: the trimmed quantile ranges, and the
#   edge-line estimator's spans over the cluster's outline,
#   which are the reported ones (on the real frames the
#   edge-line spans beat the trimmed extents on three of the
#   four laptop spans; both are always reported).  The longer
#   extent is span_long, the shorter span_short; which physical
#   dimension each is belongs to the caller (a laptop's width is
#   its long extent and its depth the short one).
#
# * auto_solve_rulers takes a detect_rulers result plus, per
#   object, the dimensions to use and their lookup routes (the
#   packaged workflow's three routes), measures every candidate
#   box, and arbitrates between candidates with the workflow's
#   own evidence, under a selection rule stated here in full:
#
#   1. A candidate is usable only when its measurement succeeds,
#      is not flagged suspect_outline, has edge-line spans,
#      -- where coverage spans were computed -- rests on at
#      least AUTO_MIN_COVERAGE_SUPPORT coverage support on both
#      axes, and -- where it carries two or more dimensions of
#      its object -- its own dimensions imply scales that agree
#      within AUTO_MAX_SELF_DISAGREEMENT_LOG in log space
#      (iteration 21; the colour-outline fallback applies the
#      same check to its attempts).  (On the real frames the
#      coverage gate is what separates
#      the laptop's true box, support 0.72 to 0.83, from the
#      keyboard-region box the laptop prompt also returns,
#      support 0.23 to 0.30, whose two implied scales happen to
#      agree with each other at the wrong scale -- internal
#      agreement alone does not separate them, measured.)
#   2. Objects with two or more dimensions on distinct extents
#      are selected first: the usable candidate whose implied
#      scales (looked-up median over measured extent) agree
#      most tightly in log space wins.
#   3. Remaining objects (typically one usable dimension, for
#      example a keyboard whose long axis leaves the frame) are
#      scored against the scale the already-selected objects
#      imply: the candidate whose implied scale sits closest
#      to it wins.  A box claimed by one object cannot serve
#      another.  With no selected object to anchor to, the
#      detector score is the last-resort order, and the report
#      says so.
#   4. An object with no usable candidate contributes no
#      observations; the report carries every candidate's
#      diagnostics and gate reasons instead of dropping it
#      silently.
#
#   The selected candidates' spans then go through the module's
#   gated solver exactly as the hand-picked path does.
#
# Measured on the real capture (see ACCIDENTAL_RULERS.md,
# iteration 17): the automatic path selects the laptop's true
# box on both proof frames and solves within about a percent of
# the sensor reference with no manual corner anywhere.  The
# keyboard's box is gated out on both frames, honestly: the
# board's top sits only about 15 to 20 mm above the desk, within
# the on-plane selection tolerance at this depth resolution, and
# the board is truncated by the frame edge, so the box's
# on-plane set merges board and desk into one band whose short
# extent (0.147 to 0.165 relative units) is not the board's
# depth (0.096 to 0.098).  The tight hand-picked outline remains
# the route for that object.
#
#   Iteration 19 adds the bounded-rectangle fit
#   (_fit_bounded_rectangle, in its own section above): it runs
#   on every box measurement and is reported in the result, and
#   it becomes the extent source only where the merged
#   measurement has no edge-line spans.  On the real frames the
#   fit reads a dense core of the board rather than its bounds
#   (short spans 0.064 / 0.073 against the true 0.096 / 0.098 on
#   the outlined boxes), so in the automatic path the keyboard
#   is now selected on rectangle spans and its observation is
#   discarded by the solver's outlier rejection; the combined
#   solves are unchanged.  See ACCIDENTAL_RULERS.md, iteration
#   19, for the full measurement record.
# ---------------------------------------------------------------------------

AUTO_MIN_COVERAGE_SUPPORT = 0.35
AUTO_SPAN_REL_UNCERTAINTY = 0.03
# Iteration 21: the self-consistency ceiling for the automatic
# path.  A candidate (box or colour outline) that carries two or
# more dimensions of one object implies one scale per dimension;
# a real measurement of that object implies nearly the same
# scale from each (the laptop's true boxes on the real capture
# frames spread 0.01 to 0.03 in log space).  A candidate whose
# own dimensions imply scales spread wider than this is not a
# measurement of the named object at all -- on frame 420 of the
# real capture the detector returns the external keyboard's box
# for the laptop prompt as well, and that one box's two extents,
# cross-paired with the two objects' sizes, implied scales
# spread 0.44 (laptop pairing) and 0.38 (keyboard pairing) in
# log space, yet agreed with each other closely enough, one
# extent each, for the solver to accept a scale 39 percent off
# the sensor reference.  The ceiling sits between the measured
# honest cases (at most 0.03) and every measured false case (at
# least 0.21: the frame-420 outline pairing; the box pairings
# sit at 0.38 and above, the pipeline mesh's merged boxes at
# 0.31 and above).  It is an additional gate, not a replacement
# for the coverage gate: measured on frames 250 and 120, the
# keyboard-region box the laptop prompt also returns there has
# self-consistent spans at the wrong scale and is separated by
# coverage support, not by this check.
AUTO_MAX_SELF_DISAGREEMENT_LOG = 0.20


def _implied_scale_spread_log(implied_scales) -> float | None:
    """Log-space spread of a candidate's own implied scales.

    ``implied_scales`` maps dimension name to the scale that
    dimension alone implies (looked-up median over measured
    span).  Returns None when fewer than two dimensions carry
    an implied scale -- a single-dimension candidate has no
    internal consistency to check.
    """
    logs = [math.log(v) for v in implied_scales.values() if v > 0]
    if len(logs) < 2:
        return None
    return max(logs) - min(logs)


def _box_region(arr, quad, expand):
    """Point-map points (and their pixel coords) inside a quad."""
    quad = [np.array(c, dtype=float) for c in quad]
    centroid = np.mean(quad, axis=0)
    expanded = [centroid + (c - centroid) * (1.0 + expand) for c in quad]
    ys, xs = np.mgrid[0 : arr.shape[0], 0 : arr.shape[1]]
    flat_x = xs.ravel().astype(float)
    flat_y = ys.ravel().astype(float)
    sides = []
    for i in range(4):
        a = expanded[i]
        edge = expanded[(i + 1) % 4] - a
        sides.append(edge[0] * (flat_y - a[1]) - edge[1] * (flat_x - a[0]))
    side_stack = np.stack(sides)
    inside = (side_stack >= 0).all(axis=0) | (side_stack <= 0).all(axis=0)
    points = arr.reshape(-1, 3)[inside]
    coords = np.stack([flat_x[inside], flat_y[inside]], axis=1)
    finite = np.all(np.isfinite(points), axis=1)
    return points[finite], coords[finite]


def _box_plane_fit(arr, quad, inset):
    """Robust plane fit from bilinear grid samples inside a quad."""
    quad = [np.array(c, dtype=float) for c in quad]

    def quad_point(t, u):
        top = quad[0] * (1 - t) + quad[1] * t
        bottom = quad[3] * (1 - t) + quad[2] * t
        return top * (1 - u) + bottom * u

    grid = []
    steps = np.linspace(inset, 1.0 - inset, 15)
    for t in steps:
        for u in steps:
            point = _bilinear_sample(arr, quad_point(t, u))
            if np.all(np.isfinite(point)):
                grid.append(point)
    if len(grid) < 10:
        raise ValueError("too few finite samples inside the box outline")
    origin, normal, residual_std = _robust_plane_fit(np.array(grid))
    return np.array(grid), origin, normal, residual_std


def _pca_projections(points, origin, normal):
    """Project points onto the plane's principal axes (long first)."""
    ref = (np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9
           else np.array([0.0, 1.0, 0.0]))
    basis_u = ref - normal * float(np.dot(ref, normal))
    basis_u = basis_u / float(np.linalg.norm(basis_u))
    basis_v = np.cross(normal, basis_u)
    proj = np.stack([(points - origin) @ basis_u,
                     (points - origin) @ basis_v], axis=1)
    cov = np.cov(proj.T)
    _evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(_evals)[::-1]
    return proj @ evecs[:, order]


def _largest_dense_cluster(rot, cells=48, min_count=2):
    """Boolean mask of the largest dense cluster in a 2D point set.

    The points are binned on a ``cells`` x ``cells`` grid over
    their own extent; cells holding at least ``min_count`` points
    are occupied, and the connected component (4-connectivity)
    holding the most points wins.  The winning cells are then
    dilated by one cell before the mask is taken, so genuine
    boundary points in sparse edge cells are not clipped (the
    undilated mask measurably shrank the extents by about a cell
    width, roughly 2 percent, on the real capture's laptop).
    """
    from collections import deque

    lo = rot.min(axis=0)
    hi = rot.max(axis=0)
    span = np.maximum(hi - lo, 1e-9)
    idx = np.minimum(((rot - lo) / span * cells).astype(int), cells - 1)
    grid = np.zeros((cells, cells), dtype=int)
    np.add.at(grid, (idx[:, 0], idx[:, 1]), 1)
    occupied = grid >= min_count
    seen = np.zeros_like(occupied)
    best = None
    for i in range(cells):
        for j in range(cells):
            if not occupied[i, j] or seen[i, j]:
                continue
            queue = deque([(i, j)])
            seen[i, j] = True
            component = []
            while queue:
                a, b = queue.popleft()
                component.append((a, b))
                for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    na, nb = a + da, b + db
                    if (0 <= na < cells and 0 <= nb < cells
                            and occupied[na, nb] and not seen[na, nb]):
                        seen[na, nb] = True
                        queue.append((na, nb))
            total = sum(int(grid[a, b]) for a, b in component)
            if best is None or total > best[0]:
                best = (total, component)
    if best is None:
        return np.ones(len(rot), dtype=bool)
    keep_cells = set()
    for a, b in best[1]:
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                keep_cells.add((a + da, b + db))
    return np.array([(int(a), int(b)) in keep_cells for a, b in idx])


# ---------------------------------------------------------------------------
# Bounded-rectangle fit (iteration 19)
#
# Scoring rule (stated before any tuning, per the iteration-19
# brief): the object's on-plane points are weighted by their
# closeness to the fitted plane, w = 1 - |distance| / tolerance,
# so the object's own surface -- which the plane was fitted to --
# weighs near one and the smeared background, whose on-plane
# points spread across the whole tolerance band, weighs about
# half on average.  For a candidate orientation the points are
# binned on a grid and every axis-aligned rectangle in that frame
# is scored
#
#     score = (weight inside) - 1.5 * (background density) * (area),
#
# where the background density is estimated from the grid's
# border cells in the same frame (the object sits inside the
# observed region, so the border is background wherever the
# background reaches it).  The area term is the empty-margin
# penalty: growing
# the rectangle into background or empty space pays the
# background rate for every added unit of area, so the winning
# rectangle is the one whose edges sit at the object's density
# cliffs.  The orientation search covers the full quarter turn in
# coarse steps around the principal-axis frame -- the principal
# axes belong to the merged object-plus-background set, not to
# the object, and on the measured keyboard frames they sit tens
# of degrees off the board -- then refines around the best
# orientation.  Each winning edge is then refined off the grid:
# on the marginal weighted profile of the points inside the
# rectangle's other-axis slab, the edge is the crossing of the
# midpoint between the profile's plateau level (median of its
# central bins) and its background level (median of the bins
# outside the rectangle), interpolated between bins.
#
# Truncation rule: a side is truncated when its edge search
# reaches the boundary of the point set's bounding box without a
# midpoint crossing, or when the refined edge lands within one
# grid cell of that boundary (a frame cut diagonal in the fit
# frame sags the marginal profile through the midpoint early) --
# the object's edge is outside the observed region, so that
# axis's fitted extent is only a lower bound.
# An axis with a truncated side is reported flagged, and the box
# measurement does not use the fit for an axis whose SHORT side
# is truncated (the caller that needs the short extent cannot
# be served a lower bound dressed as a measurement).  A fit is
# accepted at all only when the weight density inside the
# rectangle beats the background density by
# RECT_FIT_MIN_CONTRAST and the rectangle holds at least
# RECT_FIT_MIN_POINTS points.
# ---------------------------------------------------------------------------

RECT_FIT_MIN_CONTRAST = 1.25
RECT_FIT_MIN_POINTS = 200
# The area penalty in the rectangle score is charged at this
# factor times the estimated background density: at exactly the
# background rate, every rectangle containing the object scores
# the same (expansion into background is free), so the penalty
# must be strictly losing outside the object; the final edge
# placement is the midpoint-crossing refinement's, not the
# grid's, so the factor biases only which neighbourhood wins,
# not where its edges land.
RECT_FIT_BG_FACTOR = 1.5


def _rect_bg_density(q, w, cells):
    """Background weight density of a point set, estimated once.

    From the grid's border cells (their 75th percentile): the
    object sits inside the observed region, so the border is
    background wherever the background reaches it, while the
    median over all cells is poisoned by the empty corners a
    rotated frame creates and by the object's own cells.  The
    estimate is made in the set's own frame and shared by every
    search orientation, so scores stay comparable across
    orientations.
    """
    lo = q.min(axis=0)
    hi = q.max(axis=0)
    extent = np.maximum(hi - lo, 1e-9)
    cell = float(extent.max()) / cells
    nx = max(int(np.ceil(extent[0] / cell)), 2)
    ny = max(int(np.ceil(extent[1] / cell)), 2)
    grid = np.zeros((nx, ny))
    idx = np.minimum(((q - lo) / cell).astype(int), [nx - 1, ny - 1])
    np.add.at(grid, (idx[:, 0], idx[:, 1]), w)
    border = np.concatenate([grid[0, :], grid[-1, :],
                             grid[:, 0], grid[:, -1]])
    bg_density = float(np.percentile(border, 75)) / (cell * cell)
    if bg_density <= 0:
        bg_density = float(np.median(grid)) / (cell * cell)
    if bg_density <= 0:
        bg_density = float(w.sum()) / float(extent[0] * extent[1]) * 0.5
    return bg_density


def _rect_search_frame(q, w, cells, bg_density):
    """Best bounded rectangle in one rotated frame.

    ``q`` are the points already rotated into the frame, ``w``
    their weights, ``bg_density`` the shared background estimate
    from :func:`_rect_bg_density`.  Returns (score, a0, a1, b0,
    b1, bg_density) with the rectangle in rotated coordinates,
    or None.
    """
    lo = q.min(axis=0)
    hi = q.max(axis=0)
    extent = np.maximum(hi - lo, 1e-9)
    cell = float(extent.max()) / cells
    nx = max(int(np.ceil(extent[0] / cell)), 2)
    ny = max(int(np.ceil(extent[1] / cell)), 2)
    grid = np.zeros((nx, ny))
    idx = np.minimum(((q - lo) / cell).astype(int), [nx - 1, ny - 1])
    np.add.at(grid, (idx[:, 0], idx[:, 1]), w)
    integ = np.zeros((nx + 1, ny + 1))
    integ[1:, 1:] = np.cumsum(np.cumsum(grid, axis=0), axis=1)
    min_cells = 4

    def candidates(profile):
        total = profile.sum()
        if total <= 0:
            return np.arange(len(profile) + 1)
        cum = np.concatenate([[0.0], np.cumsum(profile)])
        fracs = np.linspace(0.01, 0.99, 25)
        pos = np.searchsorted(cum, fracs * total)
        # The object's edges are the marginal profile's steepest
        # steps; add those positions so the true edges are among
        # the candidates even where the cumulative-weight
        # positions step over them.
        smooth = np.convolve(profile, np.ones(3) / 3.0, mode="same")
        grad = np.abs(np.diff(smooth))
        steep = np.argsort(-grad)[:8] + 1 if len(grad) else []
        cand = np.unique(np.concatenate(
            [[0], pos, [len(profile)], np.asarray(steep, dtype=int)]))
        return cand.astype(int)

    cand_a = candidates(grid.sum(axis=1))
    cand_b = candidates(grid.sum(axis=0))
    best = None
    for ii in range(len(cand_a)):
        for jj in range(ii + 1, len(cand_a)):
            a0, a1 = int(cand_a[ii]), int(cand_a[jj])
            if a1 - a0 < min_cells:
                continue
            col = integ[a1] - integ[a0]
            sums = col[cand_b]
            weights_in = sums[None, :] - sums[:, None]
            areas = ((a1 - a0) * cell) * (
                (cand_b[None, :] - cand_b[:, None]) * cell)
            scores = weights_in - RECT_FIT_BG_FACTOR * bg_density * areas
            widths = cand_b[None, :] - cand_b[:, None]
            scores = np.where(widths >= min_cells, scores, -np.inf)
            flat = int(np.argmax(scores))
            bi, bj = np.unravel_index(flat, scores.shape)
            if not np.isfinite(scores[bi, bj]):
                continue
            if best is None or scores[bi, bj] > best[0]:
                best = (float(scores[bi, bj]), a0, a1,
                        int(cand_b[bi]), int(cand_b[bj]))
    if best is None:
        return None
    score, a0, a1, b0, b1 = best
    return (score, lo[0] + a0 * cell, lo[0] + a1 * cell,
            lo[1] + b0 * cell, lo[1] + b1 * cell, bg_density, cell)


def _rect_refine_edge(profile_vals, profile_w, centre, guess_lo,
                      guess_hi, lo_bound, hi_bound, binw):
    """Refine one axis's two edges on a marginal weighted profile.

    Returns (edge_lo, edge_hi, truncated_lo, truncated_hi).
    """
    bins = np.arange(lo_bound, hi_bound + binw, binw)
    if len(bins) < 4:
        return guess_lo, guess_hi, False, False
    prof, _ = np.histogram(profile_vals, bins=bins, weights=profile_w)
    dens = prof / binw
    smooth = np.convolve(dens, np.ones(3) / 3.0, mode="same")
    centres = 0.5 * (bins[:-1] + bins[1:])
    inside = (centres >= guess_lo) & (centres <= guess_hi)
    outside = ~inside
    if inside.sum() < 2 or outside.sum() < 2:
        return guess_lo, guess_hi, False, False
    central = (centres >= centre - 0.25 * (guess_hi - guess_lo)) & (
        centres <= centre + 0.25 * (guess_hi - guess_lo))
    plateau = float(np.median(smooth[central])) if central.any() \
        else float(np.median(smooth[inside]))
    background = float(np.median(smooth[outside]))
    if plateau <= background:
        return guess_lo, guess_hi, False, False
    mid = 0.5 * (plateau + background)

    def crossing(start_idx, step):
        idx = start_idx
        while 0 <= idx < len(smooth):
            if smooth[idx] < mid:
                other = idx - step
                if 0 <= other < len(smooth) and smooth[other] != smooth[idx]:
                    frac = (smooth[other] - mid) / (
                        smooth[other] - smooth[idx])
                    return float(centres[other]
                                 + step * frac * binw), False
                return float(centres[idx]), False
            idx += step
        return None, True

    start = int(np.argmin(np.abs(centres - centre)))
    edge_lo, trunc_lo = crossing(start, -1)
    edge_hi, trunc_hi = crossing(start, +1)
    if edge_lo is None:
        edge_lo, trunc_lo = float(lo_bound), True
    if edge_hi is None:
        edge_hi, trunc_hi = float(hi_bound), True
    return edge_lo, edge_hi, trunc_lo, trunc_hi


def _fit_bounded_rectangle(proj, weights):
    """Fit a bounded rectangle to a weighted 2D point set.

    ``proj`` is the (N, 2) on-plane point set in the box
    measurement's principal-axis frame and ``weights`` the
    per-point plane-closeness weights.  Returns a dict with the
    two spans (in the fitted rectangle's own axis order), the
    orientation, the rectangle's corners in the input frame, the
    per-axis truncation flags, the density contrast and the
    point counts -- or None when no rectangle clears the
    acceptance conditions stated in the section header.
    """
    proj = np.asarray(proj, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if len(proj) < RECT_FIT_MIN_POINTS:
        return None
    bg_shared = _rect_bg_density(proj, weights, 44)
    best = None
    for thetas, cells in ((np.arange(0.0, 90.0, 3.0), 44),
                          (None, 64)):
        if thetas is None:
            if best is None:
                break
            centre_theta = best["theta_deg"]
            thetas = np.arange(max(centre_theta - 3.0, 0.0),
                               min(centre_theta + 3.01, 90.0), 0.75)
        for theta_deg in thetas:
            theta = math.radians(float(theta_deg))
            rot_m = np.array([[math.cos(theta), -math.sin(theta)],
                              [math.sin(theta), math.cos(theta)]])
            q = proj @ rot_m.T
            found = _rect_search_frame(q, weights, cells, bg_shared)
            if found is None:
                continue
            score, a0, a1, b0, b1, bg_density, cell = found
            if best is None or score > best["score"]:
                best = {"theta_deg": float(theta_deg), "score": score,
                        "rect": (a0, a1, b0, b1),
                        "bg_density": bg_density, "cell": cell,
                        "rot": rot_m}
    if best is None:
        return None
    theta = math.radians(best["theta_deg"])
    rot_m = best["rot"]
    q = proj @ rot_m.T
    a0, a1, b0, b1 = best["rect"]
    binw = max(best["cell"] / 2.0, 1e-6)
    refined = []
    truncated = []
    for axis, (g_lo, g_hi) in enumerate(((a0, a1), (b0, b1))):
        other = 1 - axis
        slab = (q[:, other] >= (b0 if axis == 0 else a0)) & (
            q[:, other] <= (b1 if axis == 0 else a1))
        centre = 0.5 * (g_lo + g_hi)
        axis_min = float(q[:, axis].min())
        axis_max = float(q[:, axis].max())
        e_lo, e_hi, t_lo, t_hi = _rect_refine_edge(
            q[slab, axis], weights[slab], centre, g_lo, g_hi,
            axis_min, axis_max, binw)
        # An edge that lands within one grid cell of the observed
        # set's own boundary on that side is truncated too: the
        # frame cut is diagonal in this frame, so the marginal
        # profile can sag through the midpoint before the
        # bounding edge even though the object's edge itself is
        # outside the observed region.
        margin = 2.0 * binw
        t_lo = t_lo or (e_lo - axis_min) < margin
        t_hi = t_hi or (axis_max - e_hi) < margin
        refined.append((e_lo, e_hi))
        truncated.append(bool(t_lo or t_hi))
    (a0, a1), (b0, b1) = refined
    if a1 - a0 <= 0 or b1 - b0 <= 0:
        return None
    inside = ((q[:, 0] >= a0) & (q[:, 0] <= a1)
              & (q[:, 1] >= b0) & (q[:, 1] <= b1))
    weight_in = float(weights[inside].sum())
    area = float((a1 - a0) * (b1 - b0))
    density_in = weight_in / area if area > 0 else 0.0
    contrast = density_in / best["bg_density"] \
        if best["bg_density"] > 0 else 0.0
    if contrast < RECT_FIT_MIN_CONTRAST or int(inside.sum()) \
            < RECT_FIT_MIN_POINTS:
        return None
    corners_q = np.array([[a0, b0], [a1, b0], [a1, b1], [a0, b1]])
    corners = corners_q @ rot_m
    return {
        "theta_deg": float(best["theta_deg"]),
        "span_axis0": float(a1 - a0),
        "span_axis1": float(b1 - b0),
        "truncated_axis0": truncated[0],
        "truncated_axis1": truncated[1],
        "contrast": float(contrast),
        "score": float(best["score"]),
        "bg_density": float(best["bg_density"]),
        "inside_weight": weight_in,
        "inside_points": int(inside.sum()),
        "corners": corners.tolist(),
        "rect_rotated": [float(a0), float(a1), float(b0), float(b1)],
    }



def box_spans_from_point_map(point_map, box, *, expand=0.05,
                             fit_inset=0.30, trim=0.001) -> dict:
    """Measure a planar ruler's two extents from a detector box.

    ``box`` is (x0, y0, x1, y1) in point-map pixel coordinates --
    an axis-aligned bounding box around the object, as a detector
    returns one (converted from image coordinates by the caller).
    The box need only contain the object roughly centred; its
    corners and axes are not used as the object's.  The method
    (see the section header): plane fit from the box's centre
    samples, on-plane selection over the box region, largest
    dense cluster in the principal-axis frame, plane refit on
    the cluster, reselection, then extents along the principal
    axes.  ``span_long`` / ``span_short`` are the edge-line
    estimator's spans when it runs (the measured primary on the
    real capture), else the trimmed extents; every estimator's
    spans are reported, with the coverage-supported spans and
    their support fractions, the hollow / wrong-plane diagnostic
    for the fitted plane, and the point counts.
    """
    arr = np.asarray(point_map, dtype=float)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("point_map must have shape (H, W, 3)")
    height, width = arr.shape[0], arr.shape[1]
    x0, y0, x1, y1 = (float(v) for v in box)
    x0 = min(max(x0, 0.0), width - 1.0)
    x1 = min(max(x1, 0.0), width - 1.0)
    y0 = min(max(y0, 0.0), height - 1.0)
    y1 = min(max(y1, 0.0), height - 1.0)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("box must satisfy x0 < x1 and y0 < y1 inside "
                         "the point map")
    quad = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    grid, origin, normal, residual_std = _box_plane_fit(arr, quad, fit_inset)
    region, _coords = _box_region(arr, quad, expand)
    if len(region) < 100:
        raise ValueError("too few point-map points inside the box outline")
    raw = [span_from_point_map(arr, quad[i], quad[(i + 1) % 4])
           for i in range(4)]
    mean_raw = float(np.mean(raw))
    kept = None
    on_plane = None
    tol = 0.0
    for round_ in range(2):
        tol = max(4.0 * residual_std, 0.002 * mean_raw)
        on_plane = region[np.abs((region - origin) @ normal) < tol]
        if len(on_plane) < 100:
            raise ValueError(
                f"too few on-plane points inside the box outline "
                f"({len(on_plane)})")
        rot = _pca_projections(on_plane, origin, normal)
        kept = on_plane[_largest_dense_cluster(rot)]
        if round_ == 0:
            origin, normal, residual_std = _robust_plane_fit(kept)
    rot = _pca_projections(kept, origin, normal)
    ext_trim = [float(np.quantile(rot[:, i], 1 - trim)
                      - np.quantile(rot[:, i], trim)) for i in range(2)]
    lo = np.quantile(rot, trim, axis=0)
    hi = np.quantile(rot, 1 - trim, axis=0)
    outline = np.array([[lo[0], lo[1]], [hi[0], lo[1]],
                        [hi[0], hi[1]], [lo[0], hi[1]]])
    edge_line = _edge_line_spans(rot, outline, [(1.0, 0.0), (0.0, 1.0)],
                                 coverage=True)
    axes = []
    for i in range(2):
        record = {"trimmed": ext_trim[i], "edge_line": None,
                  "coverage": None, "coverage_support": None}
        if edge_line is not None:
            record["edge_line"] = float(edge_line["spans"][i])
            coverage = edge_line.get("coverage")
            if coverage is not None:
                record["coverage"] = coverage[i]["span"]
                record["coverage_support"] = coverage[i]["support"]
        axes.append(record)
    axes.sort(key=lambda r: r["trimmed"], reverse=True)
    long_axis, short_axis = axes
    if edge_line is not None:
        span_long, span_short = long_axis["edge_line"], short_axis["edge_line"]
        estimator = "edge-line"
    else:
        span_long, span_short = long_axis["trimmed"], short_axis["trimmed"]
        estimator = "trimmed"
    coverage_list = None
    if edge_line is not None and edge_line.get("coverage") is not None:
        by_trim = sorted(range(2), key=lambda i: ext_trim[i], reverse=True)
        coverage_list = [edge_line["coverage"][i] for i in by_trim]
    low_cov, low_cov_reason = _low_coverage_support(coverage_list)
    fit_distances = np.abs((grid - origin) @ normal)
    diagnostic = _outline_diagnostic(
        residual_std, (span_long + span_short) / 2.0, fit_distances, tol)
    # Iteration 19: bounded-rectangle fit over the same selected
    # point set, in this function's principal-axis frame.  When
    # the fit clears its acceptance conditions and its short axis
    # is not truncated, its spans become the reported ones and
    # the footprint diagnostics (edge-line spans and coverage
    # support) are recomputed on the points inside the fitted
    # rectangle, so the automatic path's quality gate arbitrates
    # on the rectangle measurement exactly as it does on the
    # merged-cluster one.  The merged-cluster spans stay in the
    # report either way.
    merged_span_long, merged_span_short = span_long, span_short
    rectangle_fit = None
    rectangle_used = False
    rectangle_reason = None
    try:
        dist_kept = np.abs((kept - origin) @ normal)
        weights = 1.0 - np.minimum(
            dist_kept / tol, 1.0) if tol > 0 else np.ones(len(kept))
        rectangle_fit = _fit_bounded_rectangle(rot, weights)
    except Exception as exc:  # a failed fit must not sink the box
        rectangle_reason = f"rectangle fit failed: {exc}"
    if rectangle_fit is not None:
        theta = math.radians(rectangle_fit["theta_deg"])
        rot_m = np.array([[math.cos(theta), -math.sin(theta)],
                          [math.sin(theta), math.cos(theta)]])
        q = rot @ rot_m.T
        a0, a1, b0, b1 = rectangle_fit["rect_rotated"]
        in_rect = ((q[:, 0] >= a0) & (q[:, 0] <= a1)
                   & (q[:, 1] >= b0) & (q[:, 1] <= b1))
        rect_outline = np.array([[a0, b0], [a1, b0],
                                 [a1, b1], [a0, b1]])
        rect_edge = _edge_line_spans(
            q[in_rect], rect_outline, [(1.0, 0.0), (0.0, 1.0)],
            coverage=True)
        rect_axes = []
        for i, span_rect in enumerate(
                (rectangle_fit["span_axis0"],
                 rectangle_fit["span_axis1"])):
            record = {"rect_span": float(span_rect),
                      "trimmed": float(
                          np.quantile(q[in_rect][:, i], 1 - trim)
                          - np.quantile(q[in_rect][:, i], trim)),
                      "edge_line": None, "coverage": None,
                      "coverage_support": None,
                      "truncated": bool(rectangle_fit[
                          f"truncated_axis{i}"])}
            if rect_edge is not None:
                record["edge_line"] = float(rect_edge["spans"][i])
                cov = rect_edge.get("coverage")
                if cov is not None:
                    record["coverage"] = cov[i]["span"]
                    record["coverage_support"] = cov[i]["support"]
            rect_axes.append(record)
        rect_axes.sort(key=lambda r: r["rect_span"], reverse=True)
        if edge_line is not None:
            rectangle_reason = (
                "rectangle fit not used: the merged measurement "
                "already has edge-line spans, and on the measured "
                "real frames the rectangle fit reads a dense core "
                "of the object rather than its bounds (iteration "
                "19), so it stays advisory wherever the edge-line "
                "estimator works")
        elif rect_axes[1]["truncated"]:
            rectangle_reason = (
                "rectangle fit not used: its short axis is "
                "truncated at the observed region's boundary, so "
                "the short extent is only a lower bound")
        else:
            long_axis, short_axis = rect_axes
            span_long = long_axis["rect_span"]
            span_short = short_axis["rect_span"]
            estimator = "rectangle-fit"
            rectangle_used = True
            coverage_list = None
            if rect_edge is not None \
                    and rect_edge.get("coverage") is not None:
                by_rect = sorted(
                    range(2),
                    key=lambda i: rectangle_fit[f"span_axis{i}"],
                    reverse=True)
                coverage_list = [rect_edge["coverage"][i]
                                 for i in by_rect]
            low_cov, low_cov_reason = _low_coverage_support(
                coverage_list)
            diagnostic = _outline_diagnostic(
                residual_std, (span_long + span_short) / 2.0,
                fit_distances, tol)
    elif rectangle_reason is None:
        rectangle_reason = (
            "rectangle fit found no rectangle clearing its "
            "acceptance conditions")
    return {
        "span_long": float(span_long),
        "span_short": float(span_short),
        "span_long_trimmed": long_axis["trimmed"],
        "span_short_trimmed": short_axis["trimmed"],
        "span_long_edge_line": long_axis["edge_line"],
        "span_short_edge_line": short_axis["edge_line"],
        "span_long_coverage": long_axis["coverage"],
        "span_short_coverage": short_axis["coverage"],
        "coverage_support_long": long_axis["coverage_support"],
        "coverage_support_short": short_axis["coverage_support"],
        "low_coverage_support": low_cov,
        "low_coverage_support_reason": low_cov_reason,
        "estimator": estimator,
        "span_long_merged": float(merged_span_long),
        "span_short_merged": float(merged_span_short),
        "rectangle_fit": rectangle_fit,
        "rectangle_used": rectangle_used,
        "rectangle_reason": rectangle_reason,
        **diagnostic,
        "plane_residual_std": float(residual_std),
        "plane_tol": float(tol),
        "on_plane_points": int(len(on_plane)),
        "cluster_points": int(len(kept)),
        "region_points": int(len(region)),
        "box": [x0, y0, x1, y1],
    }


def auto_solve_rulers(point_map, detections, objects, *,
                      cache_dir: str | None = None,
                      evidence_store: str | None = None,
                      offline: bool = False, refresh: bool = False,
                      span_rel_uncertainty: float = AUTO_SPAN_REL_UNCERTAINTY,
                      solve_options: dict | None = None) -> dict:
    """Run detection-to-solve with no hand-picked corners.

    ``detections`` is a :func:`detect_rulers` result (its boxes
    are in image pixels; they are converted into the point map's
    pixel frame from the result's ``image_size``).  ``objects``
    names, per detected label, the dimensions to solve from and
    the lookup route for each, in the packaged workflow's form::

        {"label": "laptop", "object": "MacBook Pro 14-inch",
         "dimensions": [
             {"dimension": "width", "extent": "long",
              "lookup": {"query": "..."}},
             {"dimension": "depth", "extent": "short",
              "lookup": {"source_url": ..., "target_m": ...}}]}

    ``extent`` is "long" or "short" -- which of the box
    measurement's two extents the dimension corresponds to (the
    caller's knowledge of the object: a laptop's width is its
    long extent).  Candidate arbitration follows the selection
    rule in the section header; the report carries every
    candidate's measurement, gate reasons, implied scales and
    the selection outcome, the observations built from the
    selected candidates, and the gated solver's verdict.

    Iteration 20 adds one fallback: an object whose box route
    contributed nothing to the solve (no usable candidate, or
    its observations were all discarded by the solver's outlier
    rejection) is retried through its colour-image edge lines
    (detect_outline on the candidate box, then the rectangle
    footprint over the selected quadrilateral), and the report
    records per object which route produced its spans
    (``route``: "box" or "colour-outline", with the outline
    attempt under ``outline``).  Objects the box route served
    are never re-measured.  Iteration 23 widens the fallback:
    each box's outline is a small set of candidate
    quadrilaterals (the incumbent selection plus the pairings
    and far-end choices its fixed rules discard), every
    candidate is measured, and the measurement arbitrates --
    the winner is ranked by its own dimensions' implied-scale
    spread, then agreement with the contributing objects, then
    the footprint's support distribution -- before the gates
    judge it as before; every candidate's measurement and
    rank are recorded in the attempt.
    """
    arr = np.asarray(point_map, dtype=float)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("point_map must have shape (H, W, 3)")
    if not detections or not detections.get("available"):
        reason = (detections or {}).get(
            "reason", "detector unavailable")
        return {"available": False, "reason": reason, "objects": [],
                "observations": [], "solve": None, "verdict": "rejected"}
    image_size = detections.get("image_size") or [arr.shape[1], arr.shape[0]]
    scale_x = arr.shape[1] / float(image_size[0])
    scale_y = arr.shape[0] / float(image_size[1])
    store = evidence_store or os.path.join(
        cache_dir or default_cache_dir(), "evidence")
    by_label = {entry["label"]: entry
                for entry in detections.get("detections", [])}

    rows = []
    for spec in objects:
        label = spec["label"]
        name = spec.get("object", label)
        dims = []
        lookup_ok = True
        for dim_spec in spec["dimensions"]:
            meas = {"_span": 1.0,
                    "lookup": dim_spec.get("lookup", {}),
                    "span_rel_uncertainty": float(span_rel_uncertainty)}
            ruler = {"name": name, "object": name}
            _obs, status, dist = _workflow_lookup(
                meas, ruler, dim_spec["dimension"], store,
                cache_dir, offline, refresh)
            dims.append({"dimension": dim_spec["dimension"],
                         "extent": dim_spec["extent"],
                         "lookup_status": status,
                         "distribution": dist})
            if dist is None:
                lookup_ok = False
        candidates = []
        entry = by_label.get(label)
        if entry is not None:
            for index, (box_img, score) in enumerate(
                    zip(entry["boxes_xyxy"], entry["scores"])):
                box_map = [float(box_img[0]) * scale_x,
                           float(box_img[1]) * scale_y,
                           float(box_img[2]) * scale_x,
                           float(box_img[3]) * scale_y]
                cand = {"index": index,
                        "box_image": [float(v) for v in box_img],
                        "box_map": box_map,
                        "detector_score": float(score),
                        "measurement": None, "error": None,
                        "gate_reasons": [], "implied_scales": {}}
                try:
                    cand["measurement"] = box_spans_from_point_map(
                        arr, box_map)
                except Exception as exc:  # one bad box must not
                    # sink the object's other candidates
                    cand["error"] = str(exc)
                reasons = []
                measured = cand["measurement"]
                if measured is None:
                    reasons.append(f"measurement failed: {cand['error']}")
                else:
                    if measured["suspect_outline"]:
                        reasons.append(
                            "suspect outline: "
                            + str(measured["suspect_reason"]))
                    if measured["span_long_edge_line"] is None:
                        reasons.append(
                            "edge-line estimator unavailable on the "
                            "box footprint")
                    supports = [measured["coverage_support_long"],
                                measured["coverage_support_short"]]
                    if (all(s is not None for s in supports)
                            and min(supports) < AUTO_MIN_COVERAGE_SUPPORT):
                        reasons.append(
                            f"coverage support {min(supports):.2f} below "
                            f"the {AUTO_MIN_COVERAGE_SUPPORT} floor")
                    if measured["low_coverage_support"]:
                        reasons.append(
                            "low coverage support: "
                            + str(measured["low_coverage_support_reason"]))
                    for dim in dims:
                        if dim["distribution"] is None:
                            continue
                        span = (measured["span_long"]
                                if dim["extent"] == "long"
                                else measured["span_short"])
                        if span and span > 0:
                            cand["implied_scales"][dim["dimension"]] = (
                                dim["distribution"].median_m / span)
                    spread = _implied_scale_spread_log(
                        cand["implied_scales"])
                    cand["implied_scale_spread_log"] = spread
                    if (spread is not None
                            and spread > AUTO_MAX_SELF_DISAGREEMENT_LOG):
                        reasons.append(
                            f"the candidate's own dimensions disagree: "
                            f"implied scales spread {spread:.2f} in log "
                            f"space, above the "
                            f"{AUTO_MAX_SELF_DISAGREEMENT_LOG} ceiling -- "
                            f"the box is not a measurement of this "
                            f"object (iteration 21)")
                cand["gate_reasons"] = reasons
                cand["usable"] = not reasons
                candidates.append(cand)
        rows.append({"object": name, "label": label,
                     "dimensions": dims, "candidates": candidates,
                     "lookup_ok": lookup_ok,
                     "selected_candidate": None,
                     "selection_basis": None,
                     "status": "pending"})

    claimed: set = set()
    selected_log_scales: list[float] = []

    def _two_extent(row) -> bool:
        return len({d["extent"] for d in row["dimensions"]}) >= 2

    ordered = sorted(rows, key=lambda r: 0 if _two_extent(r) else 1)
    for row in ordered:
        if not row["lookup_ok"]:
            row["status"] = "lookup failed"
            continue
        usable = [
            cand for cand in row["candidates"]
            if cand["usable"]
            and (row["label"], cand["index"]) not in claimed
            and len(cand["implied_scales"]) == len(row["dimensions"])
        ]
        if not usable:
            row["status"] = "no usable candidate box"
            continue
        if _two_extent(row):
            def score(cand):
                logs = [math.log(v)
                        for v in cand["implied_scales"].values()]
                mean = sum(logs) / len(logs)
                return sum(abs(v - mean) for v in logs)
            basis = "implied-scale agreement between the object's " \
                    "own dimensions"
        elif selected_log_scales:
            reference = (sum(selected_log_scales)
                         / len(selected_log_scales))

            def score(cand):
                return sum(abs(math.log(v) - reference)
                           for v in cand["implied_scales"].values())
            basis = "agreement with the scale implied by the " \
                    "already-selected objects"
        else:
            def score(cand):
                return -cand["detector_score"]
            basis = "detector score only (no selected object to " \
                    "anchor the scale)"
        best = min(usable, key=score)
        best["selection_score"] = float(score(best))
        row["selected_candidate"] = best["index"]
        row["selection_basis"] = basis
        row["status"] = "selected"
        claimed.add((row["label"], best["index"]))
        selected_log_scales.extend(
            math.log(v) for v in best["implied_scales"].values())

    observations: list[RulerObservation] = []
    obs_rows: list[int] = []
    for row_index, row in enumerate(rows):
        if row["selected_candidate"] is None:
            continue
        cand = next(c for c in row["candidates"]
                    if c["index"] == row["selected_candidate"])
        measured = cand["measurement"]
        for dim in row["dimensions"]:
            span = (measured["span_long"] if dim["extent"] == "long"
                    else measured["span_short"])
            obs = RulerObservation(
                name=f"{row['object']} {dim['dimension']} (detected box)",
                query=row["object"],
                dimension=dim["dimension"],
                relative_span=float(span),
                span_rel_uncertainty=float(span_rel_uncertainty),
            )
            obs.size = dim["distribution"]
            observations.append(obs)
            obs_rows.append(row_index)

    options = {"accept_std_log": 0.05, "outlier_z": 3.0, "min_rulers": 2}
    if solve_options:
        options.update(solve_options)
    result = solve_scale(observations, **options) if observations else None

    # Iteration 20: the colour-outline fallback.  An object whose
    # box route contributed nothing to the solve -- no usable
    # candidate, or every one of its observations discarded by
    # the solver's outlier rejection (the keyboard's measured
    # position through iteration 19: its box measurement is
    # selected, then rejected) -- is retried through its
    # colour-image edge lines: detect_outline on each of the
    # object's candidate boxes, the rectangle footprint over
    # the selected quadrilateral, implied-scale arbitration
    # against the contributing objects, and observations
    # rebuilt from the winning measurement.  The order stays
    # runs first for every object and is untouched where it
    # contributes (the laptop's path is unchanged); the outline
    # route is a fallback for objects the box route failed, and
    # the report records which route produced each object's
    # spans.  A truncated outline (the object leaves the frame)
    # cannot carry a long-extent dimension -- that span is only
    # a lower bound there -- so such an object falls back only
    # on its short-extent dimensions.  If the fallback solve is
    # rejected where the box solve was accepted, the accepted
    # result stands and the fallback is recorded as superseded.
    for row in rows:
        row["route"] = ("box" if row["selected_candidate"] is not None
                        else None)
        row["outline"] = None
    image_path = detections.get("image")
    if image_path:
        rejected_names = set()
        if result is not None:
            rejected_names = {
                entry["name"]
                for entry in result.to_dict()["rulers_rejected"]}
        replaced: dict[int, list[RulerObservation]] = {}
        for row_index, row in enumerate(rows):
            mine = [j for j, r in enumerate(obs_rows) if r == row_index]
            contributed = any(
                observations[j].name not in rejected_names for j in mine)
            if contributed or not row["lookup_ok"]:
                continue
            # Every candidate box gets an outline attempt, in a
            # principled order -- the box route's selected
            # candidate first, then the rest by detector score --
            # because the candidate the box route selected may
            # not be the object at all (on frame 120 of the real
            # capture the keyboard's selected box is a full-frame
            # false positive whose true box was gated out at the
            # box stage).  Successful attempts are arbitrated by
            # implied-scale agreement with the objects that did
            # contribute, the same rule the box route arbitrates
            # single-extent objects by; with no anchor, the first
            # successful attempt in the order stands.
            anchor_logs = [
                math.log(observations[j].size.median_m
                         / observations[j].relative_span)
                for j in range(len(observations))
                if observations[j].name not in rejected_names
                and observations[j].size is not None]
            anchor = (sum(anchor_logs) / len(anchor_logs)
                      if anchor_logs else None)
            ordered_cands = sorted(
                row["candidates"],
                key=lambda c: (0 if c["index"]
                               == row["selected_candidate"] else 1,
                               -c["detector_score"]))
            attempts: list[dict] = []
            successes: list[tuple[float, int, list]] = []
            for cand in ordered_cands:
                attempt: dict = {"box_candidate": cand["index"]}
                outline = detect_outline(image_path,
                                         box=cand["box_image"])
                attempt["available"] = outline.get("available")
                if not outline.get("found"):
                    attempt["reason"] = outline.get(
                        "reason", "no outline selected")
                    attempts.append(attempt)
                    continue
                # Iteration 23: the outline for this box is no
                # longer a single quadrilateral.  The runner
                # proposes candidates -- the incumbent selection
                # first, then the pairings and far-end choices
                # its fixed rules discard -- and every candidate
                # is MEASURED on the point map; the winner is
                # the candidate whose measurement is most
                # self-consistent, ranked by (1) the implied-
                # scale spread between the object's own
                # dimensions (the iteration-21 measure), (2)
                # agreement with the contributing objects'
                # scale, (3) the footprint's support
                # distribution (the emptiest bin's share, higher
                # wins), (4) generation order.  One eligibility
                # rule runs before the ranking: a candidate
                # lying inside the incumbent outline is a
                # sub-region of the incumbent's object, not an
                # alternative outline of it (see
                # OUTLINE_CANDIDATE_MAX_INCUMBENT_COVERAGE).
                # The gates then judge the WINNER exactly as
                # they judged the
                # single outline before (suspect outline, the
                # spread ceiling, truncation): a rejection names
                # the most consistent measurement's blocking
                # property, and the attempt records every
                # candidate's measurement and rank under
                # ``candidates``.  A candidate that cannot serve
                # all the object's dimensions (a truncated
                # outline cannot carry a long-extent dimension;
                # a dimension without a size distribution) is
                # recorded with its reason and does not rank.
                quad_specs = outline.get("candidates") or [{
                    "quad": outline["quad"],
                    "truncated": outline["truncated"],
                    "selection": {"rule": "incumbent"}}]
                incumbent_quad = None
                if (quad_specs[0].get("selection") or {}).get(
                        "rule") == "incumbent":
                    incumbent_quad = quad_specs[0]["quad"]
                cand_entries: list[dict] = []
                ranked: list[tuple[tuple, dict, list]] = []
                for cand_index, quad_spec in enumerate(quad_specs):
                    entry: dict = {
                        "index": cand_index,
                        "quad_image": quad_spec["quad"],
                        "truncated": quad_spec["truncated"],
                        "selection": quad_spec.get("selection"),
                        "measurement": None, "error": None,
                        "reason": None, "winner": False}
                    quad_map = [
                        [min(max(qx * scale_x, 0.0),
                             arr.shape[1] - 1.0),
                         min(max(qy * scale_y, 0.0),
                             arr.shape[0] - 1.0)]
                        for qx, qy in quad_spec["quad"]]
                    entry["quad_map"] = quad_map
                    try:
                        meas = rectangle_spans_from_point_map(
                            arr, quad_map, expand=OUTLINE_EXPAND)
                    except Exception as exc:  # one bad outline
                        # must not sink the other objects' solve
                        entry["error"] = str(exc)
                        cand_entries.append(entry)
                        continue
                    entry["measurement"] = meas
                    if (incumbent_quad is not None
                            and cand_index > 0):
                        covered = _quad_coverage(
                            quad_spec["quad"], incumbent_quad)
                        entry["incumbent_coverage"] = covered
                        if (covered
                                >= OUTLINE_CANDIDATE_MAX_INCUMBENT_COVERAGE):
                            entry["reason"] = (
                                "candidate outline lies inside "
                                "the incumbent outline "
                                f"({covered:.0%} covered): a "
                                "sub-region of the same object, "
                                "not an alternative outline of "
                                "it (iteration 23)")
                            cand_entries.append(entry)
                            continue
                    span_long = max(meas["span_a"], meas["span_b"])
                    span_short = min(meas["span_a"], meas["span_b"])
                    new_obs: list[RulerObservation] = []
                    blocked = None
                    for dim in row["dimensions"]:
                        if dim["distribution"] is None:
                            blocked = ("a dimension has no size "
                                       "distribution")
                            break
                        if (quad_spec["truncated"]
                                and dim["extent"] == "long"):
                            blocked = ("outline is truncated at the "
                                       "frame edge, so the long "
                                       "extent is only a lower bound")
                            break
                        span = (span_long if dim["extent"] == "long"
                                else span_short)
                        obs = RulerObservation(
                            name=f"{row['object']} {dim['dimension']} "
                                 f"(colour outline)",
                            query=row["object"],
                            dimension=dim["dimension"],
                            relative_span=float(span),
                            span_rel_uncertainty=float(
                                span_rel_uncertainty),
                        )
                        obs.size = dim["distribution"]
                        new_obs.append(obs)
                    if blocked is not None or not new_obs:
                        entry["reason"] = (blocked
                                           or "no usable dimension")
                        cand_entries.append(entry)
                        continue
                    spread = _implied_scale_spread_log({
                        obs.dimension: (obs.size.median_m
                                        / obs.relative_span)
                        for obs in new_obs
                        if obs.size is not None
                        and obs.relative_span > 0})
                    entry["implied_scale_spread_log"] = spread
                    agreement = 0.0
                    if anchor is not None:
                        agreement = sum(
                            abs(math.log(
                                o.size.median_m / o.relative_span)
                                - anchor)
                            for o in new_obs)
                    entry["agreement"] = float(agreement)
                    shares = [s for s in (
                        meas.get("support_min_share_a"),
                        meas.get("support_min_share_b"))
                        if s is not None]
                    support = min(shares) if shares else None
                    entry["support_min_share"] = support
                    rank = (spread if spread is not None else 0.0,
                            float(agreement),
                            -(support if support is not None
                              else -1.0),
                            float(cand_index))
                    entry["rank"] = [float(v) for v in rank]
                    cand_entries.append(entry)
                    ranked.append((rank, entry, new_obs))
                attempt["candidates"] = cand_entries
                if not ranked:
                    attempt["reason"] = (
                        cand_entries[0].get("reason")
                        or cand_entries[0].get("error")
                        or "no candidate outline could be measured")
                    attempts.append(attempt)
                    continue
                ranked.sort(key=lambda t: t[0])
                _rank, winner, new_obs = ranked[0]
                winner["winner"] = True
                attempt["quad_image"] = winner["quad_image"]
                attempt["truncated"] = winner["truncated"]
                attempt["quad_map"] = winner["quad_map"]
                attempt["measurement"] = winner["measurement"]
                attempt["implied_scale_spread_log"] = winner.get(
                    "implied_scale_spread_log")
                meas = winner["measurement"]
                spread = winner.get("implied_scale_spread_log")
                if meas["suspect_outline"]:
                    # Iteration 25: the blocked winner is
                    # recorded in full under ``suspect_blocked``
                    # -- the multi-frame pooling
                    # (auto_solve_rulers_multiframe) is the one
                    # place that can set this flag aside, under
                    # the repeat rule stated in its section, and
                    # it works from this payload.  A single frame
                    # cannot satisfy that rule, so the
                    # single-frame outcome here is unchanged:
                    # the attempt fails, with the reason naming
                    # the missing repeat evidence.
                    attempt["suspect_blocked"] = {
                        "spans": {
                            obs.dimension: float(obs.relative_span)
                            for obs in new_obs},
                        "implied_scale_spread_log": spread,
                        "plane_residual_rel": meas.get(
                            "plane_residual_rel"),
                        "suspect_reason": meas["suspect_reason"],
                        "box_candidate": cand["index"],
                    }
                    attempt["reason"] = (
                        "suspect outline: "
                        + str(meas["suspect_reason"])
                        + " (set aside only by the multi-frame "
                        "repeat rule, iteration 25; one frame "
                        "carries no repeat evidence)")
                    attempts.append(attempt)
                    continue
                if (spread is not None
                        and spread > AUTO_MAX_SELF_DISAGREEMENT_LOG):
                    attempt["reason"] = (
                        f"the outline's own dimensions disagree: "
                        f"implied scales spread {spread:.2f} in log "
                        f"space, above the "
                        f"{AUTO_MAX_SELF_DISAGREEMENT_LOG} ceiling -- "
                        f"the outline is not a measurement of this "
                        f"object (iteration 21)")
                    attempts.append(attempt)
                    continue
                attempt["agreement"] = winner["agreement"]
                attempt["used"] = False
                attempts.append(attempt)
                successes.append(
                    (winner["agreement"], cand["index"], new_obs))
            row["outline"] = {"attempts": attempts,
                              "used_candidate": None}
            if not successes:
                continue
            successes.sort(key=lambda t: t[0])
            _agr, used_index, new_obs = successes[0]
            for attempt in attempts:
                if attempt["box_candidate"] == used_index:
                    attempt["used"] = True
            row["outline"]["used_candidate"] = used_index
            replaced[row_index] = new_obs
        if replaced:
            kept_obs: list[RulerObservation] = []
            kept_rows: list[int] = []
            for j, obs in enumerate(observations):
                if obs_rows[j] not in replaced:
                    kept_obs.append(obs)
                    kept_rows.append(obs_rows[j])
            for row_index, new_obs in replaced.items():
                kept_obs.extend(new_obs)
                kept_rows.extend([row_index] * len(new_obs))
            fallback_result = solve_scale(kept_obs, **options)
            if (result is None or fallback_result.accepted
                    or not result.accepted):
                observations, obs_rows = kept_obs, kept_rows
                result = fallback_result
                for row_index in replaced:
                    rows[row_index]["route"] = "colour-outline"
            else:
                for row_index in replaced:
                    rows[row_index]["outline"]["superseded"] = (
                        "the fallback solve was rejected where the "
                        "box solve was accepted; the accepted "
                        "result stands")
    report_rows = []
    for row in rows:
        report_rows.append({
            "object": row["object"],
            "label": row["label"],
            "status": row["status"],
            "selected_candidate": row["selected_candidate"],
            "selection_basis": row["selection_basis"],
            "lookups": {
                dim["dimension"]: {
                    "extent": dim["extent"],
                    "status": dim["lookup_status"],
                    "distribution": (dim["distribution"].to_dict()
                                     if dim["distribution"] else None),
                } for dim in row["dimensions"]
            },
            "candidates": row["candidates"],
            "route": row["route"],
            "outline": row["outline"],
        })
    return {
        "available": True,
        "image_size": [float(image_size[0]), float(image_size[1])],
        "objects": report_rows,
        "observations": [
            {"name": obs.name, "dimension": obs.dimension,
             "relative_span": obs.relative_span,
             "span_rel_uncertainty": obs.span_rel_uncertainty}
            for obs in observations
        ],
        "solve": result.to_dict() if result is not None else None,
        "verdict": ("accepted" if result is not None and result.accepted
                    else "rejected"),
    }




# ---------------------------------------------------------------------------
# Multi-frame automatic solving (iteration 24)
#
# Everything automatic before this iteration ran on ONE frame: one
# photograph for detection, one point map for measurement.  On the
# pipeline mesh that path is blocked in a specific way (iterations
# 21-23): the deck's outline winner on the run's photograph
# measures self-consistently but trips the suspect-outline
# diagnostic, and the gates stay as they are.  The suspect
# diagnostic is a property of the samples under one outline from
# one viewpoint, though, and a pipeline run has many viewpoints --
# so the automatic mesh path now tries a deterministic spread of
# the run's frames and pools what passes.
#
# Pooling rule, stated plainly because it decides the verdict:
# repeated measurements of the same object dimension across frames
# are repeated measurements of ONE ruler, not independent rulers.
# They share the object's looked-up size distribution exactly (the
# same lookup), and on a single reconstruction they share its
# systematic error as well -- on the 98-frame mesh the keyboard's
# depth reads a median span of 10.702 units across the spread
# (implied scale +9.7 percent against the trajectory reference)
# with a cross-frame span spread of only about 2 percent, every
# frame off in the same direction.  Feeding the repeats to the
# solver as independent rulers would let one ruler satisfy the
# two-ruler minimum by repetition and would shrink the posterior
# as if the shared size uncertainty averaged out; measured on
# this mesh, that naive pool ACCEPTS at +9.8 percent against the
# reference on the keyboard alone (8 repeats used, 1 rejected,
# posterior std 0.013) -- a confident wrong scale.  So each
# (object, dimension) group is combined first -- median span,
# which also kills a single frame's wild outline (one frame's
# keyboard span reads double, 21.471 against ten frames'
# 10.6-10.8) -- at the single-measurement span uncertainty, and
# the solver counts groups.  The solver's outlier rejection then
# arbitrates between distinct rulers, as before.
# ---------------------------------------------------------------------------

AUTO_FRAME_SPREAD_EVERY = 12
AUTO_FRAME_SPREAD_MAX = 10


def select_frame_spread(frame_names, primary=None, *,
                        every=AUTO_FRAME_SPREAD_EVERY,
                        max_frames=AUTO_FRAME_SPREAD_MAX) -> list[str]:
    """Choose a deterministic spread of a run's frames.

    Every ``every``-th frame of the sorted model order, plus the
    primary frame (the one the specification names) wherever it
    falls; if the result would exceed ``max_frames``, the stride
    doubles until it fits, and the primary is never dropped (when
    the cap is full, the selected frame nearest the primary in
    model order gives way to it).  The choice depends only on the
    frame list and the parameters -- never on any measurement
    outcome.
    """
    names = sorted(frame_names)
    if not names:
        return []
    if primary not in names:
        primary = None
    stride = max(1, int(every))
    cap = max(1, int(max_frames))
    picked = names[::stride]
    while (len(picked)
           + (1 if primary is not None and primary not in picked
              else 0)) > cap and stride < len(names):
        stride *= 2
        picked = names[::stride]
    if primary is not None and primary not in picked:
        if len(picked) < cap:
            picked.append(primary)
        elif picked:
            p_idx = names.index(primary)
            nearest = min(
                picked, key=lambda f: abs(names.index(f) - p_idx))
            picked[picked.index(nearest)] = primary
        else:
            picked = [primary]
        picked.sort(key=names.index)
    return picked


def _auto_box_summary(measurement):
    """The decision-relevant fields of a box measurement."""
    if measurement is None:
        return None
    return {
        "spans": [measurement["span_long"], measurement["span_short"]],
        "suspect_outline": bool(measurement["suspect_outline"]),
        "plane_residual_rel": measurement.get("plane_residual_rel"),
        "estimator": measurement.get("estimator"),
    }


def _auto_outline_summary(entry):
    """The decision-relevant fields of an outline candidate entry."""
    measurement = entry.get("measurement")
    if measurement is None:
        return None
    span_a, span_b = measurement["span_a"], measurement["span_b"]
    shares = [s for s in (measurement.get("support_min_share_a"),
                          measurement.get("support_min_share_b"))
              if s is not None]
    return {
        "spans": [span_a, span_b],
        "spans_long_short": [max(span_a, span_b), min(span_a, span_b)],
        "suspect_outline": bool(measurement["suspect_outline"]),
        "plane_residual_rel": measurement.get("plane_residual_rel"),
        "suspect_warp": bool(measurement.get("suspect_warp")),
        "warp_rel": measurement.get("warp_rel"),
        "corner_substitutions": len(
            measurement.get("corner_substitutions") or []),
        "support_min_share": min(shares) if shares else None,
        "spread_log": entry.get("implied_scale_spread_log"),
        "selection": entry.get("selection"),
        "truncated": bool(entry.get("truncated")),
    }


def _auto_frame_table_row(frame_name, auto_report, detections,
                          render_info=None) -> dict:
    """Compact one frame of a multi-frame automatic run.

    The full per-frame report is about 140 KB of candidate
    measurements; the table keeps what a reader needs to see why
    each frame did or did not contribute: the detection outcome,
    every box candidate's gate outcome and headline diagnostics,
    every outline attempt's winner and blocking reason, and the
    observations the frame produced.
    """
    detections = detections or {}
    row = {
        "frame": frame_name,
        "render": render_info,
        "detection_available": bool(detections.get("available")),
        "detection_reason": detections.get("reason"),
        "boxes_detected": {
            entry["label"]: len(entry.get("boxes_xyxy", []))
            for entry in detections.get("detections", [])},
        "verdict": auto_report.get("verdict"),
        "objects": {},
    }
    for obj_row in auto_report.get("objects", []):
        entry = {
            "object": obj_row["object"],
            "status": obj_row["status"],
            "route": obj_row.get("route"),
            "boxes": [],
            "outline_attempts": [],
            "observations": [],
        }
        for cand in obj_row.get("candidates", []):
            entry["boxes"].append({
                "index": cand["index"],
                "score": cand["detector_score"],
                "box_image": cand["box_image"],
                "usable": bool(cand.get("usable")),
                "gate_reasons": cand.get("gate_reasons", []),
                "spread_log": cand.get("implied_scale_spread_log"),
                "measurement": _auto_box_summary(
                    cand.get("measurement")),
                "error": cand.get("error"),
            })
        outline = obj_row.get("outline") or {}
        for attempt in outline.get("attempts", []):
            att = {"box_candidate": attempt.get("box_candidate"),
                   "reason": attempt.get("reason"),
                   "used": bool(attempt.get("used")),
                   "winner": None}
            entries = attempt.get("candidates") or []
            winner = next((e for e in entries if e.get("winner")),
                          None)
            if winner is not None:
                att["winner"] = _auto_outline_summary(winner)
            elif attempt.get("measurement") is not None:
                att["winner"] = _auto_outline_summary(attempt)
            entry["outline_attempts"].append(att)
        for obs in auto_report.get("observations", []):
            if not obs["name"].startswith(obj_row["object"] + " "):
                continue
            dist = (obj_row["lookups"].get(obs["dimension"])
                    or {}).get("distribution")
            entry["observations"].append({
                "dimension": obs["dimension"],
                "relative_span": obs["relative_span"],
                "implied_scale": (dist["median_m"]
                                  / obs["relative_span"]
                                  if dist else None),
                "route": ("colour-outline"
                          if "(colour outline)" in obs["name"]
                          else "box"),
            })
        row["objects"][obj_row["label"]] = entry
    return row


def _representative_measurement(obj_row, route):
    """The full measurement dict behind one object's observation."""
    if route == "box":
        selected = obj_row.get("selected_candidate")
        for cand in obj_row.get("candidates", []):
            if cand["index"] == selected:
                return cand.get("measurement")
        return None
    outline = obj_row.get("outline") or {}
    for attempt in outline.get("attempts", []):
        if attempt.get("used"):
            return attempt.get("measurement")
    return None


# ---------------------------------------------------------------------------
# The suspect gate on the colour-outline route (iteration 25)
#
# Iteration 24 left the pipeline mesh blocked by exactly one
# gate: the deck's outline winners measure self-consistently
# (spread 0.118 / 0.121) and repeat across two viewpoints with
# spans agreeing to about 0.2 percent, but their plane residual
# ratio reads 0.062 against the suspect threshold 0.04, and the
# automatic path's quality gate treats the flag as absolute.
# The hand-picked route never has: it reports the flag and
# accepts this same mesh at 0.058 (packaged solve -1.49
# percent).  This iteration settles what the flag may and may
# not do on the colour-outline route, from the measurements on
# record (the full table is in ACCIDENTAL_RULERS.md):
#
# * Right but flagged: the hand-picked mesh deck (0.058,
#   accepted at -1.31 / -1.49 percent; the full-run deck at
#   0.060, accepted on its width rulers) and the mesh outline
#   winners (0.062, spread 0.12, spans inside the hand case's
#   spread, repeated twice).  Every right-but-flagged reading
#   sits at or below 0.062.
# * Wrong and flagged, where the flag's verdict was the
#   correct one: the cooler whole front (0.115) and grille
#   band (0.094) -- mixed-surface fits whose spans are not one
#   face.
# * Wrong outline candidates on the mesh photograph: the
#   hinge-strip deck (0.065, spread 0.186), the interior pair
#   (0.066, spread 0.132) -- both flagged AND self-inconsistent
#   past the bound below.
# * Wrong but NOT flagged: the sliver (0.035, spread 0.548) --
#   the suspect flag was never the thing that separated it;
#   self-consistency was.
# * The box route's merged region (0.041-0.043, spread
#   0.33-0.34, implied -27 / -48 percent, and it repeats
#   across frames): repeatability alone rescues nothing, and
#   iteration 22's settlement stands -- this rule is for the
#   colour-outline route only, and the box route is untouched.
#
# The separating rule the table supports is a conjunction.
# The suspect flag alone does not block a colour-outline
# measurement in the multi-frame pool when ALL of these hold:
#
# (a) self-consistency: the winner's own dimensions imply
#     scales spread at most
#     OUTLINE_SUSPECT_OVERRIDE_MAX_SPREAD_LOG (0.125) in log
#     space.  The honest flagged winners sit at 0.118-0.121;
#     every wrong flagged candidate sits at 0.130 or above
#     (the keycap sub-rectangle at 0.13, the interior pair at
#     0.132).  The gap is narrow and the docs say so; that is
#     why (a) never acts alone.
# (b) repetition: the same object, measured by the same route,
#     on at least OUTLINE_SUSPECT_OVERRIDE_MIN_FRAMES (2)
#     independent frames, with every dimension's spans
#     agreeing within OUTLINE_SUSPECT_OVERRIDE_MAX_REPEAT_LOG
#     (0.03) in log space.  The deck winners repeat at 0.002.
#     A single frame can never satisfy this, so every
#     single-frame behaviour -- the LiDAR proof frames, frame
#     420 -- is unchanged by construction.
# (c) the solver still arbitrates: the pooled observations go
#     through solve_scale with its posterior gate and outlier
#     rejection exactly as before.
#
# The override is evaluated once, at pool level, only for an
# object that contributed nothing through any gate-passing
# route (an object already measured cleanly is never
# re-measured under a relaxed rule).  Every evaluation --
# applied or refused, with its reason -- is recorded in the
# report under ``outline_suspect_overrides``, the pooled
# groups carry the evidence under ``suspect_override``, and
# the per-frame table marks the attempts it touched.  Nothing
# about the override is silent.
# ---------------------------------------------------------------------------

OUTLINE_SUSPECT_OVERRIDE_MAX_SPREAD_LOG = 0.125
OUTLINE_SUSPECT_OVERRIDE_MAX_REPEAT_LOG = 0.03
OUTLINE_SUSPECT_OVERRIDE_MIN_FRAMES = 2


def _suspect_override_evaluation(object_name, label, payloads,
                                 contributed):
    """Judge one object's suspect-blocked outline winners.

    ``payloads`` holds one entry per frame (that frame's most
    self-consistent suspect-blocked winner for the object, as
    recorded under ``suspect_blocked`` by the single-frame
    path).  Returns ``(applied, record)``: the record is the
    report's account of the judgement, applied or refused.
    """
    dims = sorted({d for p in payloads for d in p["spans"]})
    record = {
        "object": object_name,
        "label": label,
        "frames": [p["frame"] for p in payloads],
        "applied": False,
        "reason": None,
        "spans": {dim: [p["spans"][dim] for p in payloads
                        if dim in p["spans"]] for dim in dims},
        "span_agreement_log": {},
        "implied_scale_spread_log": [
            p["implied_scale_spread_log"] for p in payloads],
        "plane_residual_rel": [p["plane_residual_rel"]
                               for p in payloads],
    }
    if contributed:
        record["reason"] = (
            "the object already contributed through a "
            "gate-passing route; the override is only for "
            "objects the automatic path could not measure "
            "at all")
        return False, record
    if len(payloads) < OUTLINE_SUSPECT_OVERRIDE_MIN_FRAMES:
        record["reason"] = (
            f"the measurement repeats on {len(payloads)} "
            f"frame(s); the rule needs at least "
            f"{OUTLINE_SUSPECT_OVERRIDE_MIN_FRAMES}")
        return False, record
    if len({tuple(sorted(p["spans"])) for p in payloads}) != 1:
        record["reason"] = (
            "the blocked winners do not carry the same "
            "dimensions on every frame")
        return False, record
    for p in payloads:
        spread = p["implied_scale_spread_log"]
        if (spread is not None
                and spread
                > OUTLINE_SUSPECT_OVERRIDE_MAX_SPREAD_LOG):
            record["reason"] = (
                f"frame {p['frame']}: the winner's own "
                f"dimensions spread {spread:.3f} in log "
                f"space, above the override bound "
                f"{OUTLINE_SUSPECT_OVERRIDE_MAX_SPREAD_LOG}")
            return False, record
    for dim, spans in record["spans"].items():
        if len(spans) < OUTLINE_SUSPECT_OVERRIDE_MIN_FRAMES:
            record["reason"] = (
                f"dimension {dim} repeats on {len(spans)} "
                "frame(s) only")
            return False, record
        agreement = (max(math.log(s) for s in spans)
                     - min(math.log(s) for s in spans))
        record["span_agreement_log"][dim] = agreement
        if agreement > OUTLINE_SUSPECT_OVERRIDE_MAX_REPEAT_LOG:
            record["reason"] = (
                f"dimension {dim}: the repeats disagree by "
                f"{agreement:.3f} in log space, above the "
                f"{OUTLINE_SUSPECT_OVERRIDE_MAX_REPEAT_LOG} "
                "band")
            return False, record
    record["applied"] = True
    record["reason"] = (
        "every condition holds: the winners are "
        "self-consistent inside the bound, the same "
        f"dimensions repeat on {len(payloads)} frames, and "
        "every span agrees inside the band")
    return True, record


def auto_solve_rulers_multiframe(frames, objects, *,
                                 cache_dir: str | None = None,
                                 evidence_store: str | None = None,
                                 offline: bool = False,
                                 refresh: bool = False,
                                 span_rel_uncertainty: float
                                 = AUTO_SPAN_REL_UNCERTAINTY,
                                 solve_options: dict | None = None
                                 ) -> dict:
    """Run the automatic solve over several frames of one scene.

    ``frames`` is a list of ``{"frame", "point_map", "detections",
    "render"}`` entries (the point map may be None when the
    frame's detection is unavailable; such a frame is recorded in
    the table and contributes nothing).  Each available frame runs
    the single-frame path (:func:`auto_solve_rulers`) untouched --
    same gates, same arbitration -- and the observations that pass
    are pooled by (object, dimension): the group's combined
    observation carries the median span at the single-measurement
    uncertainty, for the reasons in the section header.  The
    gated solver then judges the combined observations exactly as
    it judges a single frame's.  The report carries the per-frame
    table, the ruler groups with every frame's span, and the
    combined solve.

    One addition at pool level (iteration 25): an object that
    contributed nothing, but whose colour-outline winner was
    blocked by the suspect flag alone on two or more frames, is
    judged under the repeat rule of the iteration-25 section;
    a qualifying object's blocked measurements enter the pool
    as ruler groups with the override evidence attached, and
    every evaluation is recorded under
    ``outline_suspect_overrides``.
    """
    table = []
    groups: dict = {}
    group_order: list = []
    blocked: dict = {}
    for frame in frames:
        name = frame["frame"]
        detections = frame.get("detections") or {}
        if detections.get("available") \
                and frame.get("point_map") is not None:
            rep = auto_solve_rulers(
                frame["point_map"], detections, objects,
                cache_dir=cache_dir, evidence_store=evidence_store,
                offline=offline, refresh=refresh,
                span_rel_uncertainty=span_rel_uncertainty,
                solve_options=solve_options)
        else:
            rep = {"available": False,
                   "reason": detections.get(
                       "reason", "detector unavailable"),
                   "objects": [], "observations": [], "solve": None,
                   "verdict": "rejected"}
        table.append(_auto_frame_table_row(
            name, rep, detections, frame.get("render")))
        for obj_row in rep.get("objects", []):
            best = None
            for attempt in (obj_row.get("outline") or {}).get(
                    "attempts", []):
                payload = attempt.get("suspect_blocked")
                if payload is None:
                    continue
                entry = {
                    "frame": name,
                    "spans": payload["spans"],
                    "implied_scale_spread_log":
                        payload["implied_scale_spread_log"],
                    "plane_residual_rel":
                        payload["plane_residual_rel"],
                    "measurement": attempt.get("measurement"),
                    "lookups": obj_row["lookups"],
                }
                if (best is None
                        or (entry["implied_scale_spread_log"] or 0.0)
                        < (best["implied_scale_spread_log"] or 0.0)):
                    best = entry
            if best is not None:
                blocked.setdefault(obj_row["object"], []).append(
                    (obj_row["label"], best))
        rows_by_object = {r["object"]: r
                          for r in rep.get("objects", [])}
        for obs in rep.get("observations", []):
            owner = None
            for obj_name, obj_row in rows_by_object.items():
                if obs["name"].startswith(obj_name + " "):
                    owner = obj_row
                    break
            if owner is None:
                continue
            lookup = owner["lookups"].get(obs["dimension"]) or {}
            dist = lookup.get("distribution")
            if dist is None:
                continue
            route = ("colour-outline"
                     if "(colour outline)" in obs["name"] else "box")
            key = (owner["object"], obs["dimension"])
            if key not in groups:
                groups[key] = {
                    "object": owner["object"],
                    "label": owner["label"],
                    "dimension": obs["dimension"],
                    "distribution": dist,
                    "lookup_status": lookup.get("status"),
                    "entries": [],
                }
                group_order.append(key)
            groups[key]["entries"].append({
                "frame": name,
                "relative_span": obs["relative_span"],
                "implied_scale": dist["median_m"]
                / obs["relative_span"],
                "route": route,
                "measurement": _representative_measurement(
                    owner, route),
            })

    # Iteration 25: the suspect-override pass.  Objects that
    # contributed nothing, but whose colour-outline winners
    # were blocked by the suspect flag alone, are judged under
    # the repeat rule (see the section above); a qualifying
    # object's blocked measurements enter the pool as ruler
    # groups, exactly like gate-passing ones, with the
    # override evidence attached.
    override_records = []
    for object_name, labelled in blocked.items():
        label = labelled[0][0]
        payloads = [p for _label, p in labelled]
        contributed = any(key[0] == object_name for key in groups)
        applied, record = _suspect_override_evaluation(
            object_name, label, payloads, contributed)
        override_records.append(record)
        if not applied:
            continue
        for dim in sorted(record["spans"]):
            lookup = payloads[0]["lookups"].get(dim) or {}
            dist = lookup.get("distribution")
            if dist is None:
                continue
            key = (object_name, dim)
            groups[key] = {
                "object": object_name,
                "label": label,
                "dimension": dim,
                "distribution": dist,
                "lookup_status": lookup.get("status"),
                "entries": [{
                    "frame": p["frame"],
                    "relative_span": p["spans"][dim],
                    "implied_scale": (dist["median_m"]
                                      / p["spans"][dim]),
                    "route": "colour-outline",
                    "measurement": p["measurement"],
                } for p in payloads],
                "suspect_override": {
                    "frames": record["frames"],
                    "span_agreement_log":
                        record["span_agreement_log"][dim],
                    "implied_scale_spread_log":
                        record["implied_scale_spread_log"],
                    "plane_residual_rel":
                        record["plane_residual_rel"],
                },
            }
            group_order.append(key)
        applied_frames = set(record["frames"])
        for trow in table:
            if trow["frame"] not in applied_frames:
                continue
            entry = trow["objects"].get(label)
            if entry is None:
                continue
            for att in entry["outline_attempts"]:
                if (att.get("winner") is not None
                        and att["winner"]["suspect_outline"]):
                    att["suspect_overridden"] = True

    combined: list[RulerObservation] = []
    group_rows = []
    for key in group_order:
        group = groups[key]
        spans = [e["relative_span"] for e in group["entries"]]
        median_span = float(np.median(spans))
        representative = min(
            group["entries"],
            key=lambda e: abs(e["relative_span"] - median_span))
        implied = [e["implied_scale"] for e in group["entries"]]
        obs_name = (f"{group['object']} {group['dimension']} "
                    f"(multi-frame median of {len(spans)} frames)")
        if group.get("suspect_override"):
            obs_name += ("; suspect outline overridden under "
                         "the iteration-25 repeat rule")
        obs = RulerObservation(
            name=obs_name,
            query=group["object"],
            dimension=group["dimension"],
            relative_span=median_span,
            span_rel_uncertainty=float(span_rel_uncertainty))
        obs.size = SizeDistribution.from_dict(group["distribution"])
        combined.append(obs)
        group_rows.append({
            "object": group["object"],
            "label": group["label"],
            "dimension": group["dimension"],
            "frames": [e["frame"] for e in group["entries"]],
            "routes": sorted({e["route"] for e in group["entries"]}),
            "spans": spans,
            "implied_scales": implied,
            "implied_spread_log": (
                max(math.log(v) for v in implied)
                - min(math.log(v) for v in implied)
                if len(implied) > 1 else 0.0),
            "median_span": median_span,
            "implied_scale_median": (group["distribution"]["median_m"]
                                     / median_span),
            "lookup_status": group["lookup_status"],
            "distribution": group["distribution"],
            "representative_frame": representative["frame"],
            "representative_measurement":
                representative["measurement"],
            "suspect_override": group.get("suspect_override"),
        })

    options = {"accept_std_log": 0.05, "outlier_z": 3.0,
               "min_rulers": 2}
    if solve_options:
        options.update(solve_options)
    result = solve_scale(combined, **options) if combined else None
    return {
        "available": True,
        "multiframe": True,
        "frames": table,
        "outline_suspect_overrides": override_records,
        "ruler_groups": group_rows,
        "observations": [
            {"name": obs.name, "dimension": obs.dimension,
             "relative_span": obs.relative_span,
             "span_rel_uncertainty": obs.span_rel_uncertainty}
            for obs in combined],
        "solve": result.to_dict() if result is not None else None,
        "verdict": ("accepted"
                    if result is not None and result.accepted
                    else "rejected"),
    }


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Packaged scale workflow (iteration 15)
#
# Until this iteration the module was reachable two ways: as an MCP
# server an agent drives tool by tool, or as a library a developer
# imports inside a test.  A splat2world user who had just finished a
# reconstruction had no packaged way to run the scale workflow on
# their output.  This section is that front door, and it follows the
# repository's own pattern for post-reconstruction tools: a module
# ``main``-style entry point registered as its own console script in
# pyproject (``splat2world-scale``, the way ``splat2world-validate``
# is ``validate:main`` and ``splat2world-rulers`` is this module's
# ``main``), argparse in, a JSON report plus a short human-readable
# summary out, exit code 0 accepted / 2 rejected / 1 error -- the
# codes the existing rulers CLI already uses.
#
# The command takes a ruler specification (JSON): the reconstruction
# output, and per ruler the object's outline corners and the
# dimensions to use.  Three input kinds cover the outputs the
# pipeline and this module produce:
#
# - ``point_map``: a .npy (H, W, 3) point map; corners are pixels.
# - ``ply_points``: a PLY scene measured directly on its vertices
#   with the point-cloud polygon footprint; corners are (x, y, z).
#   With an ``auto`` section and ``sparse_dir`` + ``frame`` named
#   (iteration 29), the cloud is instead projected through that
#   frame's camera into a point map and the automatic path runs
#   on the projection.
# - ``mesh_render``: a PLY mesh plus the COLMAP sparse model of its
#   run and one frame name; a point map is rendered from the mesh
#   through that frame's camera (the iteration-6 route), and the
#   corners are pixels in the rendered map.  ``shrink_ladder`` in
#   the input retries the outline shrunk toward its centroid in
#   0.01 steps when a corner sample lands in a mesh hole, exactly
#   the ladder the iteration-6 test climbs by hand.
#
# Each measurement names its span (rectangle ``a`` / ``b``, or the
# polygon ``edges`` whose spans are averaged) and one live lookup
# route, all of them the module's existing machinery:
#
# - ``{"query": ...}``: the pooled web lookup (:func:`lookup_size`).
# - ``{"source_url": ..., "target_m": ...}``: the agent route from
#   the MCP workflow -- fetch the named page, extract its dimension
#   mentions, record the ones at the stated target value (the exact
#   model variant, chosen by reading the page; ``target_tol`` is the
#   relative selection band, 0.006 by default, the iteration-6
#   band) as evidence in the output folder, and build the
#   distribution from that evidence.  Without ``target_m`` every
#   mention of the dimension kind is recorded, which yields the
#   mixture distribution for a multi-variant page.
# - ``{"known_size_m": ...}``: a supplied size, no lookup -- the
#   documented offline route the solver already supports.
#
# The solve is the module's gated solver with its leave-one-out
# report, run at the footprint tools' default estimator policy.
# Only an accepted verdict writes the scaled PLY (into the output
# folder, never over the original; the report carries the original's
# SHA-256 from before and after the run).  A rejected verdict
# writes the report and no scaled file.
# ---------------------------------------------------------------------------


def load_ply_mesh(path: str):
    """Load a PLY file's vertices (N, 3) and triangle faces (M, 3).

    Supports ascii and binary (little- or big-endian) PLY with a
    scalar-property vertex element and a face element carrying one
    list property -- the layouts Open3D and this repository's
    pipeline write.  Other elements are skipped (binary: only when
    their layout is scalar or a single list property, which is what
    the walk below can size).
    """
    with open(path, "rb") as fh:
        raw = fh.read()
    header_end = raw.find(b"end_header")
    if header_end < 0:
        raise ValueError("not a PLY file (no end_header)")
    header = raw[:header_end].decode("ascii", errors="strict")
    body_start = header_end + len(b"end_header")
    if raw[body_start:body_start + 1] == b"\r":
        body_start += 1
    if raw[body_start:body_start + 1] == b"\n":
        body_start += 1
    body = raw[body_start:]

    fmt = None
    elements: list[dict] = []
    current = None
    for line in header.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            current = {"name": parts[1], "count": int(parts[2]),
                       "props": []}
            elements.append(current)
        elif parts[0] == "property" and current is not None:
            current["props"].append(parts[1:])
    if fmt is None:
        raise ValueError("PLY header has no format line")

    def scalar_dtype(props, endian):
        return np.dtype([(p[1], endian + _PLY_TYPES[p[0]][0])
                         for p in props if p[0] != "list"])

    verts = None
    faces = None
    if fmt == "ascii":
        lines = iter(body.decode("ascii").splitlines())
        for element in elements:
            scalar = [p for p in element["props"] if p[0] != "list"]
            lists = [p for p in element["props"] if p[0] == "list"]
            names = [p[1] for p in scalar]
            rows = []
            for _ in range(element["count"]):
                values = next(lines).split()
                row = {}
                pos = 0
                for p in scalar:
                    row[p[1]] = float(values[pos])
                    pos += 1
                for p in lists:
                    count = int(float(values[pos]))
                    pos += 1
                    row[p[2]] = [int(float(v))
                                 for v in values[pos:pos + count]]
                    pos += count
                rows.append(row)
            if element["name"] == "vertex":
                verts = np.array([[r["x"], r["y"], r["z"]] for r in rows],
                                 dtype=float)
            elif element["name"] == "face" and rows and lists:
                key = lists[0][2]
                faces = np.array([r[key] for r in rows
                                  if len(r[key]) == 3], dtype=int)
                _ = names
        if verts is None:
            raise ValueError("PLY has no vertex element")
        return verts, (faces if faces is not None
                       else np.zeros((0, 3), dtype=int))

    if fmt not in ("binary_little_endian", "binary_big_endian"):
        raise ValueError(f"unsupported PLY format {fmt!r}")
    endian = "<" if fmt == "binary_little_endian" else ">"
    offset = 0
    for element in elements:
        scalar = [p for p in element["props"] if p[0] != "list"]
        lists = [p for p in element["props"] if p[0] == "list"]
        if not lists:
            dtype = scalar_dtype(element["props"], endian)
            n_bytes = element["count"] * dtype.itemsize
            if element["name"] == "vertex":
                arr = np.frombuffer(body[offset:offset + n_bytes],
                                    dtype=dtype)
                verts = np.stack([arr["x"], arr["y"], arr["z"]],
                                 axis=1).astype(float)
            offset += n_bytes
            continue
        if len(lists) > 1 or len(scalar) > 0:
            raise ValueError(
                f"PLY element {element['name']!r} layout is not supported")
        count_t, index_t = lists[0][1], lists[0][2]
        count_fmt = endian + _PLY_TYPES[count_t][0]
        count_size = struct.calcsize(count_fmt)
        index_size = struct.calcsize(endian + _PLY_TYPES[index_t][0])
        found = []
        for _ in range(element["count"]):
            (c,) = struct.unpack_from(count_fmt, body, offset)
            offset += count_size
            idx = struct.unpack_from(
                endian + _PLY_TYPES[index_t][0] * c, body, offset)
            offset += index_size * c
            if element["name"] == "face" and c == 3:
                found.append(idx)
        if element["name"] == "face":
            faces = np.array(found, dtype=int)
    if verts is None:
        raise ValueError("PLY has no vertex element")
    return verts, (faces if faces is not None
                   else np.zeros((0, 3), dtype=int))


_COLMAP_MODEL_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8}


def read_colmap_cameras(path: str) -> dict:
    """Read a COLMAP ``cameras.bin``: {id: (model, width, height, params)}."""
    items = {}
    with open(path, "rb") as fh:
        (count,) = struct.unpack("<Q", fh.read(8))
        for _ in range(count):
            cam_id, model, w, h = struct.unpack("<iiQQ", fh.read(24))
            n_params = _COLMAP_MODEL_PARAMS[model]
            params = struct.unpack("<" + "d" * n_params,
                                   fh.read(8 * n_params))
            items[cam_id] = (model, w, h, params)
    return items


def read_colmap_images(path: str) -> dict:
    """Read a COLMAP ``images.bin``: {name: (qvec, tvec, camera_id)}."""
    items = {}
    with open(path, "rb") as fh:
        (count,) = struct.unpack("<Q", fh.read(8))
        for _ in range(count):
            struct.unpack("<i", fh.read(4))
            qvec = np.array(struct.unpack("<4d", fh.read(32)))
            tvec = np.array(struct.unpack("<3d", fh.read(24)))
            (cam_id,) = struct.unpack("<i", fh.read(4))
            name = b""
            while True:
                ch = fh.read(1)
                if ch == b"\x00":
                    break
                name += ch
            (n_points,) = struct.unpack("<Q", fh.read(8))
            fh.read(24 * n_points)
            items[name.decode()] = (qvec, tvec, cam_id)
    return items


def _qvec2rotmat(qvec) -> np.ndarray:
    qw, qx, qy, qz = (float(v) for v in qvec)
    return np.array([
        [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qz * qw,
         2 * qx * qz + 2 * qy * qw],
        [2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz,
         2 * qy * qz - 2 * qx * qw],
        [2 * qx * qz - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw,
         1 - 2 * qx * qx - 2 * qy * qy]])


def _camera_fx_fy_cx_cy(model: int, params) -> tuple[float, float, float, float]:
    if model == 1:  # PINHOLE
        return (float(params[0]), float(params[1]),
                float(params[2]), float(params[3]))
    if model in (0, 2):  # SIMPLE_PINHOLE / SIMPLE_RADIAL: f, cx, cy, ...
        f = float(params[0])
        return f, f, float(params[1]), float(params[2])
    return (float(params[0]), float(params[1]),
            float(params[2]), float(params[3]))


def render_point_map_from_mesh(verts, faces, qvec, tvec, model, params,
                               width: int, height: int) -> np.ndarray:
    """Z-buffer render of a mesh from a COLMAP camera, back-projected.

    The same renderer the pipeline-PLY and lidar-pipeline tests use
    (test files in this suite are self-contained, so it is proven
    there and packaged here): every pixel carries the world-space
    point of the nearest triangle along its ray, or NaN where no
    triangle covers the pixel.
    """
    fx, fy, cx, cy = _camera_fx_fy_cx_cy(model, params)
    rot = _qvec2rotmat(qvec)
    tvec = np.asarray(tvec, dtype=float)
    cam_verts = (rot @ np.asarray(verts, dtype=float).T).T + tvec
    tris = cam_verts[np.asarray(faces)]
    zbuf = np.full((height, width), np.inf)
    for start in range(0, len(tris), 20000):
        chunk = tris[start:start + 20000]
        chunk = chunk[(chunk[:, :, 2] > 0.1).all(axis=1)]
        if len(chunk) == 0:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            px = fx * chunk[:, :, 0] / chunk[:, :, 2] + cx
            py = fy * chunk[:, :, 1] / chunk[:, :, 2] + cy
        umin = np.maximum(np.floor(px.min(axis=1)).astype(int), 0)
        umax = np.minimum(np.ceil(px.max(axis=1)).astype(int), width - 1)
        vmin = np.maximum(np.floor(py.min(axis=1)).astype(int), 0)
        vmax = np.minimum(np.ceil(py.max(axis=1)).astype(int), height - 1)
        for i in range(len(chunk)):
            if umax[i] < umin[i] or vmax[i] < vmin[i]:
                continue
            us = np.arange(umin[i], umax[i] + 1)
            vs = np.arange(vmin[i], vmax[i] + 1)
            if len(us) * len(vs) > 60000:
                continue
            uu, vv = np.meshgrid(us, vs)
            x = (uu - cx) / fx
            y = (vv - cy) / fy
            a, b, c = chunk[i]
            d = b - a
            e = c - a
            mat_a = np.stack([d[0] - d[2] * x, e[0] - e[2] * x], axis=-1)
            mat_b = np.stack([d[1] - d[2] * y, e[1] - e[2] * y], axis=-1)
            rhs1 = a[2] * x - a[0]
            rhs2 = a[2] * y - a[1]
            det = mat_a[..., 0] * mat_b[..., 1] - mat_a[..., 1] * mat_b[..., 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                s_ = (rhs1 * mat_b[..., 1] - rhs2 * mat_a[..., 1]) / det
                r_ = (mat_a[..., 0] * rhs2 - mat_b[..., 0] * rhs1) / det
                depth = a[2] + s_ * d[2] + r_ * e[2]
            hit = ((s_ >= -0.01) & (r_ >= -0.01) & (s_ + r_ <= 1.01)
                   & (depth > 0.1))
            sub = zbuf[vmin[i]:vmax[i] + 1, umin[i]:umax[i] + 1]
            upd = hit & (depth < sub)
            sub[upd] = depth[upd]
            zbuf[vmin[i]:vmax[i] + 1, umin[i]:umax[i] + 1] = sub
    ys, xs = np.mgrid[0:height, 0:width]
    dirs = np.stack([(xs - cx) / fx, (ys - cy) / fy,
                     np.ones_like(xs, dtype=float)], axis=-1)
    cam_points = dirs * np.where(np.isfinite(zbuf), zbuf,
                                 np.nan)[..., None]
    flat = cam_points.reshape(-1, 3)
    ok = np.all(np.isfinite(flat), axis=1)
    world = np.full_like(flat, np.nan)
    world[ok] = flat[ok] @ rot.T - rot.T @ tvec
    return world.reshape(height, width, 3)


# The splat radius for cloud projections (iteration 29),
# measured on the pipeline run's own mesh treated as a cloud
# (300,657 vertices through frame 246's camera; the full
# diagnosis table is in ACCIDENTAL_RULERS.md): the raw
# projection covers 6 percent of the grid and the footprint
# cannot fit a plane on it; radius 3 reads one frame's depth
# span 8 percent long; radius 4 holds both proof frames'
# hand-outline spans within +0.4 to +3.7 percent of the mesh
# render's readings at 80 percent coverage; larger radii gain
# coverage without gaining fidelity.
CLOUD_SPLAT_RADIUS_PX = 4


def render_point_map_from_points(points, qvec, tvec, model, params,
                                 width: int, height: int, *,
                                 splat_radius: int
                                 = CLOUD_SPLAT_RADIUS_PX
                                 ) -> np.ndarray:
    """Project a point cloud through a COLMAP camera into a point map.

    Every point is drawn as a disc of ``splat_radius`` pixels
    with z-buffering (the nearest point covering a pixel wins)
    and the winning point itself fills the pixel -- a cloud has
    no surface to intersect the pixel's ray with, unlike the
    mesh renderer above.  Pixels no disc covers are NaN.  This
    is a point-map builder for the automatic path: downstream,
    the measurement machinery sees an ordinary point map and
    nothing about it is cloud-specific.
    """
    if splat_radius < 0:
        raise ValueError("splat_radius must be non-negative")
    points = np.asarray(points, dtype=float)
    fx, fy, cx, cy = _camera_fx_fy_cx_cy(model, params)
    rot = _qvec2rotmat(qvec)
    tvec = np.asarray(tvec, dtype=float)
    cam = (rot @ points.T).T + tvec
    z = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fx * cam[:, 0] / z + cx
        v = fy * cam[:, 1] / z + cy
    ui = np.floor(u + 0.5).astype(np.int64)
    vi = np.floor(v + 0.5).astype(np.int64)
    ok = ((z > 0.1) & (ui >= 0) & (ui < width)
          & (vi >= 0) & (vi < height))
    idx = np.nonzero(ok)[0]
    depth = np.full((height, width), np.inf)
    which = np.full((height, width), -1, dtype=np.int64)
    if len(idx):
        flat = vi[idx] * width + ui[idx]
        # Farthest first, so the nearer point is the last
        # writer at a shared pixel.
        order = np.argsort(-z[idx])
        depth.flat[flat[order]] = z[idx][order]
        which.flat[flat[order]] = idx[order]
    if splat_radius > 0 and len(idx):
        pad = int(splat_radius)
        big_d = np.pad(depth, pad, constant_values=np.inf)
        big_i = np.pad(which, pad, constant_values=-1)
        best_d = depth.copy()
        best_i = which.copy()
        for dv in range(-pad, pad + 1):
            for du in range(-pad, pad + 1):
                if (du * du + dv * dv > pad * pad
                        or (du == 0 and dv == 0)):
                    continue
                cand_d = big_d[pad + dv:pad + dv + height,
                               pad + du:pad + du + width]
                cand_i = big_i[pad + dv:pad + dv + height,
                               pad + du:pad + du + width]
                upd = cand_d < best_d
                best_d[upd] = cand_d[upd]
                best_i[upd] = cand_i[upd]
        depth, which = best_d, best_i
    out = np.full((height, width, 3), np.nan)
    hit = which >= 0
    out[hit] = points[which[hit]]
    return out


def render_cloud_point_map(ply_path: str, sparse_dir: str,
                           frame: str, *,
                           splat_radius: int
                           = CLOUD_SPLAT_RADIUS_PX):
    """Project a PLY point cloud through one COLMAP frame.

    Returns ``(point_map, info)`` like
    :func:`render_mesh_point_map`; ``info`` additionally
    records the provenance (``source``: "ply_points
    projection"), the splat radius and the vertex count, so a
    report built on this map is never confused with a sensor
    point map or a mesh render.  Faces in the PLY, if any, are
    ignored -- the cloud is its vertices.
    """
    cameras = read_colmap_cameras(
        os.path.join(sparse_dir, "cameras.bin"))
    images = read_colmap_images(
        os.path.join(sparse_dir, "images.bin"))
    if frame not in images:
        raise ValueError(
            f"frame {frame!r} is not in the COLMAP model at "
            f"{sparse_dir}")
    qvec, tvec, cam_id = images[frame]
    model, width, height, params = cameras[cam_id]
    points = load_ply_points(ply_path)
    point_map = render_point_map_from_points(
        points, qvec, tvec, model, params, int(width),
        int(height), splat_radius=splat_radius)
    finite = np.all(np.isfinite(point_map), axis=2)
    info = {
        "frame": frame,
        "width": int(width),
        "height": int(height),
        "coverage": float(finite.mean()),
        "source": "ply_points projection",
        "splat_radius_px": int(splat_radius),
        "cloud_vertices": int(len(points)),
    }
    return point_map, info


def render_mesh_point_map(ply_path: str, sparse_dir: str, frame: str):
    """Render a point map of a PLY mesh through one COLMAP frame.

    Returns ``(point_map, info)`` where ``info`` carries the frame,
    the image size and the fraction of pixels the mesh covers.
    """
    cameras = read_colmap_cameras(os.path.join(sparse_dir, "cameras.bin"))
    images = read_colmap_images(os.path.join(sparse_dir, "images.bin"))
    if frame not in images:
        raise ValueError(
            f"frame {frame!r} is not in the COLMAP model at {sparse_dir}")
    qvec, tvec, cam_id = images[frame]
    model, width, height, params = cameras[cam_id]
    verts, faces = load_ply_mesh(ply_path)
    if len(faces) == 0:
        raise ValueError(
            f"{ply_path} has no faces; a mesh is required for mesh_render "
            "(use ply_points for a point-cloud PLY)")
    point_map = render_point_map_from_mesh(
        verts, faces, qvec, tvec, model, params, int(width), int(height))
    finite = np.all(np.isfinite(point_map), axis=2)
    info = {
        "frame": frame,
        "width": int(width),
        "height": int(height),
        "coverage": float(finite.mean()),
        "mesh_vertices": int(len(verts)),
        "mesh_faces": int(len(faces)),
    }
    return point_map, info


def load_ruler_spec(path: str) -> dict:
    """Load and minimally validate a ruler specification (JSON).

    YAML files are accepted only when PyYAML is importable; JSON is
    the documented format and needs nothing beyond the standard
    library.
    """
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    if path.lower().endswith((".yaml", ".yml")):
        try:
            import yaml
        except ImportError as exc:
            raise ValueError(
                "YAML ruler specifications need PyYAML, which is not "
                "installed here; write the specification as JSON"
            ) from exc
        spec = yaml.safe_load(text)
    else:
        spec = json.loads(text)
    if not isinstance(spec, dict):
        raise ValueError("ruler specification must be a JSON object")
    inp = spec.get("input")
    if not isinstance(inp, dict) or "kind" not in inp or "path" not in inp:
        raise ValueError(
            "ruler specification needs an \"input\" object with "
            "\"kind\" and \"path\"")
    if inp["kind"] not in ("point_map", "ply_points", "mesh_render"):
        raise ValueError(
            f"input kind {inp['kind']!r} is not one of point_map, "
            "ply_points, mesh_render")
    if inp["kind"] == "mesh_render" and (
            "sparse_dir" not in inp or "frame" not in inp):
        raise ValueError(
            "mesh_render input needs \"sparse_dir\" and \"frame\"")
    if inp["kind"] == "ply_points" and "splat_radius" in inp and (
            not isinstance(inp["splat_radius"], int)
            or isinstance(inp["splat_radius"], bool)
            or inp["splat_radius"] < 0):
        raise ValueError(
            "\"splat_radius\" in a ply_points input must be a "
            "non-negative integer (pixels)")
    if "auto" in spec:
        # The automatic detection-to-solve specification
        # (iteration 17): no hand-picked corners anywhere; the
        # detector's boxes for the named image are measured and
        # arbitrated by auto_solve_rulers.  Only the input kinds
        # that carry an image apply -- a point map is paired with
        # the frame it was built from, a mesh render with its
        # frame's image; a bare PLY point cloud has no image to
        # detect on.  Iteration 29: a ply_points input that also
        # names sparse_dir and frame is projected through that
        # frame's camera (render_cloud_point_map) and detected
        # on the auto section's photograph, so it qualifies;
        # without the camera it still does not.
        auto = spec["auto"]
        if inp["kind"] == "ply_points" and (
                "sparse_dir" not in inp or "frame" not in inp):
            raise ValueError(
                "an \"auto\" specification needs a point_map or "
                "mesh_render input (a ply_points input has no image "
                "to detect rulers in)")
        if not isinstance(auto, dict) or not auto.get("image"):
            raise ValueError(
                "an \"auto\" specification needs the frame image "
                "to detect rulers in (\"image\")")
        objects = auto.get("objects")
        if not isinstance(objects, list) or not objects:
            raise ValueError(
                "\"auto\" needs a non-empty \"objects\" list")
        frames_opt = auto.get("frames")
        if frames_opt is not None and (
                not isinstance(frames_opt, list) or not frames_opt
                or not all(isinstance(f, str) for f in frames_opt)):
            raise ValueError(
                "\"frames\" in an \"auto\" specification must be "
                "a non-empty list of frame names")
        for key in ("frame_spread_every", "frame_spread_max"):
            if key in auto and (
                    not isinstance(auto[key], int)
                    or isinstance(auto[key], bool)
                    or auto[key] < 1):
                raise ValueError(
                    f"\"{key}\" in an \"auto\" specification "
                    "must be a positive integer")
        if "image_dir" in auto and not isinstance(
                auto["image_dir"], str):
            raise ValueError(
                "\"image_dir\" in an \"auto\" specification "
                "must be a directory path")
        for obj in objects:
            if "label" not in obj or not obj.get("dimensions"):
                raise ValueError(
                    "every auto object needs \"label\" and a "
                    "non-empty \"dimensions\" list")
            for dim in obj["dimensions"]:
                if "dimension" not in dim or dim.get("extent") not in (
                        "long", "short"):
                    raise ValueError(
                        "every auto dimension needs \"dimension\" "
                        "and \"extent\" (\"long\" or \"short\")")
                if not isinstance(dim.get("lookup"), dict):
                    raise ValueError(
                        "every auto dimension needs a \"lookup\" "
                        "object (the workflow's query, source_url "
                        "or known_size_m routes)")
        return spec
    rulers = spec.get("rulers")
    if not isinstance(rulers, list) or not rulers:
        raise ValueError("ruler specification needs a non-empty \"rulers\" list")
    for ruler in rulers:
        if "name" not in ruler or "corners" not in ruler:
            raise ValueError("every ruler needs \"name\" and \"corners\"")
        if not ruler.get("measurements"):
            raise ValueError(
                f"ruler {ruler['name']!r} needs a non-empty "
                "\"measurements\" list")
    return spec


def _jsonable(value):
    """Recursively convert numpy scalars/arrays to plain JSON values."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _workflow_measure(spec_input, ruler, point_map, points):
    """Measure one ruler's outline; returns (measurement, edges, shrink).

    ``edges`` is the resolved edge list the measurement's ``spans``
    align with (empty for the rectangle route, whose spans are the
    named ``span_a`` / ``span_b``).
    """
    corners = ruler["corners"]
    outline = ruler.get("outline") or (
        "rectangle" if len(corners) == 4 else "polygon")
    kind = spec_input["kind"]

    def measure(corners_now):
        if outline == "rectangle":
            if kind == "ply_points":
                raise ValueError(
                    "the rectangle route measures point maps; on a PLY "
                    "point cloud use outline \"polygon\" (a rectangle is "
                    "a four-corner polygon)")
            return rectangle_spans_from_point_map(point_map, corners_now), []
        edges = _resolve_edges(ruler.get("edges"), len(corners_now))
        if kind == "ply_points":
            return (polygon_spans_from_points(points, corners_now,
                                              edges=edges), edges)
        return (polygon_spans_from_point_map(point_map, corners_now,
                                             edges=edges), edges)

    if spec_input.get("shrink_ladder") and kind != "ply_points":
        base = np.array(corners, dtype=float)
        centroid = base.mean(axis=0)
        last_exc: Exception | None = None
        fallback = None
        for step in range(0, 11):
            shrink = step / 100.0
            trial = base + (centroid - base) * shrink
            if all(float(c).is_integer() for c in np.ravel(base)):
                trial = np.round(trial).astype(int)
            try:
                measurement, edges = measure(trial.tolist())
            except Exception as exc:  # a corner in a hole: shrink and retry
                last_exc = exc
                continue
            if measurement.get("corner_substitutions"):
                # A corner sat at a hole edge and its sample was
                # repaired from a neighbouring pixel (iteration
                # 22).  A shrunken outline whose corners sample
                # cleanly is still the better measurement, so keep
                # this one as the fallback and continue up the
                # ladder; it is returned only when no step measures
                # cleanly.
                if fallback is None:
                    fallback = (measurement, edges, shrink)
                continue
            return measurement, edges, shrink
        if fallback is not None:
            return fallback
        raise ValueError(
            f"outline measurement failed at every shrink step "
            f"(last error: {last_exc})")
    measurement, edges = measure(corners)
    return measurement, edges, 0.0


def _workflow_span(measurement, edges, meas_spec) -> float:
    """Resolve one measurement's relative span from a footprint result."""
    if "span" in meas_spec:
        key = {"a": "span_a", "b": "span_b"}.get(meas_spec["span"])
        if key is None or key not in measurement:
            raise ValueError(
                f"span {meas_spec['span']!r} is not available on this "
                "measurement (rectangle spans are \"a\" and \"b\")")
        return float(measurement[key])
    wanted = [tuple(int(v) for v in pair)
              for pair in meas_spec.get("edges", [])]
    if not wanted:
        raise ValueError(
            "a polygon measurement must name its span as \"edges\" "
            "(the outline edges whose spans are averaged)")
    by_edge = {tuple(edge): float(span)
               for edge, span in zip(edges, measurement["spans"])}
    missing = [pair for pair in wanted if pair not in by_edge]
    if missing:
        raise ValueError(
            f"edges {missing} were not measured; the ruler's \"edges\" "
            "must cover every edge a measurement names")
    return float(np.mean([by_edge[pair] for pair in wanted]))


def _workflow_lookup(meas_spec, ruler, dimension, evidence_store,
                     cache_dir, offline, refresh):
    """Resolve one measurement's size; returns (observation, status, dist).

    The three routes are the module's existing machinery (see the
    section header).  A failed lookup returns the observation without
    a size, so the solver records the ruler as unusable with its
    reason -- the behaviour the rulers CLI already has.
    """
    lookup = meas_spec.get("lookup", {})
    obs = RulerObservation(
        name=f"{ruler['name']} {dimension}",
        query=lookup.get("query", ruler.get("object", ruler["name"])),
        dimension=dimension,
        relative_span=float(meas_spec["_span"]),
        span_rel_uncertainty=float(meas_spec.get("span_rel_uncertainty", 0.0)),
    )
    if "known_size_m" in lookup:
        obs.known_size_m = float(lookup["known_size_m"])
        obs.known_sigma_log = float(lookup.get("known_sigma_log", 0.01))
        obs.known_source = lookup.get("known_source", "")
        return obs, "supplied (no lookup)", obs.effective_size()
    if "source_url" in lookup:
        url = lookup["source_url"]
        object_name = ruler.get("object", ruler["name"])
        try:
            page = fetch_page(url, max_chars=int(
                lookup.get("max_chars", 400000)))
            mentions = extract_dimensions(page["text"], url)
            if "target_m" in lookup:
                # The stated target identifies the value, as in the
                # agent route (iterations 6 and 14): select by the
                # target band across ALL mentions, not only the
                # ones the extractor labelled with this dimension
                # kind -- manufacturer specification pages state
                # e.g. a keyboard's depth in a combined
                # height-by-width-by-depth line whose mentions the
                # extractor does not label "depth" (measured on
                # the K950 specification page, iteration 17, where
                # the kind-filtered route found nothing).
                target = float(lookup["target_m"])
                tol = float(lookup.get("target_tol", 0.006))
                chosen = [m.value_m for m in mentions
                          if abs(m.value_m - target) / target <= tol]
                if not chosen:
                    raise LookupFailure(
                        f"no {dimension} mention within {tol:.1%} of "
                        f"{target} m on {url}")
            else:
                chosen = [m.value_m for m in mentions
                          if m.kind == dimension]
                if not chosen:
                    raise LookupFailure(
                        f"no {dimension} mention found on {url}")
            for value in sorted(set(chosen)):
                record_evidence(
                    evidence_store, object_name, dimension, value, url,
                    note="recorded by splat2world-scale from the "
                         "specification's source_url route")
            dist = distribution_from_evidence(
                evidence_store, object_name, dimension)
        except Exception as exc:  # network and extraction failures are
            # per-ruler lookup failures, never a run failure -- the
            # module's backends are best-effort by the same design.
            return obs, f"failed: {exc}", None
        obs.size = dist
        return obs, "evidence (live page)", dist
    query = lookup.get("query")
    if not query:
        raise ValueError(
            "a measurement's lookup must name a \"query\", a "
            "\"source_url\", or a \"known_size_m\"")
    cache = _load_cache(cache_dir or default_cache_dir())
    key = f"{query.strip().lower()}|{dimension}"
    was_cached = key in cache
    try:
        dist = lookup_size(query, dimension, cache_dir=cache_dir,
                           offline=offline, refresh=refresh)
    except LookupFailure as exc:
        return obs, f"failed: {exc}", None
    obs.size = dist
    status = "cache" if was_cached and not refresh else "web"
    if dist.source_type == "catalog_fallback":
        status = "catalog_fallback"
    return obs, status, dist


def _auto_frame_spread(spec, inp) -> list[str] | None:
    """The frame spread for a mesh_render / ply_points auto spec.

    An explicit ``"frames"`` list in the auto section wins (the
    specification's own frame is added at the head when missing).
    Otherwise the spread is chosen from the run's COLMAP model by
    :func:`select_frame_spread` with the auto section's
    ``frame_spread_every`` / ``frame_spread_max`` parameters.
    Returns None when the model holds a single frame (or cannot
    be read), leaving the single-frame path in charge.
    """
    auto = spec["auto"]
    primary = inp["frame"]
    if auto.get("frames"):
        frames = list(auto["frames"])
        if primary not in frames:
            frames.insert(0, primary)
        return frames
    try:
        images = read_colmap_images(
            os.path.join(inp["sparse_dir"], "images.bin"))
    except Exception:
        return None
    if len(images) <= 1:
        return None
    return select_frame_spread(
        sorted(images), primary,
        every=int(auto.get("frame_spread_every",
                           AUTO_FRAME_SPREAD_EVERY)),
        max_frames=int(auto.get("frame_spread_max",
                                AUTO_FRAME_SPREAD_MAX)))


def _run_auto_multiframe_workflow(spec, out, primary_point_map,
                                  primary_render_info,
                                  input_hash_before, cache_dir,
                                  offline, refresh, spread):
    """The multi-frame automatic branch (iteration 24).

    Renders the scene through each spread frame's camera (the
    mesh, or the cloud projection for a ply_points input), detects
    on that frame's photograph (the primary frame's named image;
    the other frames' images sit beside it, named by frame --
    ``image_dir`` in the auto section overrides the directory),
    and pools the frames' gate-passing observations with
    :func:`auto_solve_rulers_multiframe`.  The report carries the
    per-frame table under ``auto.frames`` and the combined solve
    in the usual top-level fields; the scaled PLY is written only
    on an accepted verdict, exactly as in the single-frame
    branch.
    """
    inp = spec["input"]
    input_path = inp["path"]
    auto = spec["auto"]
    image_dir = auto.get("image_dir") or os.path.dirname(
        os.path.abspath(auto["image"]))
    labels = [obj["label"] for obj in auto["objects"]]
    frames = []
    for frame_name in spread:
        if frame_name == inp["frame"]:
            image_path = auto["image"]
            point_map = primary_point_map
            render_info = primary_render_info
        else:
            image_path = os.path.join(image_dir, frame_name)
            point_map = None
            render_info = None
        if not os.path.isfile(image_path):
            frames.append({
                "frame": frame_name, "point_map": None,
                "render": None,
                "detections": {
                    "available": False,
                    "reason": f"frame image not found: {image_path}",
                    "detections": []},
            })
            continue
        if point_map is None:
            if inp["kind"] == "ply_points":
                point_map, render_info = render_cloud_point_map(
                    input_path, inp["sparse_dir"], frame_name,
                    splat_radius=int(inp.get(
                        "splat_radius", CLOUD_SPLAT_RADIUS_PX)))
            else:
                point_map, render_info = render_mesh_point_map(
                    input_path, inp["sparse_dir"], frame_name)
        frames.append({
            "frame": frame_name, "point_map": point_map,
            "render": render_info,
            "detections": detect_rulers(image_path, labels),
        })
    options = spec.get("options", {})
    solve_options = {
        key: options[key]
        for key in ("accept_std_log", "outlier_z", "min_rulers")
        if key in options
    }
    multi = auto_solve_rulers_multiframe(
        frames, auto["objects"], cache_dir=cache_dir,
        evidence_store=str(out / "evidence"), offline=offline,
        refresh=refresh, solve_options=solve_options or None)
    solve = multi.get("solve")
    measurement_rows = []
    for group in multi.get("ruler_groups", []):
        measurement_rows.append({
            "ruler": f"{group['object']} {group['dimension']}",
            "outline": (f"multi-frame median "
                        f"({len(group['frames'])} frames)"),
            "shrink": 0.0,
            "edges": [],
            "measurement": group["representative_measurement"] or {},
        })
    lookup_rows = {}
    for group in multi.get("ruler_groups", []):
        lookup_rows[f"{group['object']} {group['dimension']}"] = {
            "status": group["lookup_status"],
            "route": "auto (multi-frame)",
            "distribution": group["distribution"],
        }
    report: dict = {
        "scene": spec.get("scene", ""),
        "input": {
            "kind": inp["kind"],
            "path": input_path,
            "sha256_before": input_hash_before,
            "render": primary_render_info,
        },
        "verdict": multi["verdict"],
        "auto": _jsonable(multi),
        "detection": {
            "available": any(t["detection_available"]
                             for t in multi["frames"]),
            "image": auto["image"],
            "reason": None,
            "frames": spread,
        },
        "measurements": measurement_rows,
        "lookups": lookup_rows,
    }
    if solve is not None:
        for key, value in solve.items():
            report.setdefault(key, value)
    else:
        report.update({
            "accepted": False,
            "scale_m_per_unit": None,
            "reasons": [
                "no usable ruler observations: none of the "
                f"{len(spread)} frames in the spread produced a "
                "gate-passing observation (see the per-frame "
                "table under \"auto\")"
            ],
            "rulers_used": [],
            "rulers_rejected": [],
            "leave_one_out": [],
        })
    reference = spec.get("reference_m_per_unit")
    if reference:
        report["reference_m_per_unit"] = float(reference)
        report["error_vs_reference"] = (
            report["scale_m_per_unit"] / float(reference) - 1.0
            if report["verdict"] == "accepted"
            and report.get("scale_m_per_unit") else None)

    if report["verdict"] != "accepted":
        report["scaled_ply"] = "not written: scale was rejected"
    else:
        scaled_path = out / (Path(input_path).stem + "_scaled.ply")
        count = scale_ply(input_path, str(scaled_path),
                          report["scale_m_per_unit"])
        report["scaled_ply"] = {
            "input": input_path,
            "output": str(scaled_path),
            "vertices_scaled": count,
        }
    report["input"]["sha256_after"] = _sha256_file(input_path)
    report["input"]["unchanged"] = (
        report["input"]["sha256_after"] == input_hash_before)

    text = json.dumps(_jsonable(report), indent=2)
    (out / "scale-report.json").write_text(text + "\n",
                                           encoding="utf-8")
    (out / "scale-report.txt").write_text(
        format_scale_summary(report) + "\n", encoding="utf-8")
    return report


def _run_auto_workflow(spec, out, point_map, render_info,
                       input_hash_before, cache_dir, offline, refresh):
    """The automatic branch of the packaged workflow (iteration 17).

    Detects the specification's objects in the named frame image,
    runs auto_solve_rulers on the loaded (or rendered) point map,
    and writes the same report shape as the rulers branch: the
    selected candidates appear as measurement rows (outline
    "detected box"), the full arbitration record rides along
    under "auto", and the scaled PLY is written only on an
    accepted verdict, exactly as there.
    """
    inp = spec["input"]
    kind = inp["kind"]
    input_path = inp["path"]
    auto = spec["auto"]
    if kind in ("mesh_render", "ply_points"):
        spread = _auto_frame_spread(spec, inp)
        if spread is not None and len(spread) > 1:
            return _run_auto_multiframe_workflow(
                spec, out, point_map, render_info,
                input_hash_before, cache_dir, offline, refresh,
                spread)
    detections = detect_rulers(
        auto["image"], [obj["label"] for obj in auto["objects"]])
    options = spec.get("options", {})
    solve_options = {
        key: options[key]
        for key in ("accept_std_log", "outlier_z", "min_rulers")
        if key in options
    }
    auto_report = auto_solve_rulers(
        point_map, detections, auto["objects"], cache_dir=cache_dir,
        evidence_store=str(out / "evidence"), offline=offline,
        refresh=refresh, solve_options=solve_options or None)
    solve = auto_report.get("solve")
    measurement_rows = []
    for row in auto_report.get("objects", []):
        if row["selected_candidate"] is None:
            continue
        cand = next(c for c in row["candidates"]
                    if c["index"] == row["selected_candidate"])
        measurement_rows.append({
            "ruler": row["object"],
            "outline": "detected box",
            "shrink": 0.0,
            "edges": [],
            "measurement": cand["measurement"],
        })
    lookup_rows = {}
    for row in auto_report.get("objects", []):
        for dimension, info in row["lookups"].items():
            lookup_rows[f"{row['object']} {dimension}"] = {
                "status": info["status"],
                "route": "auto",
                "distribution": info["distribution"],
            }
    report: dict = {
        "scene": spec.get("scene", ""),
        "input": {
            "kind": kind,
            "path": input_path,
            "sha256_before": input_hash_before,
            "render": render_info,
        },
        "verdict": auto_report["verdict"],
        "auto": _jsonable(auto_report),
        "detection": {
            "available": bool(detections.get("available")),
            "image": auto["image"],
            "reason": detections.get("reason"),
        },
        "measurements": measurement_rows,
        "lookups": lookup_rows,
    }
    if solve is not None:
        for key, value in solve.items():
            report.setdefault(key, value)
    else:
        report.update({
            "accepted": False,
            "scale_m_per_unit": None,
            "reasons": [
                "no usable ruler observations: "
                + "; ".join(
                    f"{row['object']}: {row['status']}"
                    for row in auto_report.get("objects", []))
            ],
            "rulers_used": [],
            "rulers_rejected": [],
            "leave_one_out": [],
        })
    reference = spec.get("reference_m_per_unit")
    if reference:
        report["reference_m_per_unit"] = float(reference)
        report["error_vs_reference"] = (
            report["scale_m_per_unit"] / float(reference) - 1.0
            if report["verdict"] == "accepted"
            and report.get("scale_m_per_unit") else None)

    scale_target = None
    if kind in ("mesh_render", "ply_points"):
        scale_target = input_path
    elif spec.get("scale_ply"):
        scale_target = spec["scale_ply"]
    if scale_target is not None:
        if report["verdict"] != "accepted":
            report["scaled_ply"] = "not written: scale was rejected"
        else:
            scaled_path = out / (Path(scale_target).stem + "_scaled.ply")
            count = scale_ply(scale_target, str(scaled_path),
                              report["scale_m_per_unit"])
            report["scaled_ply"] = {
                "input": scale_target,
                "output": str(scaled_path),
                "vertices_scaled": count,
            }
    report["input"]["sha256_after"] = _sha256_file(input_path)
    report["input"]["unchanged"] = (
        report["input"]["sha256_after"] == input_hash_before)

    text = json.dumps(_jsonable(report), indent=2)
    (out / "scale-report.json").write_text(text + "\n", encoding="utf-8")
    (out / "scale-report.txt").write_text(
        format_scale_summary(report) + "\n", encoding="utf-8")
    return report


def run_scale_workflow(spec: dict, out_dir, *, cache_dir: str | None = None,
                       offline: bool = False, refresh: bool = False) -> dict:
    """Run the packaged scale workflow for one ruler specification.

    Writes ``scale-report.json`` and ``scale-report.txt`` into
    ``out_dir`` and, only on an accepted verdict, the scaled PLY
    beside them.  Returns the report dict (the JSON file's content).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    inp = spec["input"]
    kind = inp["kind"]
    input_path = inp["path"]
    input_hash_before = _sha256_file(input_path)

    point_map = None
    points = None
    render_info = None
    if kind == "point_map":
        point_map = np.load(input_path, allow_pickle=False)
    elif kind == "ply_points":
        points = load_ply_points(input_path)
        if "auto" in spec:
            # Iteration 29: the cloud is projected through the
            # named frame's camera and the automatic path runs
            # on the projected map; the vertices loaded above
            # serve only the hand-picked branch.
            point_map, render_info = render_cloud_point_map(
                input_path, inp["sparse_dir"], inp["frame"],
                splat_radius=int(inp.get(
                    "splat_radius", CLOUD_SPLAT_RADIUS_PX)))
    else:  # mesh_render
        point_map, render_info = render_mesh_point_map(
            input_path, inp["sparse_dir"], inp["frame"])

    if "auto" in spec:
        return _run_auto_workflow(
            spec, out, point_map, render_info, input_hash_before,
            cache_dir, offline, refresh)

    evidence_store = str(out / "evidence")
    options = spec.get("options", {})
    observations: list[RulerObservation] = []
    measurement_rows = []
    lookup_rows: dict[str, dict] = {}
    for ruler in spec["rulers"]:
        measurement, edges, shrink = _workflow_measure(
            inp, ruler, point_map, points)
        measurement_rows.append({
            "ruler": ruler["name"],
            "outline": ruler.get("outline") or (
                "rectangle" if len(ruler["corners"]) == 4 else "polygon"),
            "shrink": shrink,
            "edges": [list(e) for e in edges],
            "measurement": _jsonable(measurement),
        })
        for meas_spec in ruler["measurements"]:
            meas = dict(meas_spec)
            meas["_span"] = _workflow_span(measurement, edges, meas_spec)
            obs, status, dist = _workflow_lookup(
                meas, ruler, meas_spec["dimension"], evidence_store,
                cache_dir, offline, refresh)
            observations.append(obs)
            lookup_rows[obs.name] = {
                "status": status,
                "route": ("known" if "known_size_m" in meas_spec.get("lookup", {})
                          else "source_url" if "source_url" in meas_spec.get("lookup", {})
                          else "query"),
                "distribution": _jsonable(dist.to_dict()) if dist else None,
            }

    result = solve_scale(
        observations,
        accept_std_log=float(options.get("accept_std_log", 0.05)),
        outlier_z=float(options.get("outlier_z", 3.0)),
        min_rulers=int(options.get("min_rulers", 2)),
    )
    report: dict = {
        "scene": spec.get("scene", ""),
        "input": {
            "kind": kind,
            "path": input_path,
            "sha256_before": input_hash_before,
            "render": render_info,
        },
        "verdict": "accepted" if result.accepted else "rejected",
        **result.to_dict(),
        "measurements": measurement_rows,
        "lookups": lookup_rows,
    }
    reference = spec.get("reference_m_per_unit")
    if reference:
        report["reference_m_per_unit"] = float(reference)
        report["error_vs_reference"] = (
            result.scale_m_per_unit / float(reference) - 1.0
            if result.accepted and result.scale_m_per_unit else None)

    scale_target = None
    if kind in ("ply_points", "mesh_render"):
        scale_target = input_path
    elif spec.get("scale_ply"):
        scale_target = spec["scale_ply"]
    if scale_target is not None:
        if not result.accepted:
            report["scaled_ply"] = "not written: scale was rejected"
        else:
            scaled_path = out / (Path(scale_target).stem + "_scaled.ply")
            count = scale_ply(scale_target, str(scaled_path),
                              result.scale_m_per_unit)
            report["scaled_ply"] = {
                "input": scale_target,
                "output": str(scaled_path),
                "vertices_scaled": count,
            }
    report["input"]["sha256_after"] = _sha256_file(input_path)
    report["input"]["unchanged"] = (
        report["input"]["sha256_after"] == input_hash_before)

    text = json.dumps(_jsonable(report), indent=2)
    (out / "scale-report.json").write_text(text + "\n", encoding="utf-8")
    (out / "scale-report.txt").write_text(
        format_scale_summary(report) + "\n", encoding="utf-8")
    return report


def format_scale_summary(report: dict) -> str:
    """A short human-readable summary of a scale workflow report."""
    lines = []
    lines.append(f"Scene: {report.get('scene') or '(unnamed)'}")
    inp = report.get("input", {})
    lines.append(f"Input: {inp.get('kind')} {inp.get('path')}")
    if inp.get("render"):
        r = inp["render"]
        provenance = ""
        if r.get("source"):
            provenance = (f" ({r['source']}, splat radius "
                          f"{r['splat_radius_px']} px)")
        lines.append(
            f"Rendered point map: frame {r['frame']}, "
            f"{r['width']} x {r['height']}, coverage "
            f"{r['coverage']:.1%}{provenance}")
    lines.append(f"Verdict: {report['verdict']}")
    if report.get("scale_m_per_unit"):
        lines.append(
            f"Scale: {report['scale_m_per_unit']:.6g} m per unit "
            f"(posterior std {report.get('posterior_std_log'):.4f} in "
            "log space)")
    else:
        lines.append("Scale: withheld (rejected)")
    for reason in report.get("reasons", []):
        lines.append(f"Reason: {reason}")
    lines.append("Rulers used:")
    for row in report.get("rulers_used", []):
        lines.append(
            f"  {row['name']}: span {row['relative_span']:.6g} units, "
            f"size {row['size_median_m']:.6g} m, implied scale "
            f"{row['implied_scale']:.6g}, residual "
            f"{row['residual_sigma']:+.2f} sigma")
    for row in report.get("rulers_rejected", []):
        lines.append(f"  rejected: {row['name']} -- {row['reason']}")
    if report.get("leave_one_out"):
        lines.append("Leave-one-out:")
        for row in report["leave_one_out"]:
            lines.append(
                f"  without {row['removed_ruler']}: scale "
                f"{row['scale_without_m_per_unit']:.6g} "
                f"({row['change_percent']:+.2f} percent)")
    for row in report.get("measurements", []):
        m = row["measurement"]
        flags = []
        if m.get("suspect_outline"):
            flags.append("suspect outline")
        if m.get("low_coverage_support"):
            flags.append("low coverage support")
        if m.get("estimator"):
            flags.append(f"estimator {m['estimator']}")
        suffix = f" [{'; '.join(flags)}]" if flags else ""
        lines.append(
            f"Measurement {row['ruler']} ({row['outline']}, shrink "
            f"{row['shrink']:.2f}): plane residual ratio "
            f"{m.get('plane_residual_rel')}{suffix}")
    if report.get("reference_m_per_unit"):
        err = report.get("error_vs_reference")
        lines.append(
            f"Reference: {report['reference_m_per_unit']:.6g} m per unit; "
            f"error {err:+.2%}" if err is not None else
            f"Reference: {report['reference_m_per_unit']:.6g} m per unit "
            "(no accepted scale to compare)")
    scaled = report.get("scaled_ply")
    if isinstance(scaled, dict):
        lines.append(
            f"Scaled PLY: {scaled['output']} "
            f"({scaled['vertices_scaled']} vertices)")
    elif scaled:
        lines.append(f"Scaled PLY: {scaled}")
    lines.append(
        f"Input unchanged: {report.get('input', {}).get('unchanged')}")
    return "\n".join(lines)


def scale_main(argv=None) -> int:
    """``splat2world-scale``: the packaged accidental-rulers workflow.

    Follows the repository's post-reconstruction tool pattern (see
    ``validate:main``): argparse, one clear error line instead of a
    traceback for expected failures, exit 0 accepted / 2 rejected /
    1 error.
    """
    parser = argparse.ArgumentParser(
        prog="splat2world-scale",
        description=(
            "Metric scale for a finished reconstruction from "
            "accidental rulers: measure ruler outlines on the "
            "output, look their real sizes up on the free web, "
            "solve the gated scale, and write a scale report (and, "
            "only when accepted, a scaled PLY)."),
    )
    parser.add_argument("spec", help="ruler specification JSON file")
    parser.add_argument("--out-dir", required=True, type=Path,
                        help="folder for scale-report.json, "
                             "scale-report.txt and the scaled PLY")
    parser.add_argument("--cache-dir", default=None,
                        help="lookup cache folder (query route)")
    parser.add_argument("--offline", action="store_true",
                        help="serve query-route lookups from the cache only")
    parser.add_argument("--refresh", action="store_true",
                        help="ignore cached query-route lookups")
    args = parser.parse_args(argv)
    try:
        spec = load_ruler_spec(args.spec)
        report = run_scale_workflow(
            spec, args.out_dir, cache_dir=args.cache_dir,
            offline=args.offline, refresh=args.refresh)
    except (OSError, ValueError, KeyError, LookupFailure) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(format_scale_summary(report))
    return 0 if report["verdict"] == "accepted" else 2




def _observation_from_dict(data: dict) -> RulerObservation:
    return RulerObservation(
        name=data["name"],
        query=data.get("query", ""),
        dimension=data.get("dimension", "height"),
        relative_span=float(data["relative_span"]),
        span_rel_uncertainty=float(data.get("span_rel_uncertainty", 0.0)),
        known_size_m=data.get("known_size_m"),
        known_sigma_log=float(data.get("known_sigma_log", 0.01)),
        known_source=data.get("known_source", ""),
    )


def run_scene(args) -> int:
    with open(args.observations, encoding="utf-8") as fh:
        scene = json.load(fh)
    options = scene.get("options", {})
    cache_dir = args.cache_dir or options.get("cache_dir")
    offline = args.offline or bool(options.get("offline", False))
    allow_catalog = args.allow_catalog or bool(
        options.get("allow_catalog_fallback", False)
    )
    observations: list[RulerObservation] = []
    lookup_status: dict[str, str] = {}
    for raw_obs in scene["rulers"]:
        obs = _observation_from_dict(raw_obs)
        if obs.known_size_m:
            lookup_status[obs.name] = "supplied (no lookup)"
        else:
            cache = _load_cache(cache_dir or default_cache_dir())
            key = f"{obs.query.strip().lower()}|{obs.dimension}"
            was_cached = key in cache
            try:
                obs.size = lookup_size(
                    obs.query,
                    obs.dimension,
                    cache_dir=cache_dir,
                    offline=offline,
                    refresh=args.refresh,
                    allow_catalog=allow_catalog,
                )
                lookup_status[obs.name] = (
                    "cache" if was_cached and not args.refresh else "web"
                )
                if obs.size.source_type == "catalog_fallback":
                    lookup_status[obs.name] = "catalog_fallback"
            except LookupFailure as exc:
                lookup_status[obs.name] = f"failed: {exc}"
                observations.append(obs)
                continue
        observations.append(obs)

    result = solve_scale(
        observations,
        accept_std_log=args.accept_std,
        outlier_z=args.outlier_z,
        min_rulers=args.min_rulers,
    )
    report = {
        "scene": scene.get("scene", ""),
        "verdict": "accepted" if result.accepted else "rejected",
        "lookup_status": lookup_status,
        **result.to_dict(),
    }
    if args.apply_ply:
        if not result.accepted:
            report["ply"] = "not written: scale was rejected"
        else:
            count = scale_ply(
                args.apply_ply[0], args.apply_ply[1], result.scale_m_per_unit
            )
            report["ply"] = {
                "input": args.apply_ply[0],
                "output": args.apply_ply[1],
                "vertices_scaled": count,
            }
    text = json.dumps(report, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    print(text)
    return 0 if result.accepted else 2


def run_propose(args) -> int:
    print(json.dumps({
        "proposals": propose_ruler_queries(args.labels),
        "automatic_detection": automatic_detection_status(),
    }, indent=2))
    return 0


def run_lookup(args) -> int:
    try:
        dist = lookup_size(
            args.query,
            args.dimension,
            cache_dir=args.cache_dir,
            offline=args.offline,
            refresh=args.refresh,
            allow_catalog=args.allow_catalog,
        )
    except LookupFailure as exc:
        print(f"lookup failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(dist.to_dict(), indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="splat2world-rulers",
        description=(
            "Metric scale from accidental rulers: look up real object "
            "sizes on the free web and solve for a scene's global scale."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_solve = sub.add_parser("solve", help="solve the scale for a scene")
    p_solve.add_argument("observations", help="scene observations JSON file")
    p_solve.add_argument("--out", help="write the scale report JSON here")
    p_solve.add_argument("--cache-dir", default=None)
    p_solve.add_argument("--offline", action="store_true",
                         help="use only the lookup cache")
    p_solve.add_argument("--refresh", action="store_true",
                         help="ignore cached lookups and search again")
    p_solve.add_argument("--allow-catalog", action="store_true",
                         help="allow the built-in fallback catalog when "
                              "a web lookup fails")
    p_solve.add_argument("--accept-std", type=float, default=0.05,
                         help="posterior log-space std acceptance gate")
    p_solve.add_argument("--outlier-z", type=float, default=3.0)
    p_solve.add_argument("--min-rulers", type=int, default=2)
    p_solve.add_argument("--apply-ply", nargs=2, metavar=("IN", "OUT"),
                         help="also write a metric-scaled copy of a PLY")
    p_solve.set_defaults(func=run_scene)

    p_propose = sub.add_parser(
        "propose",
        help="turn scene object labels into ruler lookup queries "
             "(manual-prompt path; no sizes are asserted)",
    )
    p_propose.add_argument("labels", nargs="+", help="object labels, quoted")
    p_propose.set_defaults(func=run_propose)

    p_lookup = sub.add_parser("lookup", help="look up one object's size")
    p_lookup.add_argument("query")
    p_lookup.add_argument("--dimension", default="height")
    p_lookup.add_argument("--cache-dir", default=None)
    p_lookup.add_argument("--offline", action="store_true")
    p_lookup.add_argument("--refresh", action="store_true")
    p_lookup.add_argument("--allow-catalog", action="store_true")
    p_lookup.set_defaults(func=run_lookup)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
