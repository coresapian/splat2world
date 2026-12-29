"""FastAPI surface for splat2world.

Exposes the cheap, read-only operations of the pipeline over HTTP:
run validation (validate.validate_run), PLY and GLB header parsing
(validate.parse_ply_header / validate.parse_glb_mesh_counts), and
pipeline output-path planning (orchestrator.output_paths on a Config).
No endpoint starts a pipeline run; training, COLMAP, and the TSDF stage
stay command-line only.

Security: this server fails closed. Set
``SPLAT2WORLD_ALLOWED_ROOTS`` to a path-separator-delimited list of
allowed directories (e.g. ``/data/runs:/srv/outputs``). When the
variable is unset or empty, every filesystem-inspecting endpoint
rejects the request with HTTP 403. When it is set, all endpoints,
including output-path planning, reject paths resolving outside those
roots with HTTP 403. Error responses are generic: they never echo
filesystem paths or operating-system error text back to the caller.

Run with:  uvicorn api:app --host 127.0.0.1 --port 8000
Requires the `api` extra:  pip install "splat2world[api]"
"""

from __future__ import annotations

import hmac
import ipaddress
from contextlib import asynccontextmanager
import os
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse

import orchestrator
import validate

def _canonical_ip(text: str):
    """The canonical string form of an IP address, or None.

    IPv4-mapped IPv6 forms compare as their IPv4 address (a peer
    arrives in whichever form the socket reports), and a scope id
    is dropped: a peer never carries one, so keeping it would
    make the entry unmatchable.
    """
    try:
        address = ipaddress.ip_address(text.strip())
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped is not None:
            return str(address.ipv4_mapped)
        if address.scope_id:
            address = ipaddress.IPv6Address(int(address))
    return str(address)


def _entry_problem(part: str):
    """Why a trusted-proxy entry cannot be used, or None.

    An entry that is not an IP address can never match a peer,
    and an unspecified address (0.0.0.0 or ::) is not a proxy: an
    operator who writes one means "the local proxy" and would
    silently un-trust it, so both are refused rather than
    quietly dropped at request time.
    """
    try:
        address = ipaddress.ip_address(part.strip())
    except ValueError:
        return "not an IP address"
    if address.is_unspecified:
        return "an unspecified address, which is not a proxy"
    # The mapped form of the unspecified address is not itself
    # unspecified, but it canonicalises to it, and the trusted
    # set stores canonical forms: refuse it here too.
    canonical = _canonical_ip(part)
    if canonical is not None and ipaddress.ip_address(canonical).is_unspecified:
        return "an unspecified address, which is not a proxy"
    if isinstance(address, ipaddress.IPv6Address) and address.scope_id:
        return "an address with a scope id, which a peer never reports"
    return None


_INVALID_PROXY_WARNED: set = set()


def _trusted_proxies() -> set:
    """Canonical IP addresses of the trusted proxies.

    Entries that are not IP addresses are dropped, with a loud
    warning: silently trusting nothing would hand forwarded
    clients the proxy's own (possibly loopback) identity, which
    is the fail-open this list exists to prevent. The startup
    check below refuses to serve at all while such an entry is
    configured.
    """
    raw = os.environ.get("SPLAT2WORLD_TRUSTED_PROXIES", "")
    trusted = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        problem = _entry_problem(part)
        if problem is not None:
            if part not in _INVALID_PROXY_WARNED:
                _INVALID_PROXY_WARNED.add(part)
                print(
                    f"WARNING: SPLAT2WORLD_TRUSTED_PROXIES entry {part!r} is "
                    f"{problem} and is ignored; use plain, specific IP "
                    "addresses only (no hostnames, CIDR ranges, ports, "
                    "unspecified addresses, or scope ids).",
                    file=sys.stderr,
                )
        else:
            trusted.add(_canonical_ip(part))
    return trusted


def _invalid_proxy_entries() -> list:
    raw = os.environ.get("SPLAT2WORLD_TRUSTED_PROXIES", "")
    return [part.strip() for part in raw.split(",")
            if part.strip() and _entry_problem(part) is not None]


def _validate_proxy_config() -> None:
    invalid = _invalid_proxy_entries()
    if invalid:
        raise RuntimeError(
            f"SPLAT2WORLD_TRUSTED_PROXIES entries are not usable IP "
            f"addresses: {invalid}; use plain, specific IP addresses "
            "only (no hostnames, CIDR ranges, ports, unspecified "
            "addresses, or scope ids)."
        )


@asynccontextmanager
async def _lifespan(_app):
    _validate_proxy_config()
    yield


app = FastAPI(title="splat2world", version="0.1.0", lifespan=_lifespan)

# Authentication and rate limiting, consistent with the live
# tracking server: when SPLAT2WORLD_API_TOKEN is set, every request
# outside /health must carry it (Authorization: Bearer or
# X-Splat2world-Token). When it is not set, only loopback clients
# are served. Forwarded headers are honoured only from proxies
# named in SPLAT2WORLD_TRUSTED_PROXIES, a comma-separated list of
# plain, specific IP addresses (IPv4 or IPv6, any standard form;
# entries are canonicalised before comparison, and IPv4-mapped
# forms compare as their IPv4 address). Hostnames, CIDR ranges,
# ports, unspecified addresses, and scope ids are not accepted
# there: such an entry can never match a peer, so it is refused
# at startup rather than silently un-trusting the proxy. A
# link-local entry is interface-agnostic for the same reason:
# with no scope to name an interface, it trusts that address
# on any interface it arrives on. A per-client rate limit
# applies either way.
_API_RATE_WINDOW = 60.0
_RATE_MAX_DEFAULT = 120
_RATE_MAX_CEILING = 100_000


def _echo_env_value(raw: str) -> str:
    """A bounded, escaped rendering of an environment value for
    a warning: control characters are escaped (a newline or an
    escape sequence in the value must not reach the log
    verbatim), the rendering is truncated past forty characters,
    and the value's full length is stated, so a huge or hostile
    value can neither flood nor forge the log."""
    escaped = raw.encode("unicode_escape").decode("ascii")
    if len(escaped) <= 40:
        return f"'{escaped}'"
    return f"'{escaped[:40]}'... ({len(raw)} characters total)"


def _rate_max() -> int:
    """The per-client rate limit, from the environment.

    The grammar is ours, not the integer parser's: after
    stripping, the value must be ASCII digits only (the parser
    would also accept underscores, signs, and non-ASCII digits).
    Zero is unusable, not a setting: it falls back to the
    default like any other bad value, because a typo must
    neither refuse every request (zero as a limit) nor lift the
    limit entirely (zero as unlimited). A value above the
    ceiling clamps to the ceiling with a warning, so the limit
    cannot be disabled by a large number in silence either.
    A digit string too long for the interpreter to convert
    falls back the same way. Every fallback and clamp is loud,
    and the echoed value is bounded and escaped.
    """
    raw = os.environ.get(
        "SPLAT2WORLD_API_RATE_MAX_PER_MIN", str(_RATE_MAX_DEFAULT))
    text = raw.strip()
    if text and all(ch in "0123456789" for ch in text):
        try:
            value = int(text)
        except ValueError:
            # A digit string past the interpreter's conversion
            # limit (4,300 digits by default) cannot be converted
            # at all; it is unusable here and falls back like any
            # other bad value, rather than crashing the import.
            value = 0
        if value >= 1:
            if value > _RATE_MAX_CEILING:
                print(
                    "WARNING: SPLAT2WORLD_API_RATE_MAX_PER_MIN "
                    f"{_echo_env_value(raw)} is above the ceiling of "
                    f"{_RATE_MAX_CEILING}; using {_RATE_MAX_CEILING} "
                    "requests per minute.",
                    file=sys.stderr,
                )
                return _RATE_MAX_CEILING
            return value
    print(
        "WARNING: SPLAT2WORLD_API_RATE_MAX_PER_MIN "
        f"{_echo_env_value(raw)} is not a positive whole number; "
        f"using the default of {_RATE_MAX_DEFAULT} requests per "
        "minute.",
        file=sys.stderr,
    )
    return _RATE_MAX_DEFAULT


_API_RATE_MAX = _rate_max()
_API_RATE_HITS: dict = {}
_API_RATE_LOCK = threading.Lock()
_LOCAL_CLIENTS = {"127.0.0.1", "::1", "localhost", "testclient"}


def _api_rate_ok(client: str) -> bool:
    now = time.time()
    with _API_RATE_LOCK:
        hits = [h for h in _API_RATE_HITS.get(client, []) if now - h < _API_RATE_WINDOW]
        if len(hits) >= _API_RATE_MAX:
            _API_RATE_HITS[client] = hits
            return False
        hits.append(now)
        _API_RATE_HITS[client] = hits
        return True




_UNTRUSTED_FORWARD = "untrusted-forward"


def _effective_client(request, peer: str) -> str:
    """The client identity for the loopback rule and the rate limit.

    Forwarded headers are read only from an allowlisted proxy
    (SPLAT2WORLD_TRUSTED_PROXIES). The chain is walked from the
    right: the peer is the one address the server actually
    observed, each hop to the left is believed only while the hop
    to its right is a trusted proxy, and the first untrusted entry
    from the right is the client. Taking the first entry instead
    would let any client prepend a loopback claim that the proxy
    then appends its own observation behind.

    Fail closed throughout: a trusted peer that supplies no chain,
    or a chain containing anything that is not a valid IP address,
    yields an identity that is not local and rate-limits on its
    own, rather than the proxy's own possibly-loopback identity.
    """
    peer_ip = _canonical_ip(peer)
    if peer_ip is None or peer_ip not in _trusted_proxies():
        return peer
    # Every X-Forwarded-For header line forms the chain, in order:
    # a proxy chain may arrive as several lines, and reading only
    # one would drop the hops the later lines carry.
    forwarded = ",".join(
        value.decode("latin-1")
        for name, value in request.scope.get("headers", [])
        if name.lower() == b"x-forwarded-for"
    )
    entries = []
    for part in forwarded.split(","):
        part = part.strip()
        if not part:
            continue
        canonical = _canonical_ip(part)
        if canonical is None:
            return _UNTRUSTED_FORWARD
        entries.append(canonical)
    if not entries:
        return _UNTRUSTED_FORWARD
    trusted = _trusted_proxies()
    chain = entries + [peer_ip]
    index = len(chain) - 1
    while index > 0 and chain[index] in trusted:
        index -= 1
    return chain[index]


def _client_is_local(identity: str, peer: str) -> bool:
    """Whether an identity counts as a local client.

    A direct peer is judged by the socket: the loopback names the
    local tooling and the test harness use count, as does a
    loopback address. A forwarded identity must be a loopback IP
    address; a forwarded name such as "localhost" proves nothing.
    """
    # Canonicalised first: an IPv4-mapped loopback is loopback,
    # which the raw mapped form does not report.
    canonical = _canonical_ip(identity)
    if canonical is not None and ipaddress.ip_address(canonical).is_loopback:
        return True
    return identity == peer and identity in _LOCAL_CLIENTS


@app.middleware("http")
async def _auth_and_rate_limit(request, call_next):
    if request.url.path == "/health":
        return await call_next(request)
    raw_peer = request.client.host if request.client else "unknown"
    # Canonicalised once, here: a peer that arrives in mapped
    # form is the same client as its plain form, for the local
    # check and for the rate-limit bucket alike. Names the local
    # tooling uses are not addresses and pass through unchanged.
    peer = _canonical_ip(raw_peer) or raw_peer
    client = _effective_client(request, peer)
    token = os.environ.get("SPLAT2WORLD_API_TOKEN", "")
    if token:
        supplied = request.headers.get("authorization", "")
        given = supplied[7:] if supplied.startswith("Bearer ") else request.headers.get("x-splat2world-token", "")
        if not hmac.compare_digest(given.encode("utf-8"), token.encode("utf-8")):
            return JSONResponse({"detail": "authentication required"}, status_code=401)
    elif not _client_is_local(client, peer):
        return JSONResponse({"detail": "authentication required"}, status_code=401)
    if not _api_rate_ok(client):
        return JSONResponse({"detail": "rate limit exceeded"}, status_code=429)
    return await call_next(request)


def _allowed_roots() -> list[Path]:
    raw = os.environ.get("SPLAT2WORLD_ALLOWED_ROOTS", "").strip()
    if not raw:
        return []
    roots: list[Path] = []
    for entry in raw.split(os.pathsep):
        entry = entry.strip()
        if entry:
            roots.append(Path(entry).expanduser().resolve())
    return roots


def _resolve_checked_path(raw: str, label: str = "path") -> Path:
    if not raw or "\x00" in raw:
        raise HTTPException(status_code=400, detail=f"invalid {label}")
    try:
        candidate = Path(raw)
        resolved = candidate.resolve()
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=400, detail=f"invalid {label}") from None
    roots = _allowed_roots()
    if not roots:
        raise HTTPException(
            status_code=403,
            detail="filesystem access is not configured on this server",
        )
    if not any(resolved.is_relative_to(root) for root in roots):
        raise HTTPException(
            status_code=403,
            detail=f"{label} is outside the allowed area",
        )
    return resolved


def _scan_tree(root: Path) -> dict:
    """Snapshot a directory tree: for every entry, its resolved path
    and file identity. Used both for the root check and for detecting
    a tree that changes while it is being validated."""
    snapshot: dict = {}
    seen: set[Path] = set()
    stack = [root]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        try:
            entries = list(os.scandir(current))
        except OSError:
            # Fail closed: a directory that cannot be listed cannot
            # be verified, so the tree is refused, not skipped.
            raise HTTPException(status_code=403, detail="unreadable directory in tree") from None
        for entry in entries:
            if len(snapshot) > 100000:
                raise HTTPException(status_code=403, detail="directory tree is too large to verify")
            try:
                resolved = Path(entry.path).resolve()
                stat = entry.stat(follow_symlinks=True)
                identity = (str(resolved), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
            except (OSError, ValueError):
                raise HTTPException(status_code=403, detail="invalid path in directory tree") from None
            snapshot[entry.path] = identity
            try:
                if entry.is_dir(follow_symlinks=True):
                    stack.append(resolved)
            except OSError:
                raise HTTPException(status_code=403, detail="unreadable entry in directory tree") from None
    return snapshot


def _assert_tree_within_roots(root: Path) -> dict:
    """Root-check every entry under a directory, following symlinks.

    validate_run reads child files (metadata, images, sparse models,
    segmentation output) and follows symlinks while doing so, so a
    child symlink must not escape the allowed roots even when the
    top-level directory is inside them. Every resolved child is
    checked exactly like a top-level path.
    """
    roots = _allowed_roots()
    snapshot = _scan_tree(root)
    for identity in snapshot.values():
        resolved_str = identity[0]
        if not any(Path(resolved_str).is_relative_to(r) for r in roots):
            raise HTTPException(status_code=403, detail="path in directory tree is outside the allowed area")
    return snapshot


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/ply/header")
def ply_header(path: str = Query(..., description="Path to a PLY file on the server")) -> dict:
    target = _resolve_checked_path(path, "path")
    try:
        is_file = target.is_file()
    except OSError as error:
        raise HTTPException(status_code=403, detail="cannot access file") from None
    if not is_file:
        raise HTTPException(status_code=404, detail="no such file")
    header = validate.parse_ply_header(target)
    if header is None:
        raise HTTPException(status_code=422, detail="could not parse a PLY header")
    return {"path": str(target), "header": header}


@app.get("/glb/counts")
def glb_counts(path: str = Query(..., description="Path to a GLB file on the server")) -> dict:
    target = _resolve_checked_path(path, "path")
    try:
        is_file = target.is_file()
    except OSError as error:
        raise HTTPException(status_code=403, detail="cannot access file") from None
    if not is_file:
        raise HTTPException(status_code=404, detail="no such file")
    counts = validate.parse_glb_mesh_counts(target)
    if counts is None:
        raise HTTPException(status_code=422, detail="could not parse GLB mesh counts")
    return {"path": str(target), "counts": counts}


@app.get("/validate")
def validate_run(output_dir: str, work_dir: str | None = None) -> dict:
    target = _resolve_checked_path(output_dir, "output_dir")
    resolved_work = (
        _resolve_checked_path(work_dir, "work_dir") if work_dir else None
    )
    try:
        is_dir = target.is_dir()
    except OSError as error:
        raise HTTPException(status_code=403, detail="cannot access directory") from None
    if not is_dir:
        raise HTTPException(status_code=404, detail="no such directory")
    auto_work = True
    effective_work = resolved_work
    if resolved_work is None:
        roots = _allowed_roots()
        candidate = validate._default_work_dir(target).resolve()
        auto_work = any(candidate.is_relative_to(root) for root in roots)
        if auto_work and candidate.is_dir():
            effective_work = candidate
    before_target = _assert_tree_within_roots(target)
    before_work = None
    if effective_work is not None and effective_work.is_dir():
        before_work = _assert_tree_within_roots(effective_work)
    report = validate.validate_run(target, resolved_work, auto_work_dir=auto_work)
    # A local writer could swap an entry between the check above and
    # the reads inside validate_run. Re-scan and compare: any change
    # discards the report. (A writer racing inside the validation
    # window itself cannot be excluded by path checks alone; that
    # residual needs descriptor-relative reads throughout the
    # validator and is recorded as a known limit.)
    if _scan_tree(target) != before_target:
        raise HTTPException(status_code=403, detail="directory tree changed during validation")
    if before_work is not None and _scan_tree(effective_work) != before_work:
        raise HTTPException(status_code=403, detail="directory tree changed during validation")
    return {
        "output_dir": report.output_dir,
        "verdict": report.verdict,
        "exit_code": report.exit_code(),
        "checks": [asdict(check) for check in report.checks],
    }


@app.get("/plan/output-paths")
def output_paths(
    input_path: str,
    output_dir: str,
    work_dir: str,
    nerficg_dir: str,
) -> dict:
    checked = {
        label: _resolve_checked_path(val, label)
        for label, val in (
            ("input_path", input_path),
            ("output_dir", output_dir),
            ("work_dir", work_dir),
            ("nerficg_dir", nerficg_dir),
        )
    }
    try:
        cfg = orchestrator.Config(**checked)
    except ValueError:
        raise HTTPException(status_code=422, detail="invalid configuration") from None
    planned = orchestrator.output_paths(cfg)
    roots = _allowed_roots()
    for value in planned.values():
        resolved = Path(value).resolve()
        if not any(resolved.is_relative_to(root) for root in roots):
            raise HTTPException(status_code=403, detail="planned output path is outside the allowed area")
    return {"output_paths": planned}
