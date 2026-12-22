# Accidental rulers: metric scale from web-looked-up object sizes

## What this does

Reconstruction models used by this pipeline produce geometry that has the
right shape but an unknown size: the whole scene is correct up to one
global scale factor. A room might come out 2.5 times too small and
nothing in the geometry itself says so, because a photograph of a real
room and a photograph of a perfect scale model of that room can be
identical.

This module recovers the missing scale from **accidental rulers**:
everyday objects that happen to be visible in the scene and whose real
physical size is known or can be found on the public web — a door, a
light switch plate, a beverage can, a specific phone or bookcase model.
The method follows the paper *MAGE: Metric Agentic Geometry Estimation
using Accidental Rulers* (arXiv:2612.17342). The authors released no
code; this is an original implementation of the published method.

Web lookup is not an add-on here, it is the mechanism. There is no
pre-baked table of object sizes at the core of this module. An agent
searches the web for each ruler, reads the evidence, and confirms the
size; only confirmed, source-carrying values enter the calculation.

## The agentic workflow (primary route: the MCP server)

`accidental_rulers_mcp.py` is a Model Context Protocol server (stdio
transport, official MCP Python SDK) that exposes the workflow as tools
an agent calls:

| Tool | What it does |
| --- | --- |
| `ruler_web_search` | Free web search (no account, no key, no paid service). Backends: Wikipedia search in ten languages, GSMArena, Bing RSS, DuckDuckGo HTML. Returns titles, URLs and snippets, and reports per-backend failures honestly. |
| `ruler_fetch_page` | Fetches a page and returns its plain text so the agent can read the evidence itself. |
| `ruler_extract_dimensions` | Deterministic helper that pulls candidate dimension values out of text, normalised to metres and labelled by kind (height, width, diameter, depth, length) where the surrounding text determines it. Candidates are **not** asserted to be true. |
| `ruler_record_evidence` | Records one agent-confirmed size into the evidence store, with its source URL and an optional note. |
| `ruler_size_distribution` | Builds the log-space size distribution from all recorded evidence for an object. |
| `ruler_solve_scale` | Solves the scene scale from ruler observations (see below). |
| `ruler_measure_span` | Measures a ruler's span in a saved NumPy point map (.npy, H x W x 3) between two image endpoints. |
| `ruler_propose_queries` | The manual-prompt candidate path: turn object labels seen in a scene into lookup queries (see "Ruler candidates" below). |

The agent's job in this loop is judgement: choosing queries (adapting
language to where the evidence lives — the 330 ml beverage can is
documented in the German-language can article, for example), telling a
product's own specification page apart from comparison pages, and
telling the object's own size apart from sibling variants and package
dimensions listed on the same page. Extraction alone never asserts
truth; `ruler_record_evidence` is the confirmation step, and everything
downstream works only from recorded evidence.

Start the server with:

```bash
pip install "mcp>=1.2,<2"   # or: pip install -e ".[mcp]"
python3 accidental_rulers_mcp.py
```

and register it with any MCP client under the command
`splat2world-rulers-mcp` once the package is installed. The evidence
store and lookup cache live in the directory named by the
`ACCIDENTAL_RULERS_DIR` environment variable, or in
`~/.cache/splat2world/accidental_rulers` by default.

## How the scale is solved

Each ruler contributes one equation. If a ruler's real size is *x*
metres and its span in the reconstruction is *y* relative units, then
the scene scale *s* (metres per relative unit) satisfies *x = s · y*.
Sizes are uncertain, so each ruler's size is a probability distribution
over log size, and the solver combines all rulers in log space
(theta = log s): the posterior over theta is proportional to a flat
prior times, for each ruler, its size density evaluated at the size
that theta implies. The reported scale is the maximum of that posterior
(the MAP estimate).

Size distributions follow the paper's families:

- **Student's t in log space** — a known, exact size (a manufactured
  product, a standard dimension). Narrow; heavy tails forgive a single
  bad source.
- **Mixture of Student's t components** — a product sold in a few
  discrete sizes (door widths; the BILLY bookcase at 40 cm and 80 cm
  wide). All components are reported; the most-evidenced component is
  the headline median.
- **Log-normal** — a population-distributed size (values that
  genuinely spread).

**Outliers.** After each solve, every ruler's residual is measured in
standard deviations from the consensus. A ruler beyond 3 standard
deviations is flagged, excluded with its reason recorded, and the
solve runs again — provided enough rulers remain.

**The acceptance gate.** The posterior standard deviation in log space
is the uncertainty of the scale itself. The scale is *accepted* only
when at least 2 rulers survive and that standard deviation is at most
0.05 (about 5 percent). Otherwise the verdict is *rejected*: the report
withholds the scale as untrusted and lists the reasons. A rejected
scale must not be applied to geometry.

## The command-line tool (deterministic route)

`accidental_rulers.py` also works without an agent. Its `lookup`
subcommand runs the same search backends itself, clusters the
extracted values page-first, and builds the same distributions; its
`solve` subcommand reads a scene file, performs any needed lookups,
solves, and writes the report. This route is convenient for batch work;
the MCP route above is the one that puts an agent's judgement between
the web and the evidence store.

**Relevance filtering (pooled route).** Clustering alone is not
enough for the pooled route: a page can state a size that *agrees
numerically* with the right answer while being about a different
object entirely. An early pooled door lookup merged a vehicle page
into the door evidence and shifted the median from 2.032 m to
1.982 m. The pooled builder now scores every page cluster for
relevance — query object terms present in the page's URL, title, and
the contexts of its own dimension mentions — and excludes clusters
from pages that do not support the queried object, however well they
agree. Excluded pages are listed, with their median and the reason,
in the result's `excluded` field, so the audit trail shows what was
*not* used and why. With this in place, the pooled door lookup
returns 2.031 m and its excluded list shows the irrelevant pages it
dropped. Clustering is also anchored (a value joins a cluster only
within 5 percent of the cluster's smallest value), so a chain of
nearby values can no longer drift a cluster's median to an end value.

```bash
python3 accidental_rulers.py lookup "iPhone 15 Pro Max" --dimension height
python3 accidental_rulers.py solve scene.json --out report.json
python3 accidental_rulers.py solve scene.json --apply-ply scene.ply scene_metric.ply
```

Scene file format:

```json
{
  "scene": "kitchen capture 12",
  "rulers": [
    {"name": "door", "query": "standard interior door height",
     "dimension": "height", "relative_span": 0.8128,
     "span_rel_uncertainty": 0.01},
    {"name": "can", "query": "Getränkedose 330 ml",
     "dimension": "height", "relative_span": 0.046},
    {"name": "phone", "dimension": "height", "relative_span": 0.06396,
     "known_size_m": 0.1599, "known_sigma_log": 0.01,
     "known_source": "https://www.gsmarena.com/apple_iphone_15_pro_max-12548.php"}
  ]
}
```

Each ruler either names a `query` (looked up on the web, or served
from the cache) or supplies a `known_size_m` with its source — the
documented route for offline scenes. `relative_span` is the ruler's
measured size in the reconstruction's units; the library functions
`span_from_point_map` and `span_from_depth` compute it from two image
endpoints on a point map or depth map.

The report records the verdict, the scale in metres per relative unit
(when accepted), the posterior uncertainty, every ruler used with its
looked-up size and **source URLs**, every ruler rejected or failed with
its reason, and whether each size came from the web, the cache, the
fallback catalog, or was supplied. Exit status is 0 when the scale is
accepted, 2 when it is rejected, 1 on errors.

## Cache, offline mode, and the fallback catalog

Lookups are cached on disk (query + dimension → distribution, sources,
timestamp) so repeated runs do not search again. `--refresh` forces a
new search. `--offline` serves only the cache and fails clearly on a
miss. A tiny built-in catalog of extremely standard sizes (door height
and width, each with its source) exists only as an opt-in fallback
(`--allow-catalog`) for when the web is unreachable; results from it
are flagged `catalog_fallback` in every report. It is a fallback, not
the mechanism.

## Auditing a result

Every size in a report traces to source URLs, and the evidence store
(`evidence.json` in the store directory) lists each recorded value,
its source, and the note the agent left. To check a scale by hand:
open the sources, confirm the values are the objects' own sizes for
the stated dimension kind (not a sibling variant, not package
dimensions), and confirm the residuals in the report are small.

## Ruler candidates

Automatic detection of rulers in images is **not implemented** (see
Limits). The implemented candidate step is the manual-prompt path:
a human, or an agent viewing the scene, supplies the object labels
visible in it, and the module turns each label into the dimensions
worth measuring and a ready-made lookup query per dimension —
`ruler_propose_queries` on the MCP server, or:

```bash
python3 accidental_rulers.py propose "door" "soda can" "IKEA BILLY bookcase"
```

The same command reports the automatic-detection status honestly:
the repository's detector is WildDet3D / WildTrack3D (see
`wildtrack3d_adapter.py`), a text-prompted video tracking model that
needs its own weights and a GPU environment; it is not importable
from this module's environment, so no detection result is ever
fabricated here. Proposals assert no sizes — every proposed query
still goes through search, fetch, confirmation and evidence
recording like any other ruler.

## Limits

- One global scale per scene. The module cannot fix geometry that is
  wrong by different amounts in different places.
- Ruler measurement input is supplied, or computed from two endpoints
  on a point/depth map. **Automatic detection and segmentation of
  rulers in images is not implemented** — the candidate step above is
  a manual-prompt path, for the reason stated there.
- Search backends are free public endpoints and some are bot-walled
  from some networks at some times; the tools report those failures
  per backend instead of hiding them, and the cache means a size only
  has to be fetched once. Measured from the current test environment:
  DuckDuckGo HTML is bot-walled (anomaly pages and timeouts — it is
  kept as a last backend but no longer retried, which cut minutes
  from live lookups), Brave returns 429, Ecosia and the Qwant API
  return 403, Mojeek serves a captcha, Yandex serves a captcha, and
  public SearXNG instances variously rate-limit (429), refuse (418),
  or disable JSON. The routes that carry successful lookups are
  Wikipedia (search in ten languages; the pooled route fetches six),
  GSMArena, and Bing RSS, plus direct fetching of the
  dimension-reference pages those backends surface.
- A size distribution is only as good as its sources. The gate rejects
  scales whose rulers disagree, but two sources repeating the same
  wrong number will agree; that is why sources are printed in every
  report for human audit.

## Tests

```bash
python3 -m pytest tests/test_accidental_rulers.py tests/test_accidental_rulers_mcp.py
```

The suite covers the extraction parser (millimetres, centimetres,
inches, fractional inches, feet-and-inches, dimension pairs and
triples, and nearest-label kind binding — a label that *follows* a
value wins when it is nearer, which is what stops a can lid's
diameter being read as its height), solver arithmetic against known
ground truth (clean, noisy, outlier, and refusal cases), the
measurement helpers, PLY scaling, the evidence store and cache
(including an offline cache round-trip), the pooled relevance filter
(a fixture reproducing the vehicle-page contamination, with the
median asserted back at the door size), and MCP protocol round-trips
(server start, tool listing, and an extract → record → distribution →
solve flow through the protocol). Live tests then run the same flows
against the real web — through the MCP tools for the door height and
width (the width test checks the full standard mixture, primary
32 in), the 330 ml can, the 355 ml can (122.7 mm — verified live in
iteration 2 through the drink-can article route; the test asserts
rather than skips), the switch plate (standard 2.75 × 4.5 in, with
midway and jumbo variants recorded but never primary), the BILLY
bookcase and a named phone — and skip with the reason, rather than
passing silently, when a source is unreachable from the test machine.
Live tests are slow by design (real searches and fetches); select
them with `-k live`, or everything else with `-k "not live"`.
