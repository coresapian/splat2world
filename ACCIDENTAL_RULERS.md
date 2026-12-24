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

**Leave-one-out audit.** The solve report also carries, for every
ruler that was used, the scale that would result if that ruler alone
were removed (with the posterior standard deviation of that reduced
solve and the percentage the scale moves). This mirrors the audit
surface of the MAGE project's interactive demo, where each ruler
votes its own scale (one demo scene: rulers alone x1.255) and the
combined solve is shown beside them (x1.228). A ruler whose removal
moves the scale a long way, or moves it consistently toward the
other rulers' consensus, is the first place to look when a result
is questioned.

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

### Specification-page tier (pooled route)

When the primary pooled search returns no distribution, or one
resting on a single source, the pooled lookup runs a second tier
before giving up: it discovers specification-style pages --
manufacturer, retailer and dimension-reference pages -- and pools
any that pass the same relevance filter as the primary route. The
tier is a mechanism, not a list of sites. Its discovery routes are:

- the search backends that answer from this network (Bing RSS and
  DuckDuckGo HTML), re-queried with specification-flavoured
  variants of the query ("dimensions", "size chart",
  "specifications", "size guide");
- the Marginalia search engine, whose index favours independent
  reference pages;
- links followed out of the encyclopaedia pages the primary route
  already fetched, kept only when the link's address shares a word
  with the query or reads like a specification page;
- the Wayback Machine's availability service, used only when a
  discovered page itself no longer loads, with the evidence kept
  under the original address (an archived copy is the same source,
  never a second one -- source counting canonicalises archive
  addresses).

Candidates are ranked by how strongly their addresses match the
query and the specification hints, at most 20 are fetched, and at
most 8 pages carrying an extractable dimension are pooled. The
tier's distribution replaces the primary one only when it rests on
more independent sources.

Measured effect (iteration 3, this network): the pooled door-height
distribution went from 1 source at low confidence to 2 independent
sources (the Wikipedia door article and a door retailer's
standard-sizes guide) at medium confidence, median unchanged at
2.032 m. The pooled 355 ml can did not gain a second source: the
survey below records why, and the can test in the suite documents
the shortfall where it asserts.

## The packaged scale command (iteration 15)

Everything above was reachable as an MCP server for an agent, or as
a library a developer imports in a test. The packaged command is
the front door for a user who has just finished a reconstruction:
one command takes the reconstruction output plus a ruler
specification and produces the scale report (and, only when the
verdict is accepted, the scaled PLY). It follows the repository's
own pattern for post-reconstruction tools — a module entry point
registered as its own console script in `pyproject.toml`, the way
`splat2world-validate` is `validate:main` and `splat2world-rulers`
is this module's `main` — with argparse in, a JSON report and a
short human-readable summary out, and exit status 0 accepted /
2 rejected / 1 error, the codes the rulers CLI already uses.

```bash
splat2world-scale rulers.json --out-dir scale-out
```

The output folder receives `scale-report.json` (the full record:
measurements with their diagnostics, every lookup's distribution
and sources, the solve with its leave-one-out table, and the input
file's SHA-256 from before and after the run), `scale-report.txt`
(the short summary), the evidence store the `source_url` route
recorded into, and — only on an accepted verdict — the scaled PLY.
A rejected verdict writes the report and no scaled file. The
original is never modified.

### Input kinds

The specification's `input.kind` names what the corners mean:

- `point_map`: a `.npy` point map (H x W x 3); corners are pixels.
- `ply_points`: a PLY scene measured directly on its vertices with
  the point-cloud polygon footprint; corners are (x, y, z) points.
  With an `auto` section and `sparse_dir` + `frame` named as for
  `mesh_render`, the cloud is instead projected through that
  frame's camera into a point map and the automatic path runs on
  the projection (iteration 29).
- `mesh_render`: a PLY mesh plus the COLMAP sparse model of its run
  (`sparse_dir`) and one `frame` name; a point map is rendered from
  the mesh through that frame's camera and the corners are pixels
  in the rendered map. This is the route for the pipeline's own
  output layout (`output/geometry/high_quality_mesh.ply` plus the
  run's undistorted sparse model). With `shrink_ladder: true` the
  outline is retried shrunk toward its centroid in 0.01 steps when
  a corner sample lands in a mesh hole.

### Ruler specification format

```json
{
  "scene": "lidar desk, 98-frame pipeline run",
  "input": {
    "kind": "mesh_render",
    "path": "/path/to/run/output/geometry/high_quality_mesh.ply",
    "sparse_dir": "/path/to/run/work/scene_undistorted/sparse/0",
    "frame": "frame_000246.jpg",
    "shrink_ladder": true
  },
  "reference_m_per_unit": 0.0114823,
  "rulers": [
    {
      "name": "MacBook Pro 14-inch",
      "object": "MacBook Pro 14-inch (lidar pipeline)",
      "outline": "rectangle",
      "corners": [[460, 990], [402, 412], [789, 301], [894, 942]],
      "measurements": [
        {"dimension": "width", "span": "a", "span_rel_uncertainty": 0.05,
         "lookup": {"source_url": "https://en.wikipedia.org/wiki/MacBook_Pro_(Apple_silicon)",
                    "target_m": 0.3127}},
        {"dimension": "depth", "span": "b", "span_rel_uncertainty": 0.06,
         "lookup": {"source_url": "https://en.wikipedia.org/wiki/MacBook_Pro_(Apple_silicon)",
                    "target_m": 0.2212}}
      ]
    },
    {
      "name": "MacBook Pro 14-inch",
      "object": "MacBook Pro 14-inch (lidar pipeline)",
      "outline": "polygon",
      "corners": [[460, 990], [402, 412], [789, 301], [894, 942]],
      "measurements": [
        {"dimension": "width", "edges": [[0, 1], [2, 3]],
         "span_rel_uncertainty": 0.06,
         "lookup": {"source_url": "https://en.wikipedia.org/wiki/MacBook_Pro_(Apple_silicon)",
                    "target_m": 0.3127}},
        {"dimension": "depth", "edges": [[1, 2], [3, 0]],
         "span_rel_uncertainty": 0.08,
         "lookup": {"source_url": "https://en.wikipedia.org/wiki/MacBook_Pro_(Apple_silicon)",
                    "target_m": 0.2212}}
      ]
    }
  ]
}
```

Per ruler: `name`, an optional `object` (the evidence-store name
for the `source_url` route), `outline` (`rectangle` for a
four-corner point-map outline, `polygon` for any planar outline;
the default is rectangle for four corners, polygon otherwise), the
`corners` in perimeter order, and one entry per dimension in
`measurements`. A rectangle measurement names its span as `"a"`
(first edge) or `"b"` (adjacent edge); a polygon measurement names
`edges`, the outline edges whose spans are averaged. Each
measurement carries a `span_rel_uncertainty` and one lookup route:

- `{"query": ...}` — the pooled web lookup (the `lookup` machinery
  of the CLI route, with its cache; `--offline` and `--refresh` on
  the command apply to this route).
- `{"source_url": ..., "target_m": ...}` — the agent route from
  the MCP workflow, packaged: fetch the named page, extract its
  dimension mentions, record the ones at the stated target value
  as evidence, and build the distribution from that evidence.
  `target_m` is the exact model variant's size, chosen by reading
  the page — the same judgement the agent makes when it records
  evidence by hand. `target_tol` sets the relative selection band
  (0.006 by default). Without `target_m`, every mention of the
  dimension kind is recorded, which yields the mixture
  distribution for a multi-variant page.
- `{"known_size_m": ...}` — a supplied size with `known_sigma_log`
  and `known_source`; no lookup. The documented offline route.

`reference_m_per_unit` is optional and reporting-only: when a
scene carries an independent metric reference, the report states
the solved scale's error against it. The solver never sees it.

**Where the corners come from.** There is no automatic corner
picking. The corners are picked by a person, or by an agent, in a
rendered view of the scene — for `mesh_render`, a render of the
mesh from the named frame (the tests pick them from the rendered
depth and the frame photograph) — and written into the
specification as pixel coordinates in perimeter order. The optional local detector (iteration 16, see Ruler candidates) can propose candidate boxes for a scene, but a box's corners are not the object's corners in perspective, so this picking step remains the honest workflow for the `rulers` form, stated here rather than glossed over. Since iteration 17 the specification can instead carry an `auto` block (frame image plus objects; `point_map` and `mesh_render` inputs only), which runs the detector and the box measurement path with no picked corners at all -- see the iteration 17 section.

### Proof on a real pipeline output

The command was run as installed (`splat2world-scale`) on the
lidar-desk-rulers pipeline output — the 98-frame TSDF mesh of
iteration 6 — with the specification above. It reproduced the
iteration-6 outcome: the same rectangle spans (27.0382 and
20.0408 units) and polygon span means (26.4058 and 21.2009), the
same outline shrink (0.02) and suspect-outline flag, an accepted
verdict at 0.0113113 m per unit (iteration 6: 0.0113323, a
0.19 percent difference, inside the case's spread) with posterior
standard deviation 0.0353 in log space (iteration 6: 0.0355), and
an error of -1.49 percent against the trajectory reference of
0.0114823 m per unit (iteration 6: -1.31 percent). The small
difference comes from the size distributions: the packaged
evidence route's medians are 0.311787 m (width) and 0.221 m
(depth), against the hand-driven MCP flow's 0.312674 m and
0.221117 m. The scaled mesh was written next to the report with
all 300,657 vertices; the original's hash verified unchanged. A
gated test in `tests/test_accidental_rulers_workflow.py` runs the
same command entry point on the same output and asserts this
reproduction.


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

Labels come from three sources: a human, an agent viewing the
scene, or -- since iteration 16 -- an optional local detector.
The detector is GroundingDINO (`IDEA-Research/grounding-dino-base`;
GroundingDINO is released under the Apache License 2.0) run
locally on CPU through Hugging Face Transformers, exposed as
`ruler_detect` on the MCP server and `detect_rulers` in the
library. It returns, per prompt label, the bounding boxes it finds
and the propose-queries output for each detected label, so a
detection flows straight into the lookup workflow above.

The detector stack (PyTorch + Transformers) is heavyweight, so it
lives in a SEPARATE Python environment that this module's core
neither imports nor requires: the environment variable
`ACCIDENTAL_RULERS_DETECT_DIR` names that environment's directory
(it must contain `bin/python`; the model weights cache lives under
its `hf-cache/`). The repository ships `detection_runner.py`,
which that environment's interpreter executes as a subprocess.
`automatic_detection_status()` reports the route as available only
when the environment is configured and a check subprocess has
actually loaded the model there; every test in this repository
passes with the stack absent. Measured environment on the test
machine: Python 3.12.16, torch 2.16.0, transformers 5.27.1,
pillow 13.0.0, numpy 2.5.5, and -- since iteration 20 --
opencv-python-headless 5.1.0.95 (OpenCV 5.1.0), which the
runner's outline mode uses for LSD line segments; the base
weights are a one-time
download of about 0.9 GB from the Hugging Face hub, cached
locally, and inference runs entirely on this machine (CPU,
about 1.05 s per prompt per frame; all six evaluation prompts
together about 6.5 s per frame; model load from the local cache
about 1.1 s).

Measured evaluation (iteration 16), on frames 250, 120 and 420 of
the real capture the other proofs use, prompts "laptop" and
"keyboard" (the scene's known rulers) plus the distractors
"book", "mug", "phone" and "can", threshold 0.25, scored against
the bounding boxes of the hand-picked outlines in the real-scene
tests:

| Frame | Prompt | Best box score | IoU | Corner error |
| --- | --- | --- | --- | --- |
| 250 | laptop | 0.269 | 0.935 | 14.0 px |
| 250 | keyboard | 0.268 | 0.926 | 34.6 px |
| 120 | laptop | 0.265 | 0.809 | 55.8 px |
| 120 | keyboard | 0.294 | 0.873 | 46.3 px |
| 420 | keyboard | 0.320 | 0.923 | 32.1 px |

Frame 420 has no hand-picked laptop outline (the laptop base was
never picked for that frame), so its laptop box is not scored;
the box returned for "laptop" there coincides with the keyboard
region. Distractors mostly return nothing: frames 250 and 120
return no book, mug, phone or can boxes at all; frame 420 returns
one "book" box (0.257, on the desk at the left) and two "mug"
boxes, one of them the keyboard region. Two honest caveats.
First, scores are low in absolute terms (0.25 to 0.32 at the
operating threshold), and the top-scoring box is not always the
right object: for "laptop" on frames 250 and 120 the top box
(0.287 / 0.311) sits on the keyboard region, and the box matching
the picked laptop outline is the second one -- consumers must
treat every returned box as a candidate, not take the first.
Second, a box is an approximate starting outline only: its
corners are not the object's corners in perspective, so corners
are still picked on the object itself before the footprint tools
measure. Detection proposes; it never measures, and it never
asserts a size. (Iteration 17 adds the alternative to picking
corners by hand: an automatic path that measures in each box's
own principal-axis frame and arbitrates between candidate
boxes -- see the iteration 17 section at the end of this
document. The picked-corner workflow above remains the
reference path, and the one the keyboard still needs.)

The smaller `grounding-dino-tiny` model was measured first and
rejected on evidence: at the same 0.25 threshold it returns no
boxes at all on frames 250 and 120 and one whole-image box on
frame 420 (IoU 0.33); at a 0.05 threshold the true boxes exist
(best IoU about 0.90) but score 0.15 to 0.25, ranked among dozens
of whole-image and partial boxes, so no fixed threshold separates
them. OWLv2 and YOLO-World were not tried: the first route met
the stated bar (IoU at least 0.7 for both rulers on at least two
of three frames) at the base model size. The repository's own
detector, WildDet3D / WildTrack3D (see `wildtrack3d_adapter.py`),
remains unwired: it needs its own weights and a GPU environment.

Iteration 3 re-checked automatic detection beyond the repository's
own detector, in every Python environment then present on the test
machine, looking for twelve modules (torch, transformers,
ultralytics, groundingdino, owlvit, open_clip, segment_anything,
sam2, mmdet, detectron2, cv2 and PIL): none of the
detection-capable ones was installed anywhere. That check answered
"is one installed"; iteration 16 answered the separate question
"can one run here" by installing one, in its own environment, and
measuring it as above.

## Limits

- One global scale per scene. The module cannot fix geometry that is
  wrong by different amounts in different places.
- Footprint spans (rectangle and polygon) assume a planar ruler
  whose outline corners can be supplied, and a point map or cloud
  whose samples of the ruler's surface are clean -- and, for a
  hollow object such as a glass-front cabinet, an outline that
  bounds a solid part of the surface, since an outline around the
  whole front fits its plane from whatever surfaces fill it. Every
  footprint measurement now carries an automatic diagnostic for
  exactly this case (see the iteration-6 section at the end): a
  `suspect_outline` warning fires when the plane fit looks like a
  mixture of surfaces rather than one solid face. A
  neighbouring surface coplanar with the ruler inside the
  expanded outline would inflate the footprint; the outline is
  the only guard, so corners should hug the object. Single-span
  chords remain the fallback for non-planar rulers, with the
  accuracy the iteration-3 example shows.
- Ruler measurement input is supplied, or computed from two endpoints
  on a point/depth map. **Detection is boxes only, and optional.** The local detector (see Ruler candidates) proposes candidate boxes and labels; it does not segment, and its box corners are not measurement corners. Since iteration 20 the detector environment also finds an object's outline from its colour-image edge lines (see the iteration 20 section), which the automatic path uses as a fallback for objects the box route cannot serve; full segmentation of rulers in images is not implemented, and without the detector environment the candidate step is the manual-prompt path described there.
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
- Iteration 3 route survey for a second can source (all probed
  live from this network): Bing's index answers essentially only
  the query's first token; Bing HTML results are localised junk;
  Google returns no extractable result links; Brave 429; Ecosia,
  Entireweb, InfoSpace and MetaCrawler 403; Yahoo 500; DuckDuckGo
  HTML and Lite time out; public SearXNG instances refuse, throttle
  or answer 418; Dogpile, 4get, Swisscows and dimensions.com return
  script shells; Ask 404; Lycos' DNS is dead; Yep 403; Presearch
  530; Baidu answers but returns B2B marketplace listings; Common
  Crawl's index cannot do general discovery (it is keyed by host).
  Marginalia genuinely works when unthrottled and surfaced real
  door reference pages, but its index returned only forum and
  question-and-answer noise for can queries. The can
  dimension-reference sites found in iteration 2 fetch directly
  with HTTP 200 but are not discoverable from this network by any
  working general route found, and hardcoding their addresses is
  not a discovery mechanism. The one industry can-dimension page
  linked from Wikipedia's drink-can article is gone (HTTP 404);
  its archived copy states can sizes as unitless pairs with the
  unit only in the table header, and the extractor will not guess
  header units -- that class of loose extraction is what produced
  iteration 1's lid-diameter defect.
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

Iteration 3 adds: a unit test for the leave-one-out report; a
live assertion that the pooled door distribution rests on at least
two independent sources at medium confidence or better; and a
real-scene end-to-end test (below) that runs only when its capture
is present on the machine.

Iteration 4 adds: synthetic rectangle tests (a raycast tilted
rectangle whose boundary pixels are blended toward the
background, where the footprint spans must recover the true
size within 4 percent while the corner chords err by more
than twice as much); an MCP round-trip for
`ruler_measure_rectangle`; and two refined real-scene tests
(frames 250 and 120, below) asserting the solved scale within
2 and 2.5 percent of the capture's reference.

Iteration 6 adds: synthetic and real assertions for the hollow /
wrong-plane outline diagnostic (next section) -- a synthetic
hollow-front fixture (frame band on the front plane, interior
recessed behind it) must be flagged suspect, the clean synthetic
rectangle, octagon and point-cloud cases must stay clear, the
cooler pipeline scene's whole-front and grille-band outlines must
be flagged while its solid frame post stays clear, and the laptop
deck on both real-capture frames must stay clear.

Iteration 6 also adds: a gated end-to-end test on the pipeline's
own reconstruction of the real LiDAR capture (final section) --
it runs only when both the capture and the pipeline run's outputs
are present on the machine, renders a point map of the run's TSDF
mesh from its own COLMAP camera, measures the laptop with the
rectangle and polygon footprint tools, looks its size up live,
solves, and checks the scale against a trajectory-derived
reference from the capture's poses.

Iteration 7 adds: a second gated case in the same file for the
full-frame, full-iteration reconstruction of the same capture
(iteration 7 sections below), asserting the measured outcome of
the stronger run -- acceptance on the two width rulers with both
depth rulers rejected as outliers, at the same 10 percent
tolerance -- rather than an improvement that did not happen.

Iteration 8 adds: synthetic warp tests (a saddle-warped
rectangle must be flagged and recovered, a clean rectangle and a
randomly noised one must not be flagged, and forcing the
warp-aware mode on an unwarped map must not move its spans); an
MCP round-trip asserting the warp fields through the server;
warp assertions in the real-scene frame-250 case (clear, planar)
and the 98-frame pipeline case (lumpy, not coherent, planar);
a planar pin (warp_aware=False) in the full-run pipeline case,
whose recorded outcome is the planar baseline; and a third gated
pipeline case measuring the full-run mesh in the default auto
mode, asserting the warp-aware outcome described in the final
section.

Iteration 9 adds: unit tests for the edge-line span estimator
-- reported alongside the trimmed extents in planar mode,
default (and overridable) in warp-aware mode, declining
cleanly (reported spans fall back to the trimmed extents)
when an edge's fitted line fails its sanity guard, and
recovering a known rectangle's extents from an outline whose
corners are displaced well inboard -- and estimator
assertions in the full-run warp-aware pipeline case, whose
accepted scale moves from +9.6 percent (trimmed extents) to
-3.0 percent (edge-line spans) against the trajectory
reference.

## Example run: a real scene (iteration 3)

Scene: frame 250 of a real LiDAR capture held outside the
repository (an Apple ARKit sceneDepth capture in the format
documented in `LiDAR-capture-format-phase1.md`; the capture name is
`lidar-captures/lidar-1796415700` in the local data store). The
frame shows a desk with a laptop whose model name is legible on its
screen bezel: a 14-inch MacBook Pro. The capture's depth is metric,
so it provides an independent scale reference the solver never
sees.

- Point map: built from the frame's depth with a 5 x 5
  neighbourhood-median filter (single depth pixels at object edges
  are noisy), then divided by its bounding-box diagonal,
  1.4036 m -- that constant is the true scale in metres per
  relative unit, by construction.
- Rulers: the laptop's width and depth, each measured on two edges
  with `ruler_measure_span` (endpoints picked by an agent viewing
  the frame, recorded in the test). LiDAR spans: width 0.3000 m
  (hinge edge) and 0.3193 m (front edge); depth 0.1984 m and
  0.2045 m.
- Sizes, looked up live through the MCP tools from the Wikipedia
  MacBook Pro (Apple silicon) article, which states the 14-inch
  body as 12.31 in (313 mm) wide by 8.71 in (221 mm) deep:
  width distribution median 0.3127 m, depth 0.2211 m.
- Solve: accepted. Scale 1.4651 m per unit against the reference
  1.4036 -- an error of +4.4 percent, inside the module's own
  5 percent acceptance gate but not exact, and reported as such.
  Posterior standard deviation 0.029 in log space. The
  leave-one-out report shows the front-width ruler as the most
  influential (removing it moves the scale +2.5 percent) and the
  two depth rulers pulling the scale up (removing either moves it
  about -1.5 percent): the depth-direction endpoints sit slightly
  inboard of the laptop's true edges on a 256 x 192 depth map,
  which shortens the depth spans and inflates their scale votes
  (1.565 and 1.518 against the width votes 1.463 and 1.374). The
  disagreement is visible in the report, which is the point of
  carrying it.
- Output: the relative point map written as a PLY and scaled with
  `scale_ply`; the original file's hash is asserted unchanged.

For context, the MAGE paper's own interactive demo reports the
same order of error on its KITTI street scene: solved depth 62.6 m
against 59.6 m ground truth (+5.2 percent) from 5 rulers, including
a road-marking length (listed at 3.00 m) and a car length (found
4.15 m; measured span corresponding to 4.27 m). Road marking and
car are covered by the proposal hints in this module.  Their pooled
live lookups were tried in iteration 3 and are deliberately not
asserted in the suite: the sources the pooled route can reach from
this network do not support the demo values ("road marking length"
pooled to 1.0 m from a driving-tests page about centre lines, not
the 3.00 m marking; "car length" pooled to a contaminated 0.66 m
from the general car article, and "standard car dimensions" to a
vintage model that happens to be named Standard).  The hints stand
for the agentic route, where an agent reads the pages it finds;
the pooled route asserts only what its sources support. The demo sets behind the paper's page are
156 images for the agent (KITTI 71, DIODE 28, ETH3D 25, remainder
other sets) and 196 for the distilled model (KITTI 49, DIODE 20,
ETH3D 28).


## Endpoint refinement: rectangle footprint spans (iteration 4)

Iteration 3 named the dominant error on the real scene: the depth
endpoints sit inboard of the true edges on the 256 x 192 depth map.
Iteration 4 measured exactly where the error lives, on frame 250:

- The laptop deck's interior is planar to 0.9 mm (residual standard
  deviation of a plane fit over the quad interior). The corner
  points are not: in the fitted plane's coordinates, every corner
  is displaced inward along the depth axis by 5 to 20 mm, and the
  front-right corner is also displaced 18 mm outward along the
  width axis. A boundary pixel's depth mixes the deck with the
  surface behind it; the unprojected point slides along its ray,
  which on this geometry is mostly the depth direction. No depth
  source change helps: raw sceneDepth, median-filtered sceneDepth,
  and ARKit's smoothed depth (raw and filtered) all give the same
  spans within 0.3 percentage points -- the bias is in the corner
  positions, not the filtering.
- Walking a single edge outward to find its exit (edge-line
  deviation plus discontinuity, with sub-pixel interpolation of
  the exit) was implemented, measured, and **rejected**. At a
  deviation tolerance of 3 percent of the span it changed the four
  frame-250 spans from (-4.0, +2.2, -10.3, -7.6) percent to
  (-3.5, -4.6, -4.2, -33.7) percent: the front width chord got
  worse (its samples are not collinear with the chord), the left
  depth chord collapsed (its samples run over the laptop stand,
  not the deck), and the right depth chord's improvement swung
  with the tolerance (+0.2 percent at 5 percent tolerance,
  -6.8 percent at 2 percent) because beyond the hinge the screen
  recedes gradually -- there is no discontinuity to find. A
  per-span band footprint (plane fit seeded along one edge,
  extent over a band around it) was also measured and rejected:
  the open band admits coplanar neighbouring surfaces along the
  axis and inflated spans by +30 to +59 percent.

What ships instead is `rectangle_spans_from_point_map` (library)
and `ruler_measure_rectangle` (MCP tool): given a rectangular
planar ruler's four corners in perimeter order, fit its surface
plane from the quad interior, take every point inside the
(expanded) quad outline that lies on that plane, and measure the
extents of those points along the two in-plane edge axes.
Boundary pixels displaced off the plane are excluded by
construction, and the extent is carried by hundreds of clean
interior points reaching the object's last clean row on each
side. Defaults (outline expansion 0.12, plane tolerance 2.5
percent of the mean raw span, extent trim 0.1 percent) sit in the
middle of the measured parameter plateau: across tolerance
2--3 percent and trim 0--0.2 percent both spans stayed within
about +/-2 percent of the true sizes on frame 250.

Measured results, same capture, live lookups as in iteration 3:

| Frame | Method | Width (true 0.3126 m) | Depth (true 0.2212 m) | Solved scale vs reference |
| --- | --- | --- | --- | --- |
| 250 | corner chords (iteration 3) | 0.3000 / 0.3193 m | 0.1984 / 0.2045 m | 1.4651 vs 1.4036 (**+4.38%**) |
| 250 | rectangle footprint | 0.3126 m (-0.0%) | 0.2214 m (+0.1%) | 1.4034 vs 1.4036 (**-0.02%**) |
| 120 | corner chords | mean 0.3351 m (+7.2%) | mean 0.2149 m (-2.9%) | 1.4301 vs 1.3750 (**+4.01%**) |
| 120 | rectangle footprint | 0.3193 m (+2.2%) | 0.2171 m (-1.9%) | 1.3735 vs 1.3750 (**-0.11%**) |

Frame 120 is a second viewpoint of the same capture, corners
picked independently; its raw solve also shows the solver's
outlier rejection discarding the hinge-width ruler. The refined
leave-one-out tables are tight: frame 250's two footprint rulers
move the scale by -0.05 and +0.05 percent when removed; frame
120's by +2.01 and -1.97 percent. The only other candidate ruler
in the capture, an external keyboard visible in both frames, was
checked and not used: several near-identical 96-percent boards
with the same layout differ in depth by more than a centimetre,
so its model -- and therefore its size -- cannot be identified
from the frames with the confidence a ruler requires. No other
capture exists in the local capture store, so no second-capture
proof is claimed.

## Polygon footprint spans and a pipeline-PLY proof (iteration 5)

Iteration 5 generalises the footprint measurement in two directions
and then proves the module end to end on a scene produced by this
repository's own reconstruction pipeline.

**Planar polygons on point maps** (`polygon_spans_from_point_map`,
MCP tool `ruler_measure_polygon`): the outline is any polygon in
perimeter order, not just a rectangle -- books, paper sheets, signs,
tiles with cut corners, L-shaped panels. The plane fit samples the
outline interior eroded by a tenth of the smaller bounding-box side;
the inside test is an even-odd ray-casting point-in-polygon test,
which stays correct for concave outlines (the rectangle path's
half-plane test is only valid for convex quads; an L-shape's notch
is the case it gets wrong). A span is reported per outline edge:
the trimmed extent of the on-plane points along that edge's
in-plane axis, i.e. the object's extent in the edge's direction.
One subtlety found by test: the in-plane inside test is skipped
for the point-map route, because its outline is built from sampled
corner points that silhouette blending can pull inward (on the
synthetic octagon it clipped the height extent by 14 percent); the
pixel-space region selection, which works in the exact coordinates
the corners were supplied in, is the reliable filter there. On
synthetic maps (tilted plane, parallel background, silhouette
blending) the octagon's width and height extents recover within
4 percent while the corner chord across the same axis errs by
22 percent, and an L-shape's two arm extents recover within
4 percent.

**Point clouds** (`polygon_spans_from_points`, MCP tool
`ruler_measure_polygon_ply`, plus `load_ply_points` for ascii and
binary PLY vertex positions): the same footprint measurement
directly on an unstructured cloud, with the outline supplied as
3D points near the ruler's corners and the plane fitted from cloud
points near the outline (corners and edge segments). On a synthetic
cloud with 8 mm corner-pick error, background points and
boundary-blended points, the octagon extents recover within
3 percent and beat the corner-extent estimate from the picked
corners alone.

**Pipeline-PLY proof** (`tests/test_accidental_rulers_pipeline_ply.py`):
the scene is a single-door glass-front merchandiser cooler
reconstructed by the pipeline itself (DVLT-refined poses, FasterGS
training, TSDF mesh fusion) from an 80-frame orbit that was
generated from one product photograph. The test renders a depth
map of the run's TSDF mesh from the run's COLMAP front camera,
back-projects it to a point map, and measures the cabinet front
with the polygon tool. Because the cabinet is hollow behind glass,
each span is measured on a solid front-plane part that fills its
own outline: the width (0.3464 units) on the bottom grille band,
the height (0.8946 units) on the right frame post; a whole-front
outline instead fits its "plane" from the interior surfaces and is
not used. The live lookup (the manufacturer's manual dimension
table, fetched through the MCP tools; one mirror refuses the
fetcher with HTTP 403 and the other serves it) lists four models;
the measured spans identify the smallest, 575 x 1645 mm, because
its width- and height-implied scales disagree least (1.660 versus
1.839, 0.102 in log space; the runner-up model disagrees by
0.140). The solver **rejects** the scale: posterior uncertainty
0.051 in log space against the 0.050 acceptance gate, with
leave-one-out scales of 1.660 and 1.839. The rejection is the
honest result -- the generated orbit distorted the cabinet's
proportions by roughly a tenth vertically -- and no scaled PLY is
written, per the module's rule that a rejected scale is withheld.
No independent metric reference exists for this scene. What the
proof establishes is narrower and still the point: the module now
runs end to end on a real pipeline output -- PLY in, spans
measured, size looked up live, model identified, gated verdict
out -- and its gate catches a distorted reconstruction instead of
certifying it.

## Hollow / wrong-plane outline diagnostic (iteration 6)

Iteration 5 worked around the hollow-ruler trap by hand: on the
cooler pipeline scene it measured each span on a solid part
outline, because a whole-front outline fits its "plane" from the
interior surfaces behind the glass. Iteration 6 makes that check
automatic. Every footprint measurement (rectangle, polygon on a
point map, polygon on a point cloud) now also returns:

- `plane_residual_rel` -- the plane fit's residual standard
  deviation divided by the mean measured span;
- `fit_on_plane_fraction` -- the fraction of the plane-fit
  samples lying within the footprint tolerance of the fitted
  plane;
- `suspect_outline` and `suspect_reason` -- the warning itself.

The threshold was tuned on measured cases, not by intuition.
Solid faces: the laptop deck on the two real-capture frames
measures a residual ratio of 0.003, and the cooler's solid frame
post 0.011, with on-plane fractions of 0.86 and up. Mixed-surface
fits: the cooler's whole-front outline measures 0.115 with an
on-plane fraction of 0.088, and its vented grille band 0.094 with
0.092 -- the grille's fit samples are mostly the interior behind
the slats, so the warning is honest there too; its width span is
still carried by the band's frame, and the warning is about the
fit, not a claim that every span from a flagged outline is wrong.
The threshold sits at 0.04: more than 3x above every measured
solid face, more than 2x below every measured mixed-surface fit.
A second condition (on-plane fraction under 0.25 together with a
residual ratio above half the threshold) guards the case where
trimming hides the spread. The warning never changes the spans;
it tells the caller to measure a solid part outline, or pick a
different ruler.

## Pipeline reconstruction of a LiDAR capture (iteration 6, target 1)

The remaining unproven link after iteration 5 was a scene the
pipeline built from a capture that also carries its own metric
reference. The real LiDAR capture of iterations 3 and 4 is that
scene: 98 of its frames (every 5th frame, 1-486; the laptop is in
view throughout) were run through the orchestrator as-is -- pose
source COLMAP, exhaustive matcher, 7,000 training iterations, the
standard binary paths of the earlier full runs. The run finished
with exit code 0 in 709 seconds: COLMAP registered all 98 images
(25,078 sparse points), training produced 716,065 Gaussians, and
the TSDF stage produced a mesh of 300,657 vertices and 531,868
faces. The capture's camera motion is mostly rotation
(translation span about 0.144 x 0.013 x 0.042 m over the full
capture), the weak-baseline case for COLMAP: registration held,
but the fused surfaces are measurably lumpier than the LiDAR
maps, and the numbers below say by how much.

The gated test (`tests/test_accidental_rulers_lidar_pipeline.py`,
skips unless the capture and the run outputs are both present)
renders a point map of the run's TSDF mesh PLY from the run's
undistorted COLMAP camera for frame 246 and measures the
14-inch MacBook Pro with both footprint tools:

- The mesh render has holes along the laptop's far edge (the
  hinge-top corner's 5 x 5 patch is entirely invalid), so the
  recorded outline is shrunk toward its centroid by the smallest
  step of a fixed ladder (0, 0.01, ..., 0.10) that makes the
  rectangle tool's corner samples valid: 0.02 for this data.
- Rectangle spans: width 27.038 units, depth 20.041 units.
  Polygon spans: width edges 26.562 / 26.249, depth edges
  21.873 / 20.529. The four implied scales span 0.01043 to
  0.01184 -- the depth edges of the lumpy fused deck are the
  weak side, as on the LiDAR chords of iteration 3.
- The iteration-6 diagnostic flags this outline: plane residual
  ratio 0.058, against 0.003 for the same laptop on the LiDAR
  map. The warning is asserted in the test; the spans carry
  uncertainties (5-8 percent) that reflect it.
- Live lookup through the MCP tools (the MacBook Pro (Apple
  silicon) article): width median 0.312674 m from the page's
  0.3109 / 0.31267 / 0.313 values, depth median 0.221117 m.
- Solve: accepted, scale 0.011332 metres per unit, posterior
  standard deviation 0.0355 in log space, no rulers rejected;
  leave-one-out changes run from -1.63 to +1.41 percent.
- Reference (never shown to the solver): the median ratio of
  pairwise camera-centre distances between the run's COLMAP
  model and the capture's ARKit poses over the same 98 frames,
  0.011482 metres per unit; a trimmed similarity alignment of
  the same centres gives 0.011651, a 1.5 percent cross-check
  spread. Solved error against the median reference: -1.31
  percent, inside the test's stated 10 percent tolerance for
  this reconstruction.

The scaled mesh is written by `scale_ply` next to the test's
temporary outputs; the original PLY's hash is checked unchanged.
For contrast, the same laptop rendered from the run's Gaussian
splat PLY instead of the mesh gave footprint spans with a
width/depth ratio of 1.05 against the true 1.41 -- the splat's
expected-depth surface at the desk is not measurable for this
scene, and the mesh is the pipeline output this proof uses.
Iteration 7 below closes that splat question with the remaining
principled render routes.

## Stronger reconstruction of the same capture (iteration 7, target 1)

Iteration 6's open question was whether a stronger reconstruction
of the same capture would tighten the pipeline claim: its four
implied scales spread over +-7 percent, which is what set the
10 percent test tolerance. The same capture was therefore run
through the orchestrator as-is a second time, with the full frame
set (all 490 frames) and the documented full-run training count
(30,000 iterations), outputs in a sibling run directory; the
98-frame outputs were not touched. The run finished with exit
code 0 in 27,077 seconds. COLMAP registered all 490 images; the
mapper took 25,218 of those seconds (against 471 for 98 frames),
training produced 779,108 Gaussians, and the TSDF stage produced
a mesh of 918,143 vertices and 1,616,236 faces (against 300,657 /
531,868). The gated test gained a second case
(`test_pipeline_lidar_capture_macbook_scale_full_run`, same file)
repeating the iteration-6 protocol exactly -- same frame, same
ruler, same live lookup route, same reference method. Side by
side:

| | 98 frames, 7,000 iterations | 490 frames, 30,000 iterations |
| --- | --- | --- |
| Run time | 709 s (mapper 471 s) | 27,077 s (mapper 25,218 s) |
| TSDF mesh | 300,657 vertices / 531,868 faces | 918,143 vertices / 1,616,236 faces |
| Outline shrink needed | 0.02 (hinge corner patch fully invalid) | 0.00 (corner patches over 90 percent valid) |
| Rectangle spans (width / depth) | 27.038 / 20.041 units | 27.777 / 26.519 units |
| Polygon spans | 26.562, 21.873, 26.249, 20.529 | 27.668, 28.416, 24.102, 25.880 |
| Plane residual ratio | 0.058 (suspect) | 0.060 (suspect) |
| Four implied scales | 0.01043 to 0.01184 (+-7 percent) | 0.00815 to 0.01208 (+-20 percent) |
| Solve | accepted, all four rulers used, posterior standard deviation 0.0355 | accepted, both depth rulers rejected as outliers (+4.73 / +4.16 sigma), posterior 0.0455 |
| Solved scale | 0.011332 m/unit | 0.011579 m/unit |
| Trajectory reference | 0.011482 m/unit (cross-check spread 1.5 percent) | 0.011639 m/unit (cross-check spread about 4 percent) |
| Error against reference | -1.31 percent | -0.52 percent |

The stronger mesh is the less measurable one. Its outline is
complete (no shrink needed) and its residual ratio is unchanged,
but the deck is coherently twisted where the 98-frame deck is
merely lumpy: signed distances to the fitted plane, sampled on a
grid over the outline, run from -3.5 to +2.3 units across the
depth axis with the gradient flipping sign along the width -- a
saddle the robust plane fit cannot absorb. The footprint
therefore over-measures both depth spans by about a third
(implied scales 0.00834 / 0.00815 against the width rulers'
0.01126 / 0.01208), and the accepted scale rests on the two
width rulers alone, which the solver's outlier rejection
isolates on its own. The reference's own cross-check spread also
widened (trimmed similarity alignment 0.01208 against the
median's 0.01164), so the resolvable floor is worse, not better.

Conclusion: the test tolerance stays at 10 percent, and the new
case pins the outcome above -- acceptance on the two width
rulers, both depth rulers rejected by name -- so a reconstruction
that untwists the deck visibly changes the test. For this
capture, reconstruction effort is not the limiting factor: five
times the frames and four times the iterations bought a denser
mesh, a complete outline, and a weaker claim. The extra frames
deepened the mapper's weak-baseline drift instead of averaging
it away, which is consistent with the capture's mostly-rotational
camera motion noted in iteration 6.

## Is the Gaussian splat itself measurable? (iteration 7, target 2 -- closed)

Iteration 6 recorded that rendering the run's Gaussian splat PLY
with the renderer's expected (mean) depth gives footprint spans
whose width/depth ratio is 1.05 against the true 1.41: the
expected-depth surface at the desk is not the physical surface.
Iteration 7 tried the remaining principled depth statistics on
the same splat (the 98-frame run's), rendered from the same
frame-246 camera, measuring the same outline with the same
footprint tools each time:

| Depth route | Rectangle ratio | Polygon ratio | Implied scales (width / depth) |
| --- | --- | --- | --- |
| Expected (mean) depth | 1.047 | 1.006 | 0.01048 / 0.00776 |
| Median along the ray (alpha-sliced) | 1.015 | 0.973 | 0.01036 / 0.00744 |
| Opacity-threshold first hit (alpha 0.5) | 1.023 | 0.783 | 0.01008 / 0.00729 |

(True ratio 1.4140; trajectory reference 0.011482 metres per
unit; the TSDF mesh's spans on the same outline are 27.038 /
20.041 units.)

Two routes were ruled out before rendering. A true median-depth
mode exists in the renderer's two-dimensional Gaussian variant
only, a different Gaussian model this splat was not trained as,
so the median above is computed by slicing the standard
three-dimensional render: 48 far-plane steps, taking each
pixel's depth where its accumulated alpha reaches half its
final value. The first-hit route takes the depth where
accumulated alpha first reaches 0.5 outright -- the same
threshold the pipeline's own TSDF stage uses when it renders
expected depth for fusion, which is also why there is no third
route to try: the pipeline's only splat-to-surface step is that
TSDF fusion, and its output is the mesh measured above.

Every statistic fails the same way. The width implied scales sit
6 to 12 percent below the reference while the depth implied
scales sit 32 to 36 percent below it: the splat's geometry is
elongated along the viewing rays (its depth spans read 28 to 30
units where the mesh reads 20 to 22), so reweighting the same
ray distribution -- mean, median, or first hit -- cannot recover
the physical surface. The elongation is the weak-baseline
reconstruction's own depth uncertainty baked into the Gaussians,
not a rendering artifact.

**Closed: the splat PLY is not a measurable surface with these
render modes.** The TSDF mesh remains the pipeline output this
module measures, and no splat measurement path is offered.


## Warp-aware footprint spans (iteration 8)

Iteration 7 left a measured distinction the module could not
act on: the plane-residual diagnostic flags the lumpy 98-frame
deck and the twisted full-run deck identically (residual ratio
0.058 and 0.060), but only the full-run deck is *coherently*
warped -- a saddle -- and only it breaks the planar footprint
(its depth spans over-measure by about a third, and its solve
accepted only by rejecting both depth rulers). Iteration 8
adds the distinction to the measurement itself.

Every footprint measurement now also fits a quadratic surface
(plane plus u-squared, u v, v-squared terms in the fitted
plane's own coordinates) to the plane-fit samples, robustly
trimmed on both the plane and the quadratic residuals, and
reports `warp_rel` (the fitted warp's peak-to-peak deviation
across the outline, relative to the mean span) and
`warp_residual_reduction` (the fraction of the plane residual
the quadratic terms explain). Measured on the laptop deck in
the three real cases:

| case | warp_rel | reduction | reading |
| --- | --- | --- | --- |
| LiDAR point map | 0.009 | 0.04 | planar (true to under a millimetre) |
| 98-frame mesh | 0.174 | 0.21 | lumpy, not coherent |
| full-run mesh | 0.113 | 0.38 | coherent saddle warp |

`suspect_warp` requires both numbers past their thresholds
(0.04 and 0.30): amplitude alone would fire on the lumpy
98-frame deck, whose large deviations a quadratic cannot
explain, and reduction alone would fire on a smooth but
negligible bow. Random noise is likewise not warp: on a
synthetic rectangle with per-point noise added, the reduction
stays near zero and the flag stays clear.

The measurement tools take a `warp_aware` option (library
parameter on all three footprint functions): `None`, the
default, activates the warp-aware mode exactly when
`suspect_warp` fires; `True` forces it; `False` pins the
planar measurement. Auto is the default because the guard
cases provably do not move under it -- the LiDAR deck's auto
spans are the planar ones to the last digit, and the 98-frame
deck's reduction (0.21) keeps it planar -- while the warped
case activates itself. The warp-aware mode changes three
things: selection keeps the points within tolerance of the
fitted quadratic *surface* instead of the plane (a warped
face is selected whole, not as the band where it crosses the
plane); spans are extents of the selected points flattened
onto the plane, i.e. the warp is removed as a normal
displacement field; and the extents are gated to the outline
in plane coordinates, expanded by 0.25 -- the planar point-map
routes select in pixel space and never gate in plane
coordinates, which on the full-run mesh admits near-plane
neighbouring surfaces (desk, mat, surfaces seen through mesh
holes) whose projections land far outside the outline: over
half of its planar-selected points project outside the
expanded outline box, and they, not the deck, set the depth
extent. The planar spans are always computed and, when the
warp-aware spans replace them, kept under `spans_planar`;
`warp_mode` records which was reported.

On a synthetic saddle-warped rectangle with a through-hole
patch (the real failure in miniature), the planar depth span
errs +21.4 percent; the warp-aware span errs -3.4 percent
(width -2.4 percent). On the real full-run mesh:

| full-run laptop | planar | warp-aware |
| --- | --- | --- |
| rectangle spans (units) | 27.78 / 26.52 | 25.46 / 16.88 |
| polygon spans (units) | 27.67 / 28.42 / 24.10 / 25.88 | 25.31 / 16.18 / 24.20 / 16.40 |
| implied scales | 0.0082-0.0121 (about +-20 percent) | 0.0123-0.0136 (about +-5 percent) |
| solve | accepted at 0.011579 (-0.52 percent) only by rejecting both depth rulers | accepted at 0.01275 (+9.6 percent) with all four rulers retained |

The honest trade is in the last row: the warp-aware solve is
far more consistent (no rejections, posterior standard
deviation 0.0325 in log space) but its point estimate is less
accurate than the planar width-only solve, because the
outline gate clips both spans against an outline whose corner
samples sit inboard of the true edges -- a consistent bias of
about +9.6 percent against the trajectory reference, inside
the 10 percent tolerance the pipeline cases assert, where the
planar mode's inconsistent spans happened to leave two
accurate rulers standing after rejection. Both outcomes are
kept as separate gated cases; neither replaces the other.
What the warp-aware mode buys is a measurement whose rulers
agree with each other on a warped reconstruction, and a
diagnostic that says *why* a deck like this one should not be
read as planar.

## Edge-line span estimation (iteration 9)

Iteration 8 named its own bias: the warp-aware spans are
trimmed projection extents of the points that survive an
in-plane outline gate, and on the full-run mesh the gate
clips both spans against an outline whose corner samples sit
inboard of the true edges -- a consistent +9.6 percent bias
in the accepted scale. Iteration 9 adds a second estimator
whose extents do not come from the gate's surviving extremes
at all: each edge's position is fitted as a line, and the
spans are extents over the intersections of adjacent fitted
lines, so the picked corners stop being inputs to the extent.

Formulation. For each outline edge, the selected points in a
slab around the edge (along-edge coordinate within a small
margin of the edge's own segment) are binned along the edge;
the band is the slab's top quartile of signed distances
toward the edge. Each bin contributes one edge estimate: the
midpoint between its outermost point and its second-outermost
(the midpoint corrects the one-sided bias of a maximum over
discrete samples). A first fit is a symmetric (total least
squares) line through the bin estimates, MAD-trimmed; two
envelope rounds then refit on the bins whose estimates sit in
the top part of the residual range, because gate-truncated
bins sit *below* the true line and drag a symmetric fit
inside with them. The estimate declines -- all-or-nothing,
never a partial set of spans -- when an edge has too few
usable bins, when a fitted line's slope against its outline
direction exceeds 0.5 (the fit is tracking something else),
or when adjacent fitted lines are near-parallel. Corners are
the fitted lines' intersections; a span is the fitted
corners' extent along the span axis the route already uses
(the fitted plane's basis axes for the rectangle route, the
outline edge directions for the polygon route -- the same
definitions the trimmed extents use, so the two estimators
are comparable field by field). In warp-aware mode the fit
runs on a second, wider-gated copy of the surface-selected
points (outline expanded by 0.5 instead of 0.25): the
envelope rounds can absorb only bounded truncation, so the
fit is given more of the band to work with; the trimmed
extents keep the 0.25 gate. The estimator's assumptions,
stated plainly: the true edge is straight in the measurement
coordinates; some bins along each edge are untruncated; and
points beyond the true edge are rare. The second and third
assumptions both fail in measured cases below, and the
estimator's behaviour there is part of the record.

Why the gate is only half the story. Sweeping the warp gate
on the full-run mesh (trimmed extents throughout): at gate
0.25 the implied-scale centre is +10.8 percent against the
trajectory reference; at 0.5 it is +3.5 percent; at 0.8 it is
-3.3 percent, as foreign points take over. The depth span
crosses its reference-implied value (about 19.0 units) near
gate 0.5. The width span, about 25.4 units, barely moves at
any gate width -- its shortfall is not gate-caused; it is a
property of flattening this twisted deck's points onto the
fitted plane, and neither estimator removes it. The
edge-line result below should be read with that split in
mind: the depth recovery is the gate fix working; the width
carries a remaining, separately-caused bias.

The comparison (percent errors are span errors against the
known size unless a case is stated in implied scales; in
planar cases the trimmed spans are the reported ones and the
edge-line spans ride alongside):

| case | trimmed extents | edge-line |
| --- | --- | --- |
| synthetic clean rectangle | -0.1 / +0.6 | +1.3 / +1.9 |
| synthetic contaminated rectangle | -2.3 / -3.1 | -1.2 / -2.1 |
| synthetic saddle, warp-aware | -2.4 / -3.4 | -2.0 / -2.5 |
| LiDAR frame 250 (planar) | -0.04 / +0.07 | +1.0 / +1.1 |
| LiDAR frame 120 (planar) | +2.1 / -1.9 | +9.8 / +8.3 |
| 98-frame mesh (planar), implied centre / spread | -2.4 percent / 1.14 | -8.4 percent / 1.28 |
| full-run mesh (warp-aware), implied centre / spread | +10.8 percent / 1.11 | -3.5 percent / 1.09 |
| full-run mesh, accepted solve | +9.6 percent | -3.0 percent |

On the target case the edge-line spans (rectangle 27.16 /
20.65 units; polygon 28.13 / 20.65 / 25.62 / 19.17) keep all
four rulers retained, tighten the implied-scale spread
slightly (max/min 1.086 against the trimmed 1.106), and move
the accepted scale from +9.6 to -3.0 percent against the
trajectory reference -- inside the 5 percent the iteration
aimed for. The two depth rulers now imply the lowest scales
(0.0107-0.0111 metres per unit) and the widths the highest
(0.0115-0.0116); the residual -3 percent is their average,
with the width side carrying the unexplained flattening
shortfall described above.

Policy: the edge-line spans are the reported estimator in
warp-aware mode only. In planar mode the trimmed extents are
exact on the validated point-map cases (the LiDAR frames
solve to -0.02 and -0.11 percent) and make the safer trade
there: they are set by the bulk of the points, while an
edge-line fit is set by the outermost band, which on planar
maps is exactly where neighbouring surfaces and beyond-edge
points live -- frame 120 has genuine deck points beyond its
outline's front edge (the outline is misregistered there, not
the points foreign), and its edge-line spans err +9.8 / +8.3
percent against the trimmed +2.1 / -1.9. The 98-frame mesh's
lumpy deck makes the same point (spread 1.28 against 1.14).
The envelope rounds also carry a small positive bias, about
1-2 percent, on untruncated data -- visible in the clean
synthetic cases, where the trimmed extents are better. Both
estimators are always computed and reported (`spans_trimmed`
/ `spans_edge_line`, `span_a_trimmed` / `span_a_edge_line`
and the `edge_line` counterparts, with `estimator` naming
the reported one and `edge_line_corners` / `edge_line_fits`
carrying the fit detail); the `estimator` parameter on the
library functions and the three MCP measure tools overrides
the policy, and when the edge-line fit declines the reported
spans fall back to the trimmed extents.

Shortfalls, plainly. The estimator declines on the
contaminated octagon (a short diagonal edge's fit exceeds
the slope guard) and on the full-run mesh's planar point
set; in both cases the trimmed spans are reported, which is
the designed behaviour, but the estimator is not a universal
replacement. On a synthetic gate analogue where the gate
deletes an entire edge band (outline shifted so one side's
points are cut wholesale), the edge-line spans recover
nothing the trimmed extents lose (width -8.7 percent for
both): the fit needs surviving untruncated bins along each
edge. The L-shape's left-edge axis extent errs +7.3 percent
edge-line against -2.4 trimmed. And the full-run width
shortfall -- about 5 percent at every gate width -- is
untouched by either estimator; its cause sits in the
flattening projection, not the extent rule, and it is now
the largest single term in that case's error budget.

## Arc-corrected trimmed spans, and the trapezoid diagnosis (iteration 11)

Iteration 10 was diagnosis only. It left two threads: the
fitted warp surface's arc/chord ratios (width 1.0055, depth
1.0863 in its probe) almost exactly correct the *trimmed*
depth span, which the warp-aware mode does not report; and
the edge-line depth over-measurement (+8.7 percent on the
rectangle route) comes with fitted edge lines that converge
trapezoidally in the measurement frame. Iteration 11 took
both up, diagnosis first.

### The arc-corrected trimmed estimator

The warp-aware trimmed extents are chord lengths: extents
of the selected points flattened onto the fitted plane.
Where the warp is a bend -- the surface displaced along its
normal without stretching -- the object's true extent is
the arc length of the surface over that chord, larger than
the chord by the surface's arc/chord ratio along that axis.
The new estimator scales each warp-aware trimmed span by
the fitted surface's arc/chord factor for its direction:
the mean of sqrt(1 + (dw/dt)^2) over the outline, with
dw/dt the fitted surface's gradient along the direction
(each surface curve along the direction has arc/chord
equal to the mean of the same integrand along itself, so
the outline mean is the average line ratio). The factors
are computed on a grid over the outline, the domain the
warp diagnostic already integrates over.

On the full-run mesh the fitted surface (rectangle route)
bends along the depth axis: the v-squared coefficient
(+0.0280) dominates the u-squared (+0.0029) and cross
(-0.0020) terms, and the outline-mean gradients are
|dw/du| 0.087 against |dw/dv| 0.262. The shipped factors
are width 1.0046, depth 1.0493 (polygon route, per edge:
1.0030 / 1.0464 / 1.0036 / 1.0471). Iteration 10's probe
values (1.0055 / 1.0863) are not reproduced exactly by any
single evaluation domain tried here -- outline box
1.0046 / 1.0486, trimmed-extent box 1.0050 / 1.0615,
wide-gate box 1.0050 / 1.0743, point-weighted 1.0054 /
1.1286 -- the depth factor is domain-sensitive at the
second decimal because the gradient grows quadratically
toward the outline's edge. Every conclusion below is the
same under all of them, including under iteration 10's own
factors (spread 1.041, solve +5.7 percent).

The comparison on the full-run mesh (the warp-aware
protocol: rectangle and polygon width/depth rulers, the
trajectory reference 0.011639 metres per unit, the
reference-implied true spans 26.87 width / 19.01 depth):

| estimator | rect spans | implied spread | solved error |
| --- | --- | --- | --- |
| trimmed | 25.46 / 16.88 | 1.106 | +9.7 percent |
| arc-corrected trimmed | 25.58 / 17.71 | 1.061 | +7.4 percent |
| edge-line | 27.16 / 20.65 | 1.086 | -3.0 percent |

All three solves accept with all four rulers retained.
The arc correction does exactly the part of the job that
is an arc effect: the depth trimmed span's shortfall
shrinks from -11.2 to -6.8 percent (the width's barely
moves, -5.2 to -4.8, because the width arc factor is
1.005), the four rulers agree more tightly than under
either other estimator, and the posterior standard
deviation is the smallest of the three (0.0327 in log
space). But the solved scale is worse than the edge-line
solve's, under every factor definition tried: what
remains after the arc correction is the outline gate's
shortfall, a multiplicative loss on both axes from
clipping the extents against an outline whose corner
samples sit inboard, and no surface correction restores
points the gate removed. The edge-line estimator bypasses
the gate instead of correcting for it, which is why it
keeps the default.

On the synthetic saddle, where the warp is by construction
a pure bend and the outline is exact, the estimator does
what it promises: trimmed -2.4 / -3.4 percent becomes
-2.1 / -2.8 (factors 1.002 / 1.005 -- a twist's gradients
are small, and the correction grows with the fitted
gradient; the rest of the saddle's shortfall is gate and
selection, not arc).

Policy: the arc-corrected spans are always reported in
warp-aware mode (`spans_arc_trimmed`, and
`span_a_arc_trimmed` / `span_b_arc_trimmed` on the
rectangle route, with `arc_chord_factors`), and
`estimator="arc-trimmed"` on the library functions and the
three MCP measure tools selects them. They are never the
default. In planar mode the fields are None and an
explicit request falls back to the trimmed extents, as a
declined edge-line fit does.

### The trapezoid diagnosis: the taper is in the reconstruction

Why do the fitted depth edge lines converge? The fitted
corners on the full-run mesh, both routes (in-plane units):

| route | fitted edge lengths (width, depth, width, depth) |
| --- | --- |
| rectangle | 26.62 / 22.29 / 22.10 / 8.93 |
| polygon | 27.48 / 21.04 / 19.83 / 9.84 |

The two routes fit different planes from different sample
sets in different bases, and produce the same shape: the
front edge line and the hinge edge line are about 20.6
units apart at the right end and about 8.9 at the left --
the front-left fitted corner sits at v about -2.8
(rectangle) / -1.3 (polygon) instead of about +8.9. Two
different measurement frames agreeing on the same
distortion already argues against a frame artefact; the
mesh vertices settle it. Taking the mesh's own vertices
inside the outline gate and within tolerance of the
fitted surface (17,405 vertices, no camera render
involved): the back boundary is straight at v about
-10.24 across every width band, the width extent per
depth band is 24-25.5 with no systematic taper, but the
front boundary reaches v about +7 only in the width band
u in [7.3, 10.6]; over the left three-quarters of the
width the deck surface ends at v about 0, and for v above
+0.65 the only on-surface vertices are a few hundred in
the front-right patch. The rendered point map's selected
footprint shows the same pattern independently (depth
extent per width band 8.0-10.9 over the left
three-quarters, 14.0-17.3 at the right end).

So the reconstruction's deck is genuinely trapezoidal in
plan: its front-left is absent as on-surface geometry --
the fused surface gives out roughly halfway from hinge
to front over most of the width -- and the front edge
line is fitted to the boundary of that missing region on
the left and to the true front edge on the right, which
is what a diagonal fitted line means. The LiDAR control
makes the contrast: on frame 250's point map of the same
laptop, where the deck is a true rectangle, the fitted
edge lengths are 0.3160 / 0.2165 / 0.3105 / 0.2104 metres
against the true 0.3127 / 0.2212 -- the widths at the two
ends agree within 1.8 percent, the depths within 2.9
percent. (Frame 120's edge-line quad is distorted --
0.336 / 0.161 / 0.311 / 0.242 -- but that is the
documented planar-mode edge-line failure on a
misregistered outline; its trimmed spans are +2.1 / -1.9
percent and edge-line is not the reported estimator in
planar mode.) No frame fix ships: there is nothing wrong
with the frame. And no extent rule recovers the missing
edge -- the honest reading of the full-run case is that
its depth rulers measure a deck the reconstruction only
partly built.

The depth over-measurement has a second, smaller
component at the end where the deck is complete: the
fitted hinge line sits at v about -11.73, beyond every
selected point (vertex coverage reaches -10.24, the
outline's corner samples -8.79), and the fitted front
line at +8.91 against vertex coverage to +7.19. The
envelope fit extrapolates past sparse boundary coverage
-- its per-bin estimate is the outermost point plus half
a gap, and its final rounds prefer the least-truncated
bins -- so where the boundary band is thin, the fitted
lines sit outside the furthest geometry by one to three
units per side. That, plus the missing front-left, is
the +8.7 percent rectangle depth span, not a skew
between the routes' frames: the polygon route's depth
mean over-measures less (+4.8 percent) because its four
per-edge spans average the complete right edge (20.65)
with the truncated left one (19.17 along its own axis),
not because its frame is truer.

## Coverage-supported spans (iteration 12)

Iteration 11 closed with a settled diagnosis and an open
question. The diagnosis: on the full-run pipeline mesh the
laptop deck is trapezoidal in plan because its front-left
corner region is absent as surface, so the fitted front
edge line follows the missing region's boundary over most
of its length and the corner-extent depth span reads
20.65 units against a true 19.01 (+8.7 percent). The open
question: the depth extent is the same at every width
position, so it should be readable where the deck actually
exists -- as the separation between the front and hinge
edge lines over the width range where both lines rest on
genuine boundary slices -- instead of at fitted corners
that span the missing region. This iteration builds that
readout, measures it against every case on record, and
settles its policy by the standing rule: it becomes the
warp-aware default only if the full-run solve beats the
edge-line baseline (-3.0 percent error, implied-scale
spread 1.086) on error without losing spread.

### What "genuine support" means, measured

The edge-line fit already computes, per edge, a series of
slice boundary estimates (the outermost selected point of
each slice of the edge band, plus half the local point
gap). A slice supports its edge's fitted line when two
tests both pass:

- Residual band: the slice's estimate sits within
  [-0.04, +0.075] of the mean span around the fitted line.
  The band is asymmetric because slice estimates are
  envelope estimates (outermost point plus half a gap):
  genuine slices scatter slightly outside the line, while
  a slice on a truncated boundary falls far inside it.
- Envelope level: the slice's estimate, detrended by the
  edge's own fitted slope (clamped to +-0.15, so a
  compromise line fitted across a tear cannot flatten a
  genuine slope away), reaches within 0.05 of the mean span
  of the edge's top-decile detrended level.

Both halves are needed, and the failure of each half
alone is measured on the full-run mesh. The residual band
alone fails: the compromise front line passes through the
tear slices (the slices where the surface ends early sit
on the line the fit chose through them), and the readout
collapses to -35.7 percent. The envelope level alone
gives -2.14 percent. The combined test gives -1.92
percent (below). On the decisive edge -- the full-run
front edge -- the combined test supports exactly 2 of its
14 slices, the two at the complete right-hand end; the
tear slices sit on the fitted line but 3.7 to 4.4 units
below the envelope level, and one foreign slice sits 4.6
units above it. The hinge edge, complete along its whole
length, supports all 14 of its slices.

### The readout

For each span axis, cross-sections of the fitted outline
are sampled on a 401-point grid over the fitted corners'
range along the axis's perpendicular. At each grid
position the section crosses two outline edges; the
separation is the distance between those edges' fitted
lines along the axis. A position is supported when both
crossed edges have a supporting slice whose
along-perpendicular interval covers it. The coverage span
is the median separation over the supported positions;
the support fraction is the supported share of the whole
grid. Fewer than 8 supported positions, the span is not
reported. A non-convex fitted outline returns no coverage
spans at all (its cross-sections are not single
intervals).

Measured on the full-run mesh (rectangle route): the
depth coverage separation is 18.64 against the true
19.01 (-1.9 percent), where the corner extent reads
20.65 (+8.7 percent). The support fractions are 0.090
(depth) and 0.005 (width). The width number inverts the
expectation this iteration started with: the width span's
support is even lower than the depth span's, because the
left side edge's fitted line sits about 1.6 units above
its own boundary estimates over its middle slices (the
fit is pulled by the ends), so almost no width position
has both side edges supported at once. Both axes flag as
low support on this mesh, which is the honest summary of
its geometry: only a narrow band of the deck has all four
edges genuinely present at the same cross-section.

### Policy, settled by the solve

Admission is per axis: an axis takes its coverage span
when the span exists and its support fraction is at
least 0.05 (the floor separates the full-run depth's
0.090 from its width's 0.005); otherwise the axis falls
back to its edge-line span. The full-run solve under
this policy -- rectangle coverage with per-axis fallback,
polygon edge-line as before -- accepts with all four
rulers retained at -0.6 percent error and an
implied-scale spread of 1.068, against the edge-line
solve's -3.0 percent and 1.086. Error improves and
spread does not worsen, so coverage becomes the
warp-aware default on the rectangle route, under the
estimator name "coverage". The low-support warning
threshold is 0.30, tuned on the measured support
fractions:

| case | support A | support B |
| --- | --- | --- |
| full-run mesh (rectangle) | 0.005 | 0.090 |
| LiDAR frame 250 | 0.767 | 0.834 |
| LiDAR frame 120 | 0.321 | 0.709 |
| synthetic clean rectangle | 0.835 | 0.848 |
| synthetic contaminated rectangle | 0.674 | 0.829 |
| synthetic saddle | 0.859 | 0.864 |
| synthetic trapezoid fixture | 0.468 | 0.242 |

Every complete case sits at or above 0.321; both full-run
axes and the fixture's torn axis sit below 0.30. The
warning fires exactly where an edge is missing or
truncated, and nowhere else on record.

The polygon routes do not compute coverage spans. Their
span axes are the outline's own edge directions, so a
cross-section there is not an opposite-edge separation;
measured on the full-run polygon outline the construction
returns -14.4 / -59.6 / -18.4 percent and one decline
against the edge-line spans. The polygon results carry
the coverage fields as None, and their warp-aware default
stays edge-line.

### The secondary term: measured, not adopted

Iteration 11's secondary term was the envelope fit
extrapolating one to three units past sparse boundary
coverage at the deck's complete end. The candidate fix --
refitting each edge line on its supported slices only --
was measured before any adoption: where it can run, it
does move lines toward the slice coverage (the complete
end's side edge: line offset 0.39 to a refit 0.54 against
a coverage limit of 0.56; the sparse end's side edge:
1.49 toward 1.22, against estimates near 0.91). But on
the decisive edge it cannot run at all: the front edge
has 2 supported slices of 14, below any defensible refit
minimum, and a line refit there would be a two-point
extrapolation across the tear -- exactly the failure the
coverage readout exists to avoid. The coverage readout
already delivers the improvement (its separations are
read from the lines only at supported positions), so the
validated line fit is left untouched and the refit is not
adopted.

### Synthetic validation

A trapezoid fixture reproduces the failure shape: the
saddle rectangle with its front-left corner region
removed (the front edge present only over the right 40
percent of its length, a small remnant disc at the
missing corner). On it, the edge-line depth reads +9.9
percent and the coverage depth -5.3 percent, with the
depth support at 0.242 -- below the warning threshold and
visibly below the width's 0.479 -- and the width coverage
span within -2.0 percent of the truth. Two earlier
fixture designs were tried and rejected on measurement:
a sloped tear reads as one smooth kinked boundary (no
separation between the genuine and torn slices for any
support test to find), and an outline drawn along the
tear makes the fitted front line parallel to the tear
rather than to the true edge, for the same reason.

On the complete fixtures the coverage spans stay within
about a percent of the edge-line spans, as required --
no regression where nothing is missing:

| fixture | coverage A / B | edge-line A / B |
| --- | --- | --- |
| clean rectangle | +0.59 / +0.75 % | +1.28 / +1.86 % |
| contaminated rectangle | -1.91 / -2.91 % | -1.21 / -2.10 % |
| saddle (warp-aware) | -2.06 / -2.85 % | -1.99 / -2.53 % |

### Real cases

LiDAR frames 250 and 120 (planar mode, where coverage
rides alongside and the reported spans are unchanged):
frame 250 coverage +0.12 / -3.53 percent at supports
0.767 / 0.834; frame 120 +0.96 / -10.04 percent at
0.321 / 0.709. Frame 120's depth coverage span is the
weakest complete-case number on record -- its far slices
are sparse -- and it is reported-only there, since the
planar default stays trimmed.

The 98-frame mesh (planar mode): coverage width -10.37
percent at support 0.124, depth +0.97 percent at 0.094 --
mixed, and again reported-only; this mesh's warp-aware
mode does not engage (its warp diagnostic stays clear),
so the coverage default never applies to it. The honest
summary is that the coverage readout earns its default
exactly where it was designed to: warp-aware
reconstructions with a partly missing edge. On complete
geometry it agrees with the edge-line spans; on planar
measurements it is a diagnostic, not the reported span.

The pinned full-run test now asserts the coverage
readout end to end: reported rectangle depth 18.64 (was
the edge-line 20.65), estimator "coverage", width fallen
back to the edge-line span at support 0.005, the
low-support warning set, the polygon coverage fields
None, and the solve accepted with all rulers retained
inside the same 10 percent tolerance (measured -0.6
percent, spread 1.068).


## Bent-edge diagnostic: the side edge is stepped, not mis-fitted (iteration 13)

Iteration 12 left one defect named but unexplained: on the
full-run pipeline mesh the width axis has no coverage span
(support 0.005, below the 0.05 floor) because the side edge
[3, 0]'s fitted line sits about 1.6 units above its own
boundary slice estimates over its middle slices, so almost
no width position has both side edges supported at once.
Iteration 13 diagnosed that edge before changing anything,
testing the three candidate causes in turn.

### The slice estimates are stepped

The edge's fourteen per-slice boundary estimates (the
fitter's own numbers, point-map band, in-plane units along
the edge from corner 3 to corner 0):

| slice position | estimate |
| --- | --- |
| ends and near-ends (5 slices) | +0.20 to +0.56 |
| back third (4 slices) | -1.34 to -1.23 |
| middle stretch (2 slices) | -6.88, -6.91 |
| remaining slices | -0.66, one empty, one sparse |

Three plateaus, not a curve: a quadratic fitted through
the estimates reduces the residual RMS only from 2.90 to
2.33, because steps are not curvature. The fitted line
(offset +0.34, slope +0.01) sits below the genuine ends,
about 1.6 above the back-third plateau and about 7 above
the middle stretch -- where any straight line through
these estimates must sit.

### Cause (a), the envelope rounds: excluded

Refitting the edge stage by stage: the symmetric
MAD-trimmed fit is (offset 0.368, slope -0.100); after the
two envelope rounds it is (0.344, +0.006). The envelope
travel on this edge is about 0.02 of offset -- two orders
of magnitude below the 1.6-unit offset in question. (The
edge whose fit the envelope rounds do move is the hinge
edge, by about 0.17, toward its constant estimates.)

### Cause (c), the band selection: excluded

Recomputing every slice estimate from the whole slab (no
top-quartile band restriction) gives identical values in
all fourteen slices, and the outermost points are dense
(hundreds per slice) except in the deep middle stretch,
where the band is thin (46 and 15 points) because the
surface itself is thin there.

### Cause (b), the mesh geometry: confirmed

The mesh's own vertices, transformed into the rendered
point map's frame (the test renderer's back-projection is
a rigid transform of the mesh frame, so spans and shapes
are comparable after it) and put through the same surface
selection and wide gate (20,285 vertices), reproduce the
plateaus slice by slice: +0.60 / +0.39 / +0.21 at the front
end, -1.21 to -1.41 over the back third, -6.91 in the
middle stretch, +0.54 / +0.57 at the hinge end. Face
centroids (36,251 in the gate) agree, and put the deep
stretch at -6.90 to -7.08 over three consecutive slices.
The planar-mode selection (plane tolerance, no warp
surface) shows the same stepped pattern in its own frame.
The LiDAR control is the contrast: on frame 250's point
map of the same laptop, all four edges' estimates are
constant to about 0.01 and all slices support.

So the reconstruction's side boundary is genuinely not
straight in plan: it steps inboard in two stretches, one
of them about 7 units deep -- the same class of finding
as iteration 11's missing front-left, one edge over. No
fitter change is honest here. A line cannot follow steps,
and a refit or a relaxed support test that manufactured
width support across the recessed stretches would read
the width from geometry that is not at the edge -- the
front tear's failure in the opposite direction. The
edge-line width fallback stands, and the full-run solve
is unchanged: accepted at -0.6 percent, spread 1.068, all
rulers retained, width support still 0.005.

### What ships: the bent-edge diagnostic

Every edge fit in `edge_line_fits` (all routes) now also
reports `slice_resid_rms` (the scatter of the edge's slice
estimates around its fitted line), `slice_resid_rms_rel`
(the same relative to the mean span), `slice_est_range`
(the estimates' full range) and `bent_edge`, set when the
relative RMS exceeds `BENT_EDGE_RESID_REL` (0.04). The
flag changes no span, support count or policy; it names,
in the report, the edges whose straight-line model is a
fiction. Measured with the shipped normalisation:

| case | straight edges (max rel RMS) | bent edges (rel RMS) |
| --- | --- | --- |
| synthetic clean / contaminated / saddle | 0.007 | -- |
| synthetic trapezoid | 0.002 | torn edge [2, 3]: 0.074 |
| LiDAR frames 250 / 120 | 0.019 | -- |
| full-run mesh, hinge edge [0, 1] | 0.004 | -- |
| full-run mesh, side edges [1, 2] / [3, 0] | -- | 0.068 / 0.129 |
| full-run mesh, torn front edge [2, 3] | -- | 0.167 |

The threshold sits between the highest straight case on
record (0.019) and the lowest bent one (0.068). The
pinned full-run test now asserts the flags alongside the
unchanged iteration-12 spans and supports, and the
fixtures pin both sides of the threshold.


## A second ruler object: the keyboard, identified by measurement (iteration 14)

Iterations 4-5 set the external keyboard in the LiDAR frames
aside: several near-identical full-size boards share its layout
and differ in depth by more than a centimetre, so the silhouette
alone could not name a model, and an unidentified object cannot
be looked up. Iteration 14 identifies it the way the module
itself works: measure first, then let the measurements
constrain the lookup.

### The measurements

On the capture's metric point maps (the sensor is metric, so
these are direct measurements, not solves), with the module's
footprint tools:

| span | frame 420 | frame 250 | frame 120 |
| --- | --- | --- | --- |
| depth, coverage estimator | 0.13466 | 0.13465 | 0.13435 |
| depth, trimmed extent | 0.1329 | -- | -- |
| width, trimmed extents (both long edges) | 0.4313 / 0.4314 | truncated | truncated |

The board's far end leaves the frame in frames 250 and 120, so
only its depth is measurable there; frame 420 shows the whole
board. The depth reads agree across the three frames to
0.3 mm; the width's two independent extents agree to 0.1 mm.
Measured centre: depth 0.1345 m, width 0.4313 m. The bands used
for the identification are depth +/- 1.2 percent
([0.1329, 0.1361] m -- the low edge is the trimmed read, the
spread between the two estimators) and width +/- 1.5 percent
([0.4248, 0.4378] m). For scale, the control object on the same
maps (the laptop, true 312.7 x 221.2 mm) reads within
+0.07 / -1.9 percent on depth and -0.04 / +2.1 percent on width
with the trimmed estimator, and the coverage construction was
validated on this capture class in iteration 12.

### The candidates

Manufacturer-stated sizes for the boards matching the visible
class (full-size with a separate navigation cluster and
numeric keypad, low-profile keys, multi-device switching; a
"logi" logo is legible on the frame in frame 420, and three
dedicated device-switch keys sit right of F12):

| candidate | long axis (mm) | front to back (mm) | source | against the bands |
| --- | --- | --- | --- | --- |
| Logitech Signature Slim K950 | 433.8 | 134.8 | Logitech support, specification page | inside both |
| Logitech MX Mechanical | 433.85 | 131.55 | Logitech specification datasheet | depth below |
| Logitech MX Keys S | 430.2 | 131.63 | Logitech support, specification page | depth below |
| Logitech MX Keys | 430.2 | 131.63 | Logitech specification datasheet | depth below |
| Logitech K375s | 435.5 | 137.5 | retailer listings quoting the manufacturer | depth above (width inside) |
| Keychron K5 Max | 424 | 119 | Keychron specification, via retailers | both below |
| Keychron K5 SE | 435 | 120 | Keychron specification, via retailers | depth below |
| NuPhy Air96 V2 | 373.4 | 132.5 | NuPhy product page | width far below (compressed 96-percent class) |
| Apple Magic Keyboard with Numeric Keypad | 418.7 | 114.9 | Apple technical specifications | both below |
| Razer DeathStalker V2 Pro | 437 | 139 | Razer manual | depth above |
| Corsair K100 Air | 437 | 156 | Corsair manual and specifications | depth above |

### Verdict

Exactly one candidate survives on both spans: the **Logitech
Signature Slim K950**, 433.8 x 134.8 mm. The visible details
agree with it (the logo, the three device-switch keys, icon
keys above the numeric keypad, dual Mac/Windows legends,
lowercase key legends). The strength of the claim, recorded
plainly: the K950 sits 0.2 percent from the measured depth
centre, while the nearest rivals sit 2.2 percent away in
opposite directions (MX Mechanical below, K375s above), so the
identification holds for any depth band up to about
+/- 2.1 percent and would fail at +/- 2.5 percent, where the
question would have stayed open.

### The combined solves

Each proof frame now solves twice in the real-scene suite:
with the laptop's two footprint spans alone (the iteration-4
cases, assertions unchanged) and with the keyboard's depth
span added as a third ruler from an independent object. The
keyboard's size is looked up live through the MCP tools from
the manufacturer's specification page, which yields both
stated values to the extractor. Measured:

| frame | laptop only | laptop + keyboard | posterior std (log) | keyboard leave-one-out |
| --- | --- | --- | --- | --- |
| 250 | 1.40307 (-0.04%) | 1.40388 (+0.02%) | 0.0242 -> 0.0185 | -0.06% |
| 120 | 1.37316 (-0.13%) | 1.37588 (+0.07%) | 0.0265 -> 0.0198 | -0.20% |

(Errors against each frame's bounding-box-diagonal
normaliser.) The independent object barely moves either scale
-- the two objects agree -- and tightens the posterior
standard deviation by about a quarter on both frames, which is
what a second ruler is for. Frame 420's footprint spans are
pinned in the suite as the identification evidence; it is not
a solve frame.

## Automatic detection to solve: no hand-picked corners (iteration 17)

Iteration 16 left the loop open: the detector proposed boxes,
but a human (or an agent viewing the frame) still picked the
corners the footprint tools measure. This iteration closes it.
Three pieces were missing, and each is measured below: a way to
measure a ruler from an axis-aligned detector box, a rule for
choosing between candidate boxes that is principled rather than
per-frame hand-tuning, and -- the outcome -- an end-to-end
automatic solve on the real capture frames, compared against
the iteration-14 hand-picked baselines (combined solves 1.40388
on frame 250, +0.02 percent against the sensor reference, and
1.37588 on frame 120, +0.07 percent; posterior standard
deviations 0.0185 / 0.0198).

### Box footprint spans

`box_spans_from_point_map(point_map, box)` measures a planar
ruler from a detector box (point-map pixel coordinates). A
box's own axes are meaningless -- the object sits rotated
inside it, and on the proof frames reading the box's axes as
the object's overstates the laptop's depth by 44 percent -- so
the measurement works in the object's own frame:

1. fit the surface plane robustly from bilinear grid samples
   in the box's centre (a detector box is centred on its
   object, so the centre samples are the object's own);
2. select the box region's points on that plane;
3. rotate them into the plane's principal-axis frame and keep
   the largest dense cluster (a grid-density connected
   component, dilated by one cell so genuine boundary points
   survive) -- sparse stray points off the object, desk points
   the depth filter pulled toward the object's plane near its
   edges, form small or isolated clusters and drop out;
4. refit the plane on the cluster, reselect, and read the
   extents along the principal axes: trimmed quantile ranges
   and the edge-line estimator's spans, the reported ones
   (measured better on three of the four laptop spans), with
   the coverage-supported spans and supports alongside, and
   the usual hollow / wrong-plane diagnostic.

The longer extent is `span_long`, the shorter `span_short`;
which physical dimension each is belongs to the caller (a
laptop's width is its long extent, its depth the short one).
On the synthetic rectangle fixtures a loose box (the corners'
bounding box plus margin) recovers the true extents within
+1.0 / +1.3 percent clean and -1.4 / -2.5 percent with
boundary contamination. Two routes were tried and rejected on
measurements before this one: reading extents along the box's
own axes (the 44 percent depth error above), and rotating the
box by the on-plane set's image-space principal axes and
handing that quad to the rectangle tool (perspective skews the
image-space axes against the object's, and the rectangle
tool's expansion then admits the neighbouring surface: -6 to
-28 percent implied-scale errors on the true laptop box).

### The selection rule

`auto_solve_rulers(point_map, detections, objects)` takes a
`detect_rulers` result and, per object, the dimensions to use
with their lookup routes (the packaged workflow's three
routes), measures every candidate box, and arbitrates with the
workflow's own evidence:

1. **Quality gate.** A candidate is usable only when its
   measurement succeeds, is not flagged `suspect_outline`, has
   edge-line spans, and -- where coverage spans were computed
   -- rests on at least 0.35 coverage support on both axes.
   This gate, not agreement, is what separates the laptop's
   true box on the proof frames (support 0.80 / 0.81 and
   0.72 / 0.76) from the keyboard-region box the laptop prompt
   also returns (support 0.23 / 0.29 on frame 120; on frame
   250 the edge-line estimator declines on it outright). The
   gate matters because agreement alone does not separate
   them: that wrong box's two implied scales for the laptop
   (1.52 / 1.50 on frame 250) agree with each other at the
   wrong scale.
2. **Two-dimension objects first**: the usable candidate whose
   implied scales (looked-up median over measured extent)
   agree most tightly in log space wins, and claims its box.
3. **One-dimension objects** (a keyboard whose long axis
   leaves the frame contributes only its depth) are scored
   against the scale the already-selected objects imply;
   closest wins. A claimed box cannot serve two objects. With
   nothing selected to anchor to, the detector score is the
   last-resort order and the report says so.
4. An object with no usable candidate contributes no
   observations; the report carries every candidate's
   diagnostics and gate reasons.

The selected spans go through the gated solver unchanged,
with a 3 percent span uncertainty (the measured box-span
error scale).

### Measured outcome on the real frames

Live lookups (the iteration-14 source pages and targets:
Wikipedia for the laptop, the manufacturer's specification
page for the keyboard), no hand-picked corner anywhere:

| Frame | Laptop box selected | Automatic solve | Error vs sensor reference | Posterior std | Hand-picked combined (iteration 14) |
| --- | --- | --- | --- | --- | --- |
| 250 | candidate 1 (the true box; candidate 0 is the keyboard region, gated out) | 1.39622 | -0.53 percent | 0.0306 | 1.40388 (+0.02 percent, std 0.0185) |
| 120 | candidate 1 (same pattern) | 1.37952 | +0.33 percent | 0.0306 | 1.37588 (+0.07 percent, std 0.0198) |

Both automatic solves are accepted, within the ~1 percent
band of the reference, with leave-one-out changes of about
+/- 1.5 percent. The posterior is wider than the hand-picked
combined solves' -- the price of box outlines and of losing
the second object:

**The keyboard contributes nothing automatically, on either
frame, and the reason is measured, not a tuning miss.** Its
candidate boxes fail the gate: on frame 120 its true box's
coverage support is 0.23 / 0.29 (the merged-surface signature
below); on frame 250 the edge-line estimator declines on it;
the remaining candidate is a whole-frame box. Underneath the
gate, the box measurement of the keyboard region reads a short
extent of 0.147 (frame 250) to 0.165 (frame 120) relative
units against the board's true depth extent of 0.096 / 0.098:
the board's top sits only about 15 to 20 mm above the desk,
comparable to the on-plane selection tolerance at this depth
resolution, and the board is truncated by the frame edge, so
the box's on-plane set merges board and desk into one band
whose short-axis extent is the union's width, not the board's
depth. The tight hand-picked outline remains the route for
that object; the automatic report states the gate outcome and
the diagnostics rather than solving from a contaminated span.

### Packaging, and two small fixes

- MCP: `ruler_auto_solve(image_path, point_map_path, objects)`
  runs the whole loop (detect, measure, arbitrate, solve) and
  returns the arbitration report plus the verdict.
- Packaged workflow: a specification may carry an `auto`
  block (`image` plus `objects`, in the same per-dimension
  form) instead of `rulers`, for `point_map` and `mesh_render`
  inputs; the report is the usual one, with the arbitration
  record under `auto` and the selected candidates as
  measurement rows. `ply_points` specifications cannot use
  it -- a bare point cloud has no image to detect in.
- The workflow's `source_url` lookup route with a stated
  `target_m` now selects by the target band across all
  extracted mentions, as the agent route always did, instead
  of pre-filtering by the extractor's dimension-kind label:
  manufacturer specification pages state a keyboard's depth
  inside a combined height-by-width-by-depth line whose
  mentions carry no "depth" label, and the filtered route
  found nothing there (the laptop pages the route was built
  on are unaffected -- their target-band values are the same
  either way).
- `detection_check` no longer caches a failure for the life
  of the process: a failed check is retried after a 60-second
  negative cache, so a server started before the detector
  environment existed recovers once it appears. Verified
  checks are still cached for the process's life.

Tests: unit tests for the box measurement (clean and
contaminated synthetic maps, the background-decoy box, the
selection rule preferring agreement over detector score, the
unavailable-detector report, the negative-cache expiry) in
`tests/test_accidental_rulers.py`; specification validation
in `tests/test_accidental_rulers_workflow.py`; and the gated
real-frame suite in `tests/test_accidental_rulers_detection.py`
(library on both frames, the MCP tool, and the packaged
workflow command on frame 250), which skips unless the
capture and the detector environment are both present.

## The keyboard height-band diagnosis: the bands are not there (iteration 18)

Iteration 17 explained the keyboard's automatic failure as a
merged surface: the board's top sits 15 to 20 mm above the
desk, comparable to the box route's on-plane tolerance, so the
on-plane set merges board and desk. The obvious fix is a
height-banded box measurement -- select the raised band's
points inside the box and measure those. Iteration 18 measured
whether the heights inside the keyboard's detector boxes
separate into bands at this depth resolution before building
anything. They do not, and the merged-surface explanation is
revised.

Method: for the tight detector box on frames 250 and 120 (the
candidates iteration 17 arbitrates), heights of the box
region's points were taken relative to the box's own
centre-fit plane, which lands on the board top. The hand-picked
board outline from iteration 14 splits the points, for
evaluation only, into board interior and the desk ring just
outside the outline. The laptop's boxes are the control.

| Quantity | Keyboard 250 | Keyboard 120 | Laptop 250 | Laptop 120 |
| --- | --- | --- | --- | --- |
| Object share of box region | 0.36 | 0.35 | 0.54 | 0.46 |
| Object core sigma (MAD, mm) | 1.98 | 1.58 | ~1.3 | ~1.1 |
| Desk-ring median below object top (mm) | 5.6 | 4.9 | -- | -- |
| Separation in core sigmas | 2.8 | 3.1 | -- | -- |
| Ring share within about 7 mm of the object top | 0.55 | 0.69 | 0.31 | -- |
| Best threshold: object recall / ring rejection | 0.81 / 0.61 | 0.84 / 0.67 | 0.98 / 0.72 | -- |

What the data shows instead of two bands:

- The desk near the board is not a second plane. Its ring
  median sits only about 5 mm below the board top in the
  depth data -- not the physical 15 to 20 mm step -- and its
  spread (tenth percentile near -30 mm, 17 percent of the box
  region deeper than -15 mm, including below-desk content at
  the frame edge where the board is truncated) is far wider
  than the offset. A two-component fit over the box heights
  finds the board's component (sigma about 4 mm) against a
  lower component with sigma about 20 mm: a smear, not a
  surface. More than half of the near desk falls inside the
  box route's on-plane tolerance of the board plane.
- The board's own top is warped at the several-millimetre
  level (iteration 14 measured the keycap rows as a coherent
  warp), so the tolerance that holds the whole board
  necessarily admits the smear's upper tail -- and a thin
  band cuts the board instead: a +/-3 mm band around the top
  mode reads a short extent of 0.069 relative units on frame
  250 against the true 0.096, because the band keeps only the
  central strip where the warped top crosses it. On frame 120
  the banded spans can land near the truth at one band width,
  but the footprint's coverage support stays below the gate
  floor (0.23 to 0.29 against 0.35), so the gate still
  refuses, and the width that comes close differs per frame.
- The laptop survives the single-plane route for measured
  reasons, not luck: its deck core is tighter (sigma 1.4 to
  1.6 mm for the fitted component), the deck fills about
  half its box region against the board's 0.35, about two
  thirds of the box region lies within +/-3 mm of the deck's
  mode, and a -3 mm threshold would keep 98 percent of the
  deck. One surface dominates its box; no surface dominates
  the keyboard's.

So no banded mode is implemented: at this depth resolution
there is no height criterion, stated in advance and tuned on
these cases, that separates board from desk -- the measured
failure is the union of a warped board top, a smeared desk
whose local level nearly reaches the board's band, and
frame-edge truncation, not two crisp surfaces merged by a
wide tolerance. The hand-picked tight outline remains the
keyboard's working route (iteration 14). The gated tests in
`tests/test_accidental_rulers_detection.py` (iteration 18
section) pin the numbers above on the real frames, so a
future capture at a better depth resolution can show
different numbers and reopen the question.

## The bounded-rectangle fit: proven on fixtures, reads a core on the real board (iteration 19)

Iteration 18 named the one untested route: spatial. The board
is a rectangle with sharp spatial boundaries; the desk points
around it are the contamination. Iteration 19 built the
bounded-rectangle fit over the box measurement's own on-plane
set and measured where it works and where it does not.

Formulation (stated in the code header before tuning): the
on-plane points are weighted by plane closeness,
w = 1 - |distance| / tolerance. For a candidate orientation
-- the search covers the full quarter turn around the
principal-axis frame, because the principal axes belong to
the merged set, not the object -- every axis-aligned
rectangle on a grid is scored

    score = (weight inside) - 1.5 * (background density) * (area),

with the background density estimated once from the grid's
border cells and shared across orientations. The 1.5 factor
makes expansion into background strictly losing (at exactly
the background rate every containing rectangle ties); the
winning rectangle's edges are then refined off the grid, at
the midpoint crossing between the marginal profile's plateau
and background levels. A side whose edge search reaches the
observed region's boundary, or lands within one grid cell of
it, is flagged truncated and that axis's extent is a lower
bound; a fit whose short axis is truncated is not used.

Synthetic fixtures first, mirroring the measured failure (a
0.42 x 0.13 m rectangle, top warped at the 3 mm level, on a
desk reading 5 mm behind it with a broad per-pixel smear, the
object about a third of its loose box): the merged-cluster
short extent reads 0.193 against the true 0.130 (+48 percent,
the real failure's size), and the rectangle fit recovers
0.4217 x 0.1259 -- within about 3 percent on both axes. The
truncated variant flags its long axis and still recovers the
short axis (0.1247 against 0.130). A direct point-set test
recovers 0.1301 x 0.4196 against 0.13 x 0.42.

On the real frames the fit does not transfer. On the
keyboard's hand-outlined boxes it reads short spans of 0.064
(frame 250) and 0.073 (frame 120) against the true 0.096 /
0.098 -- a dense core of the board, not its bounds, the same
shape of failure as iteration 18's band strip (0.069), reached
from the spatial side this time. The property that breaks it
is measurable in the data: the board's on-plane density is
not the uniform plateau the density-cliff score assumes. The
warped top concentrates high-weight points in a coherent
central strip, perspective concentrates counts at the near
range, and the on-plane selection itself thins the board's
far side; three weightings (plane closeness, raw counts,
local area footprint) and the area-normalised variant all fit
the core, on the laptop's boxes too (0.16 against the true
0.223 width, where the edge-line measurement reads 0.227).
The desk's contribution is not what defeats the fit -- the
object's own density shape is.

Wiring, accordingly: the fit runs on every box measurement
and is reported (`rectangle_fit`, `rectangle_used`,
`rectangle_reason`, and the merged spans alongside). It
becomes the extent source only where the merged measurement
has no edge-line spans at all -- the keyboard's outlined
boxes are that case -- and there the existing quality gate
arbitrates on diagnostics recomputed inside the fitted
rectangle. Wherever the edge-line estimator works, the fit
stays advisory, so the laptop's automatic measurements are
unchanged to the digit.

End-to-end effect on the automatic path: the keyboard's
detector box now passes the measurement gate on its
rectangle spans and a candidate is selected, where iteration
17 gated it out -- but its implied scale (2.12 on frame 250
against the laptop's 1.38 to 1.42) disagrees with the
selected laptop, and the solver's outlier rejection discards
its observation on both frames. The combined automatic
solves are identical to iteration 17: -0.53 percent and
+0.33 percent, posterior standard deviation 0.0306 on both,
leave-one-out over the laptop's two rulers only. The
keyboard still contributes no ruler to an automatic solve;
the protection moved from the measurement gate to the
solver's outlier rejection, and the gated tests in
`tests/test_accidental_rulers_detection.py` (iteration 19
section) pin the new behaviour, including the core read on
the outlined boxes. The hand-picked tight outline remains
the keyboard's only working route, now against two measured
walls: heights do not separate (iteration 18) and on-plane
density is not a plateau (iteration 19).

## The colour-image outline: the keyboard joins the automatic solve (iteration 20)

Iterations 18 and 19 left the keyboard against two measured
walls, both in the depth domain: heights do not separate, and
on-plane density is not a plateau. The one signal neither
iteration had tested is the board's edge lines in the colour
image. The colour frames are 1920 x 1440 against the depth
map's 256 x 192 -- 7.5x the resolution per axis -- and
iteration 14 had already shown that with a tight outline the
footprint measurement of the board is exact. The missing
piece was only an outline.

The detector environment's runner gains an outline mode
(`ruler_detect_outline` on the MCP server, `detect_outline`
in the library). Inside the detector box, slightly expanded,
LSD line segments are detected in the colour image (OpenCV;
opencv-python-headless 5.1.0.95 in the detector environment,
installed for this iteration -- the repository's own
environment stays free of the whole detector stack). The
quadrilateral selection is pure mathematics over the segment
list (`select_outline_quad` in `detection_runner.py`, standard
library only, so the repository's tests exercise it on
synthetic segment fixtures without the environment):

1. The dominant segment direction (a length-weighted angle
   histogram) is the object's long axis.
2. Grouping the long-direction segments by offset along the
   axis normal gives candidate long-edge lines; the outermost
   groups carrying at least 30 percent of the strongest
   group's length are the two long edges -- interior texture
   lines (keycap rows) lie strictly between them. Each edge is
   a length-weighted total least squares fit over its group's
   segment endpoints.
3. The near-perpendicular segments, grouped by offset along
   the long axis, hold the end edges and interior column
   lines. An end edge is a strong group at either extreme of
   the long segments' endpoint range; the strongest is the
   near end edge, and a comparably strong group at the
   opposite extreme becomes the far end edge when present.
4. The quadrilateral runs [end edge x long edge A, end edge
   x long edge B, far side x long edge B, far side x long
   edge A] -- its first edge is always a short end edge, the
   order the footprint tools expect. When no far end edge
   qualifies, the object leaves the frame on that side
   (`truncated`) and the far corners are where the long-edge
   lines exit the detector box -- the same shape the
   hand-picked outlines have on the proof frames, where the
   board runs off the bottom of the frame.

Measured against the hand-picked quads, with the detector's
own keyboard boxes: frame 250 corner errors 13.7 / 8.5 /
56.1 / 30.0 px, frame 120 33.7 / 8.3 / 49.0 / 39.8 px. The
end-edge corners (0 and 1) are the tight ones; the truncated
corners run to the box's bottom edge, below where the hand
picks stopped, and the depth span is insensitive to placement
along the long axis. Through the found outlines the
footprint (at a small expansion of 0.03 -- edge lines lie on
the boundary itself, where the default 0.12 expansion, sized
for hand-picked outlines, admits a strip of desk and reads
+2 to +3 percent high; measured across expansions 0 / 0.03 /
0.12: 0.1316 / 0.1347 / 0.1387 m on frame 250 against the
manufacturer's 0.1348 m) reads the board's depth as 0.0957
and 0.0981 relative units against the true 0.0960 and
0.0980.

Wiring: `auto_solve_rulers` keeps its order -- the box route
runs first for every object and is untouched where it
contributes. An object whose box route contributed nothing
to the solve (no usable candidate, or every observation
discarded by the solver's outlier rejection) is retried
through the outline route: every candidate box gets an
outline attempt, in the order selected-candidate-first then
detector score, and successful attempts are arbitrated by
implied-scale agreement with the objects that did contribute
-- the same arbitration principle as the box route. The
report records the route per object (`route`: "box" or
"colour-outline", with the attempts under `outline`). The
per-candidate loop matters on frame 120: there the
keyboard's true box is gated out at the box stage (coverage
support 0.23 against the 0.35 floor) and the selected
candidate is a full-frame false positive, inside which the
selection finds no defensible quadrilateral (its long-edge
separation reads 197 px and is rejected as implausible);
the true box's attempt succeeds and wins the arbitration
with an implied scale of 1.3750 against the laptop's 1.3586
to 1.4008. A truncated outline cannot carry a long-extent
dimension (that span is only a lower bound), so such an
object falls back on its short-extent dimensions only; and
if a fallback solve were rejected where the box solve was
accepted, the accepted result would stand.

End-to-end effect, measured on the real frames through the
library, the MCP tool and the packaged workflow: the
keyboard's ruler is RETAINED by the solver on both frames --
nothing is rejected -- and the combined automatic solves
land at -0.20 percent (frame 250) and +0.21 percent (frame
120) against the sensor normaliser, with posterior standard
deviation 0.0232 on both frames and the keyboard's
leave-one-out at -0.33 / +0.12 percent. Against the
hand-picked combined baselines (+0.02 / +0.07 percent,
posterior 0.0185 / 0.0198 on tighter supplied-size
distributions) the automatic path now stands on its own:
three rulers, two independent objects, no hand-picked
corner anywhere. The laptop's automatic path is unchanged
to the digit (box route, no outline attempt). With the
detector environment absent the fallback cannot run and
`auto_solve_rulers` behaves exactly as at iteration 19.

What remains open, plainly: the outline route is proven on
one object shape (a rectangle whose long edges dominate its
box's segment field) and one capture; an object whose edges
are weak in the colour image, or whose box contains a
stronger-edged neighbour, has no measured route yet. The
selection's parameters (the 30 percent long-edge group
floor, the end-edge extreme tolerance) are set from the two
proof frames and the synthetic fixtures, not from a broad
survey. And the keyboard's identification still rests on
iteration 14's measurement-constrained lookup -- the outline
route measures the board; it does not name it.

## Frame 420 and the pipeline mesh: the automatic path's two remaining scenes (iteration 21)

Iteration 20 closed the automatic loop on the two LiDAR proof
frames. Two places the automatic loop had never run remained:
frame 420 of the same capture -- the one frame where both
objects are fully visible, used since iteration 14 as
identification evidence with hand-picked outlines but never as
a solve frame -- and the pipeline reconstruction of the same
capture (the 98-frame lidar-desk run), where the packaged
workflow's automatic mode had only ever been proven on LiDAR
point maps. This iteration runs both, and fixes the failure
the first one exposed.

### Frame 420: a false consensus, and the self-consistency gate

The detector's answer on frame 420 is one box for the laptop
prompt, [1115, 1, 1812, 1396] (score 0.289), and it is the
external keyboard's box: it overlaps the hand-picked keyboard
box at IoU 0.93 and the keyboard prompt's own first box
([1112, 2, 1811, 1396], score 0.320) at IoU 0.99. No box for
the laptop itself is returned. That box's footprint spans
(long 0.3616, short 0.1651 relative units) are also
contaminated by the laptop the board touches in this frame:
against the frame's sensor normaliser (1.3844 m) they read
0.500 m and 0.229 m, against the board's true 0.4338 m width
and 0.1348 m depth.

Run through the automatic path as it stood, that single box
was selected for both objects, and the solver accepted the
cross-pairing -- laptop width from the box's long extent,
keyboard depth from its short extent, implied scales 0.862
and 0.823 -- at 0.842 m per unit, 39 percent below the
reference, with the other two observations discarded as
outliers. One region, measured once, had manufactured two
agreeing rulers. That is the worst failure shape this module
can produce, and frame 420 is exactly the frame that
produces it.

The fix is a self-consistency gate
(`AUTO_MAX_SELF_DISAGREEMENT_LOG`, 0.20 in log space),
applied to box candidates and to colour-outline attempts
alike: a candidate carrying two or more dimensions of one
object must imply nearly the same scale from each of them.
The ceiling is set from measured cases on both sides. The
honest automatic measurements spread at most 0.03 (the
laptop's true boxes on the proof frames); every measured
false pairing spreads at least 0.21 -- on frame 420 the
shared box spreads 0.44 under the laptop pairing and 0.38
under the keyboard pairing, the colour-outline attempts
spread 0.51 and 0.25 (the outline quadrilateral merges the
board with the touching laptop's deck, so its short span is
not the board's depth), and the pipeline mesh's merged boxes
spread 0.31 and 0.33. The gate is additional, not a
replacement for the coverage gate: measured on frames 250
and 120, the keyboard-region box the laptop prompt returns
there is self-consistent at the wrong scale and is still
separated by coverage support, exactly as iteration 17
recorded.

With the gate, frame 420's automatic run is an honest
rejection: both objects report no usable candidate box,
every outline attempt fails with its measured reason, the
observation list is empty and no scale is issued. The
failure is at the detection stage (no distinct laptop box
exists in the detector's answer) compounded by the
touching-object contamination iteration 14 documented for
the hand measurements on this frame (the far end edge's axis
reads the neighbouring deck there too). The hand-picked
hugging-outline route remains the frame-420 route; the
gated case in the detection tests pins the automatic
outcome, the duplicate box, and the contaminated spans so
the false consensus cannot return silently.

### The pipeline mesh: automatic stages, measured

The packaged workflow's automatic mode on the 98-frame run
(mesh_render input, detection on the run's real photograph,
frame_000246.jpg, measurement on the mesh-rendered point
map) also ends in rejection, at different stages:

* The detector finds the laptop's true box on the
  photograph ([389, 291, 881, 1022], IoU 0.95 against the
  frame-250 hand box) as the laptop prompt's second
  candidate; its first candidate is the external keyboard's
  box again.
* The true box is gated out on the mesh: the deck trips
  the hollow / wrong-plane diagnostic (plane residual ratio
  0.043 against the 0.04 threshold -- the iteration-6
  reading of this mesh) and the edge-line estimator is
  unavailable on its footprint. Its box spans, 37.4 / 37.0
  units, are the merged box region, not the laptop's
  27.0 / 20.0 hand-measured spans.
* The colour-outline fallback finds an outline in the true
  box, but its footprint measurement fails: the plane fit's
  SVD does not converge over the mesh's holed, lumpy deck
  samples. The keyboard-box outline attempt is truncated at
  the frame edge and cannot carry a long extent.
* The keyboard contributes one observation through its own
  colour outline (depth span 10.692 units, implied scale
  0.01261, +9.8 percent against the trajectory reference
  0.0114823) -- one ruler short of the solver's minimum.

The verdict is rejected, no scaled PLY is written, and the
mesh is byte-identical afterwards (asserted by hash). The
hand-picked packaged workflow (accepted at 0.0113113 m per
unit, -1.49 percent) remains the pipeline route; the gated
case in the workflow tests pins the automatic stages above.

What remains open, plainly: the detector cannot separate
two touching, similarly-textured objects on frame 420, and
no arbitration downstream can invent the missing box; the
mesh's deck defeats both automatic measurement routes (the
box footprint merges surfaces, the outline footprint's
plane fit does not converge over its holes); and the
keyboard's mesh outline span is only good to about
10 percent. The automatic path's proven ground is unchanged:
the two LiDAR proof frames, accepted at -0.20 and +0.21
percent with both objects retained.


## Hole-tolerant corner sampling, and the pipeline mesh re-measured (iteration 22)

Iteration 21 recorded the pipeline mesh's outline route failing
because "the plane fit's SVD does not converge over the mesh's
holed, lumpy deck samples". Measured precisely, that sentence is
wrong about which fit fails, and the correction matters:

* The footprint plane fit fits a grid of bilinear samples from
  inside the outline, finite-filtered before the fit. On this
  mesh case 344 of the 441 grid samples survive, and the fit's
  singular values are 113 / 45 / 14 -- well conditioned. The
  plane fit never had a convergence problem.
* The failing call is the warp analysis's least-squares fit,
  and its design matrix is poisoned upstream: the detected
  outline's corner 1, at (462.7, 1014.7) in the rendered map,
  has a valid centre pixel but two of its four bilinear
  neighbours are mesh holes (NaN), so the bilinear corner
  sample is NaN. The corner points build the in-plane axes, so
  every projected coordinate is NaN and the least-squares call
  raises "SVD did not converge in Linear Least Squares". The
  nearest finite pixel to that corner is 0.80 px away.
* The hand-picked quad has the same property (its corner at
  [402, 412] also has a NaN bilinear sample). The hand-picked
  route survived only because the packaged workflow's shrink
  ladder moves the corners inward until they sample cleanly.

### The repair

Corner sampling on the point-map footprint routes (rectangle
and polygon) now goes through a hole-tolerant sampler: the
bilinear sample is used whenever it is finite -- every
measurement that succeeded before is computed from exactly the
same points -- and only when it is not, the nearest finite
pixel of the sample's own bilinear cell substitutes its point
(a bilinear sample is poisoned by any hole in its 2x2 cell: a
NaN neighbour contributes NaN even at zero weight, which is
also why an exactly-on-pixel corner over a hole edge failed).
The substitution is reported on the measurement as
`corner_substitutions` (corner index and distance in pixels);
a corner whose whole cell is holes raises with that reason
named. The repair is deliberately confined to the corner's
own cell, and that confinement is measured: the hand-picked
outline at zero shrink has a corner whose own pixel is a hole
and whose nearest finite pixel is 3.0 px away, and repairing
across that patch reads spans of 27.61 / 28.48 where the
shrink ladder's clean-corner measurement reads 27.04 /
20.04 -- so a corner over a hole patch still fails, and
callers that shrink an outline until its corners sample
cleanly keep their meaning. The workflow's shrink ladder
prefers a clean measurement: a step that succeeds only with a
substitution is kept as the fallback while the ladder keeps
climbing, and is returned only when no step measures cleanly.
The packaged hand-picked pipeline case is unchanged to the
digit under the repair: shrink 0.02 on both rulers, spans
27.038 / 20.041 (rectangle) and 26.562 / 21.873 / 26.249 /
20.529 (polygon), scale 0.0113113 m per unit.

### The pipeline mesh, re-run with the repair

The laptop's true-box outline footprint now measures: spans
10.47 / 25.57 units, the corner-1 substitution recorded at
0.80 px, and the hollow / wrong-plane diagnostic clear
(residual ratio 0.037 against the 0.04 threshold). The attempt
is nevertheless blocked, on two measured grounds:

* The detected outline is flagged truncated at the frame
  edge, so its long extent is only a lower bound and cannot
  carry the laptop's width dimension.
* Underneath that, the spans are not the deck. Read as the
  laptop, they imply 0.01223 m per unit from the long span
  and 0.02115 from the short -- a self-disagreement of 0.548
  in log space against the 0.20 ceiling the iteration-21 gate
  enforces. The detected quad's own outline, projected into
  its fitted plane's coordinates, measures 8.7 x 33.3 units:
  the line selection merged the deck with a neighbouring
  surface into a sliver, and no extent read from it is the
  laptop's 27.0 x 20.0.

The keyboard is unchanged: one observation through its own
colour outline (depth span 10.692 units, implied scale
0.01261, +9.8 percent against the trajectory reference), and
its full-frame second candidate now fails its outline attempt
with the bounded fallback's reason (a corner whose bilinear
neighbour pixels are all holes). The automatic verdict on the
mesh is
still rejected -- one usable ruler, two needed -- no scaled
PLY is written, and the hand-picked packaged workflow remains
the pipeline route.

### The suspect-gate question, settled

Iteration 21 raised whether the box route's suspect threshold
(0.04) should stay a hard gate for mesh inputs, since the
hand-picked route accepts this mesh with the flag at 0.058.
Measured directly: with the gate notionally advisory, the box
route on the laptop's true box would contribute its merged
spans, 37.40 / 36.98 units against the hand-measured
27.04 / 20.04 -- implied scales of 0.00836 and 0.00598 m per
unit, -27 and -48 percent against the trajectory reference,
and a self-disagreement of 0.33 that the iteration-21 gate
also rejects. The suspect flag is not the binding constraint
on the box route here; the box region merges the deck with
the surfaces around it, and its spans are the merged region's
whatever the flag says. The hand-picked route's acceptance of
the same mesh is a different measurement (a tight outline,
shrunk until its corners are clean), not evidence that the
box route's flag is miscalibrated. The gate stays a hard gate
for the box route on every input kind, and the outline route
is not blocked by it either (its reading on the true-box
outline is 0.037, clear). No gate changed in this iteration.

What remains open, plainly: the pipeline mesh still has no
automatic solve -- the detector's outline there is not the
deck, and the routes that could arbitrate a better outline do
not exist yet; frame 420's touching objects still defeat
detection; and the keyboard's mesh outline span is still only
good to about 10 percent. The automatic path's proven ground
is unchanged: the two LiDAR proof frames, accepted at -0.20
and +0.21 percent with both objects retained.

## Measurement-arbitrated outline selection (iteration 23)

Iteration 22 closed with the outline selection named as the
pipeline mesh's remaining defect: on the run's photograph the
fixed rules return a sliver, not the deck. This iteration
diagnosed that segment field, then replaced the single-quad
selection with candidate generation plus measurement
arbitration.

### The segment field on the pipeline photograph

Inside the laptop's true detector box ([389, 291, 881, 1022]
on frame_000246.jpg), the line detector returns 724 segments,
72 of them long enough to consider. Grouped along the dominant
long direction (81.3 degrees), the long-edge groups are:

| group | offset | total length | what it is |
|---|---|---|---|
| L7 | -300 | 3138 px | the deck's hinge-side edge merged with the screen's bezel edge (nearly collinear, chained into one group) |
| L1 | -537 | 1025 px | an interior line: the keyboard well's right boundary |
| L0 | -710 | 748 px | the deck's true right long edge (its six segments tile the hand edge cleanly) |
| L6 | -360 | 466 px | a line just inside the hinge-side edge |
| L2-L5 | -496..-394 | 400..94 px | interior fan lines |

The end-edge groups: the near (front) edge's group is the
strongest at 1072 px but is merged with the desk's front edge
(its fitted line sits about 25 px low at the left end); the
deck's far edge has no group of its own -- its support is
split between a group of 413 px lying about 35 px inside the
deck (the hinge strip line) and a group of 141 px on the
deck's own line whose offset sits 62 px outside the
selection's end tolerance.

The fixed rules picked the sliver for two stated reasons.
First, the merged hinge-side group's 3138 px sets the
30-percent qualifying floor at 941 px, which discards the
deck's true right edge (748 px), while the interior line
(1025 px) qualifies and, as the outermost qualifying group on
its side, becomes the second long edge -- the sliver is the
strip between that interior line and the merged group.
Second, the far end is declared missing (truncated) because
neither of the deck's far-edge groups reaches half the merged
front group's length (413 and 141 against a 536 threshold),
even though the deck does not leave the frame.

### Candidate generation and arbitration

The selection now generates candidates (at most 9 per box).
Candidate 0 is always the incumbent construction, unchanged.
Alternatives come from long-edge groups down to 20 percent of
the strongest group's length (the true edge sits at 24
percent), paired under the incumbent's own separation
plausibility window, strongest pairs first; for each pair the
far end is tried in the order: the incumbent's second end if
it has one, the far-side groups nearest that side's extreme
(down to 10 percent of the strongest end group; the on-line
far group sits at 13 percent), then truncated. The near end
stays the incumbent's end group. The generation is pure
segment logic in the detector-side runner, testable in the
repository environment; the runner returns the candidate list
alongside the incumbent result, and `ruler_detect_outline`
passes it through.

Arbitration happens in `auto_solve_rulers`, which has the
point map and the object's stated sizes: every candidate is
measured, and the winner is ranked by (1) the implied-scale
spread between the object's own dimensions (the iteration-21
measure), (2) agreement with the contributing objects' scale
when an anchor exists, (3) the footprint's on-plane support
distribution (the emptiest of eight bins along each span;
recorded on every rectangle footprint as
`support_min_share_a/b`), and (4) generation order. The
existing gates (suspect outline, truncation, the spread
ceiling) then judge the winner exactly as they judged the
single outline before. Support distribution is recorded but
decided nothing on the measured cases: on this lumpy mesh the
sliver's support profile is more even than the hand outline's
(axis minima 0.065/0.029 against 0.029/0.005) -- self-
consistency is the discriminator that separates them (0.548
against 0.12), and the ranking says so by construction.

One eligibility rule runs before the ranking, and it was
forced by a measured failure of the first cut: a candidate
whose quad lies (nearly) wholly inside the incumbent outline
is a sub-region of the incumbent's object -- an interior
rectangle bounded by texture lines -- not an alternative
outline of it, and it does not take part in the arbitration
(threshold: 90 percent of the candidate's area covered by the
incumbent's quad). On the photograph's other laptop box --
the external keyboard's box, which the laptop prompt also
returns -- every generated candidate is 100 percent covered by
the incumbent (the board's own outline), and one of them, a
keycap-region sub-rectangle, reads implied scales spread 0.13
in log space against the laptop's stated size: inside the
self-consistency ceiling, on the wrong object's box, with no
anchor yet to contradict it. Without the rule it wins that
box's arbitration and its scale poisons the anchor for the
keyboard's own attempt; the combined solve is then stopped
only by the posterior-uncertainty gate at its threshold.
With the rule, that box's attempt falls back to the incumbent
and its truncation block, exactly as before this iteration.
On the true laptop box the deck candidates are only about 55
percent covered by the incumbent sliver -- they extend beyond
it -- so the rule leaves them rankable.

### The mesh case, re-run

The true box's candidate table (footprint spans on the
rendered mesh point map; the hand-picked outline measures
27.04 / 20.04 units on the same map):

| candidate | spans | spread | suspect | outcome |
|---|---|---|---|---|
| incumbent (interior + merged groups, truncated) | 25.57 / 10.47 | 0.548 | clear (0.035) | truncated, and self-inconsistent |
| deck, far end = hinge-strip group | 23.76 / 20.30 | 0.186 | fires (0.065) | ranked third |
| deck, far end = on-line group | 25.38 / 20.31 | 0.121 | fires (0.062) | **winner** |
| deck, truncated | 23.98 / 20.30 | -- | fires (0.065) | cannot carry the width |
| interior pair (merged group's neighbour), far = on-line | 24.75 / 15.38 | 0.132 | fires (0.066) | ranked second |

The winner's depth span (20.31) matches the hand value
(20.04) to 1.3 percent; its width span (25.38) reads 6
percent short of the hand value (27.04) for a stated reason:
the true edge's segments follow the base's front face line at
about 78.2 degrees while the deck's front edge runs at 80.7
degrees in the image, so the fitted line cuts a wedge off the
deck's corner. The winner is then blocked by the suspect
diagnostic (residual ratio 0.062 against the 0.04 threshold).
That is the mesh's known lumpiness, not the selection: the
hand-picked outline reads the same flag at 0.058 on this mesh
and is accepted only because the hand-picked route reports
the flag instead of gating on it (iteration 22 settled that
the automatic gates stay as they are). The blocking stage is
therefore now a measurement property: the selection finds the
deck, and the mesh's own diagnostic refuses it. The verdict
is unchanged -- rejected, the keyboard's single observation
only (+9.8 percent implied, as before), no scaled PLY, mesh
untouched -- and the hand-picked packaged workflow remains
the pipeline route.

### The proven ground does not move

On the LiDAR proof frames the arbitration's winners are the
incumbent outlines on every contributing attempt (corner
deltas zero): frame 250 accepts at -0.20 percent and frame
120 at +0.21 percent, posterior standard deviation 0.0232 on
both, the keyboard retained through the colour outline, its
interior candidates excluded as sub-regions of the board.
Frame 420 is unchanged: the detector's single box per prompt
generates only its incumbent, both objects report no usable
candidate, the verdict is rejected.

What remains open, plainly: the pipeline mesh still has no
automatic solve -- the outline now measures the deck, and the
suspect diagnostic is the block, which is the reconstruction
quality speaking; the width read on the winning deck outline
is 6 percent short for the front-face-line reason above;
frame 420's touching objects still defeat detection; the
keyboard's mesh outline span is still only good to about 10
percent; and the candidate generation's floors (20 percent
long groups, 10 percent end groups, the 90 percent
containment threshold) are set from this photograph's segment
field plus the synthetic fixtures, not from a broad survey.

## Multi-frame automatic solving on the pipeline mesh (iteration 24)

Everything automatic before this iteration ran on one frame.
The pipeline mesh's block, as iteration 23 left it, is the
suspect-outline diagnostic on an outline that measures the
deck -- and that diagnostic is a property of the samples under
one outline from one viewpoint. A pipeline run has 98
viewpoints, so the mesh_render automatic path now tries a
deterministic spread of them: every 12th frame of the COLMAP
model order plus the specification's own frame, capped at 10
(`frame_spread_every` / `frame_spread_max` in the auto
section, or an explicit `frames` list; a model with a single
frame keeps the single-frame path, and point_map inputs are
unchanged). Each frame runs the single-frame path untouched --
same gates, same arbitration -- and the report carries a
per-frame table (detection outcome, box candidates with their
gate reasons and headline diagnostics, outline winners with
spans, self-consistency, suspect and warp diagnostics and
corner substitutions, and the observations produced).

Pooling rule, stated plainly because it decides the verdict:
repeated measurements of the same object dimension across
frames are repeated measurements of ONE ruler, not
independent rulers. They share the object's looked-up size
distribution exactly, and on one reconstruction they share
its systematic error as well. Each (object, dimension) group
is therefore combined first -- median span, at the
single-measurement span uncertainty -- and the solver counts
groups. The naive alternative is measured, not hypothetical:
feeding this mesh's nine keyboard repeats to the solver as
independent rulers accepts at 0.012604 m per unit, +9.8
percent against the trajectory reference, posterior standard
deviation 0.013, on the keyboard alone -- a confident wrong
scale, the false-consensus shape of iteration 21 returning
through repetition.

### The ten frames, measured

Laptop: no usable candidate box, no contribution, on every
frame. Keyboard: one depth observation per frame through the
colour outline, except frame 421 (nothing).

| frame | mesh coverage | laptop outcome | keyboard span |
|---|---|---|---|
| frame_000001.jpg | 0.850 | keyboard's box only; its outline truncated | 10.601 |
| frame_000061.jpg | 0.873 | keyboard's box only; its outline truncated | 10.665 |
| frame_000121.jpg | 0.898 | true box gated (suspect 0.041, spread 0.34); its outline finds too few long-edge groups | 10.702 |
| frame_000181.jpg | 0.906 | keyboard's box only; its outline truncated | 10.725 |
| frame_000241.jpg | 0.906 | true box gated (suspect 0.043, spread 0.33); deck outline winner 25.43 / 20.28, spread 0.118, **suspect 0.0624** | 10.696 |
| frame_000246.jpg | 0.906 | true box gated (suspect 0.043, spread 0.33); deck outline winner 25.38 / 20.31, spread 0.121, **suspect 0.0621** | 10.692 |
| frame_000301.jpg | 0.908 | keyboard's box only; its outline truncated | 10.706 |
| frame_000361.jpg | 0.897 | keyboard's box only; its outline truncated | 10.792 |
| frame_000421.jpg | 0.810 | both boxes fail measurement (corners in mesh holes at this angle) | -- |
| frame_000481.jpg | 0.903 | keyboard's box only; its outline attempt finds no end-edge group | 21.471 |

Three findings:

- **The suspect flag is a property of the reconstruction,
  not the viewpoint.** The two viewpoints that find the deck
  read its residual ratio at 0.0624 and 0.0621 -- the same
  value, three decimal places apart, from independent
  viewpoints -- and wherever the detector returns the true
  box, the box route reads the merged region and trips the
  same diagnostic at 0.041-0.043 with the same
  self-disagreement (0.33-0.34). No frame in the spread
  comes close to the 0.04 threshold on any laptop route.
- **Detection is the second wall.** The laptop prompt returns
  the external keyboard's box as its only candidate in 6 of
  10 frames; the true box appears in 4. Frame 421's viewpoint
  puts every candidate corner in a mesh hole.
- **The keyboard is metronomic, and that is the problem.**
  Eight of its nine spans sit between 10.60 and 10.79 units
  (implied +8.8 to +10.8 percent); the ninth (frame 481)
  reads double and the group median (10.702, implied +9.7
  percent) is unmoved by it. The consistency is the
  reconstruction's systematic error repeating, not independent
  confirmation -- which is exactly why the repeats count once.

The pooled solve therefore holds exactly one ruler and the
verdict is **rejected** ("only 1 usable ruler(s); need at
least 2"), no scaled PLY written, the mesh verified
unchanged. The full default spread takes 219 seconds end to
end in the packaged workflow (about 22 seconds per frame:
10 rendering, 5 detection, 7 measurement and arbitration);
the gated workflow test states a reduced spread (every 24th
frame plus the primary, 6 frames, 140 seconds) and pins the
same stages there.

What remains open, plainly: the pipeline mesh still has no
automatic solve, and the multi-frame route now closes with
data -- the laptop's blocking diagnostics are uniform across
viewpoints, so no frame choice fixes them; the hand-picked
packaged workflow remains the pipeline route. Frame 420's
touching objects still defeat detection. The pooled 355 ml
can still rests on one source. A stronger reconstruction of
this scene (or a new capture) is the input that would change
the mesh numbers; the gates stay as they are.

## The suspect gate on the colour-outline route (iteration 25)

Iteration 24 closed the multi-frame route with the laptop
blocked by exactly one gate: the suspect-outline diagnostic
on the deck's outline winners. The asymmetry it exposed is
real. In the hand-picked route the flag is a report, not a
gate -- the packaged workflow accepts this same mesh with
the flag at 0.058 and produces -1.49 percent. In the
automatic path the quality gate has required not-suspect on
every route since the gate was built. Iteration 22 settled
the question for the box route (its merged spans are -27 and
-48 percent whatever the flag says); this iteration settles
it for the colour-outline route, from the measurements on
record.

### The evidence table

Every measurement in this project where the diagnostic
fired or nearly fired, with what the spans turned out to be
worth. "Spread" is the implied-scale spread between the
measurement's own dimensions, in log space, where the
measurement carries two.

| measurement | route | residual ratio | spread | outcome |
|---|---|---|---|---|
| Laptop deck, LiDAR frames 250 / 120 | hand + automatic box | 0.003, clear | 0.01-0.03 | accepted; automatic errors -0.20 / +0.21 percent |
| Cooler solid frame post | hand footprint | 0.011, clear | -- | solid part; its spans carried the cooler case |
| Cooler whole front | hand footprint | 0.115, fires | -- | wrong plane (glass front, interior behind); the flag's verdict was correct |
| Cooler vented grille band | hand footprint | 0.094, fires | -- | mixed surface; the flag's verdict was correct about the fit |
| 98-frame mesh laptop, hand-picked outline | hand footprint | 0.058, fires | about 0.13 (four rulers, +-7 percent) | accepted, -1.31 percent (test) and -1.49 percent (packaged) |
| Full-run mesh laptop, hand-picked outline | hand footprint | 0.060, fires (warp also fires) | 0.394 | accepted on the two width rulers alone, -0.52 percent; both depth rulers rejected by the solver as outliers |
| Mesh laptop, true detector box | automatic box | 0.041-0.043, fires | 0.33-0.34 | wrong: the box region merges the deck with its surroundings (implied -27 / -48 percent); repeats across frames at the same wrong values |
| Mesh deck outline winner, frames 241 / 246 | automatic outline | 0.0624 / 0.0621, fires | 0.118 / 0.121 | the deck: spans 25.43 / 20.28 and 25.38 / 20.31 against the hand outline's 27.04 / 20.04; repeats agree to 0.0016 (width) and 0.0014 (depth) in log space |
| Mesh deck, hinge-strip far end | automatic outline | 0.065, fires | 0.186 | wrong: width 12 percent short of the hand span |
| Mesh interior pair | automatic outline | 0.066, fires | 0.132 | wrong: depth implies +25 percent against the reference |
| Keycap sub-rectangle (on the keyboard's box, against the laptop's size) | automatic outline | not the blocker | 0.130 | wrong object region; excluded by the iteration-23 containment rule |
| Mesh sliver (incumbent outline) | automatic outline | 0.035, CLEAR | 0.548 | wrong; the flag never separated it -- self-consistency did |
| Keyboard, mesh frames | automatic outline | clear | -- (one dimension) | retained on every frame; implied +9.7 percent median -- the reconstruction's systematic, not a flag case |

Three readings:

- The flag alone separates nothing. Right-but-flagged
  readings reach 0.062; wrong-but-flagged readings start at
  0.094 in the hand record -- but on the automatic outline
  route the wrong candidates fire at 0.065-0.066, the same
  values as the right ones. A higher threshold would be a
  guess wearing the table's clothes.
- Self-consistency separates the outline route's cases:
  the right winners sit at 0.118-0.121, every wrong outline
  candidate at 0.130 or above. The gap is narrow (0.009 of
  log space), and this document says so plainly; it is not
  a margin anyone should lean on alone.
- Repetition is the second factor, and it is not
  sufficient either: the box route's merged region repeats
  across frames at the same wrong values. What repetition
  certifies is that the measurement is a stable property of
  the scene as reconstructed, not a one-frame accident of
  sampling -- which, combined with self-consistency, is
  exactly what the two deck winners have and every wrong
  candidate lacks.

### The rule

In the multi-frame pool only, the suspect flag does not
block a colour-outline measurement when all of these hold:

- (a) the winner's own dimensions imply scales spread at
  most 0.125 in log space
  (`OUTLINE_SUSPECT_OVERRIDE_MAX_SPREAD_LOG`);
- (b) the same object, measured by the same route, repeats
  on at least 2 frames
  (`OUTLINE_SUSPECT_OVERRIDE_MIN_FRAMES`) with every
  dimension's spans agreeing within 0.03 in log space
  (`OUTLINE_SUSPECT_OVERRIDE_MAX_REPEAT_LOG`; the deck
  winners repeat at 0.0016);
- (c) the pooled observations go through the solver's
  posterior gate and outlier rejection exactly as before.

The override is judged once, at pool level, and only for
an object that contributed nothing through any
gate-passing route. Every evaluation -- applied or
refused, with its reason -- is recorded in the report
under `outline_suspect_overrides`; an applied override
attaches its evidence to the ruler groups
(`suspect_override`), names itself in the combined
observations, and marks the per-frame table's attempts
(`suspect_overridden`). The box route is untouched
(iteration 22's settlement stands), and a single frame can
never satisfy (b): the single-frame path is unchanged,
except that a suspect-blocked attempt now records the
blocked winner in full (`suspect_blocked`) and its reason
names the missing repeat evidence.

### The mesh case, re-run

The packaged automatic workflow on the 98-frame run (the
gated test's stated spread: every 24th frame plus the
primary, 6 frames) now **accepts** -- the first automatic
solve on a pipeline reconstruction:

- The override evaluation: one object considered (the
  laptop), applied. Frames 241 and 246; spreads 0.118 and
  0.121 under the 0.125 bound; span agreement 0.0016
  (width) and 0.0014 (depth) in log space against the 0.03
  band; residual ratios 0.0624 and 0.0621, recorded, above
  the 0.04 threshold the flag answers to.
- The pool: three rulers -- the keyboard's depth (median
  of 6 frames, implied 0.01260) and the laptop's width and
  depth under the override (medians 25.404 and 20.298
  units; implied 0.01227 and 0.01089). None rejected.
- The solve: **0.012176 m per unit, posterior standard
  deviation 0.0351, +6.04 percent against the trajectory
  reference** (0.0114823). A scaled PLY is written by the
  workflow; the original mesh's hash is verified unchanged.
- Against the hand-picked packaged result (0.0113113,
  -1.49 percent, std 0.0353): the automatic scale is 7.7
  percent higher and plainly less accurate. The
  leave-one-out rows assign the pull: without the keyboard
  the solve lands at 0.011560 (+0.67 percent) -- the
  laptop's two rulers straddle the reference (width +6.9
  percent, the front-face-line shortfall of iteration 23;
  depth -5.2 percent) and average near it -- while the
  keyboard's +9.8 percent systematic on this mesh, retained
  by the solver at -0.88 sigma, draws the joint consensus
  up. The acceptance is real and the accuracy is what it
  is; the hand-picked workflow remains the more accurate
  route on this reconstruction.

The single-frame mesh case is re-run as a guard: verdict
rejected (the keyboard's one observation), the laptop's
true-box attempt carrying the `suspect_blocked` payload
(spans 25.384 / 20.312, spread 0.121, residual 0.062) and
the reason naming the repeat rule and the missing repeat
evidence.

What remains open, plainly: the automatic mesh scale is
+6 percent where the hand-picked route is -1.5 -- the gap
is the reconstruction's systematics (the keyboard's +9.8,
the width's front-face shortfall), not the gate's; frame
420's touching objects still defeat detection; the pooled
355 ml can still rests on one source; and the override's
spread bound sits in a measured gap only 0.009 wide, which
is why it never acts without the repeat condition behind
it. A stronger reconstruction of this scene (or a new
capture) remains the input that would change the numbers.

## The width shortfall is not the long-edge line (iteration 26)

Iteration 23 attributed the mesh deck winner's short width
span (25.38 units against the hand outline's 27.04) to its
front long-edge line: the segment group fits 78.0 degrees
where the hand outline's corresponding line runs at 80.7,
"so the fitted line cuts a wedge off the corner", and
iteration 25's summary repeated the attribution. This
iteration tested it directly -- a 3D-aware long-edge line
selection was the proposed build -- and the attribution
does not hold. The iteration stops at the diagnosis, by
its own stop rule: the proposed statistic does not
separate the lines, and the perturbation experiment shows
the line is not the term. No library code changed.

### The proposed statistic separates nothing

The candidate statistic was the fraction of samples along
a line that lie on the deck's fitted plane (the footprint's
own fit, tolerance about 0.51 units), on the rendered
point maps of frames 241 and 246:

- The front long-edge group (frame 246, the laptop's true
  detector box) is six segments, unanimous at 76.8 to 78.5
  degrees, fitted line 78.03 degrees, total length 748 px.
  Sampled on the point map, every segment reads on-plane
  fraction 0.00, at median distances of 4.6 to 6.1 units
  from the fitted plane.
- The other long edge's group (the merged hinge and bezel
  group, fitted line 82.77 degrees) also reads 0.00 on
  every segment (median distances 2.4 to 5.0).
- The hand outline's lines read the same: its 80.70-degree
  line's inside and outside bands read on-plane fractions
  0.000 and 0.000, identical to the winner's 77.99-degree
  line; frame 241's winner edges read 0.000 throughout.

The reason is the mesh itself: its surface is warped at
the several-unit level against any single plane (the
signed-distance field across the laptop region ramps from
-7 to +7 units against the fitted plane; the plane
residual std is about 1.4 units), so the fitted plane's
tolerance band crosses the surface in a diagonal strip
that does not run along the deck's edges. No edge line of
this deck, right or wrong, carries an on-plane signal for
a line statistic to read. A statistic that cannot separate
the hand outline's own line from the fitted one is not a
basis for a build.

### The perturbation experiment: the line is not the term

Rotating the winner quad's long edges on the rendered
point map (corners rebuilt from the unchanged end lines,
footprint re-measured at the automatic path's expand of
0.03), frame 246:

| change | long span | short span | spread |
|---|---|---|---|
| none (the winner) | 25.384 | 20.312 | 0.123 |
| front long edge +2.7 degrees (to the hand angle) | 25.440 | 20.306 | 0.121 |
| front long edge +3.5 degrees | 25.481 | 20.291 | 0.118 |
| hinge long edge +1.5 degrees (toward its hand angle) | 25.379 | 20.310 | 0.123 |

Frame 241 mirrors it (base 25.425; +2.7 degrees on the
front long edge gives 25.485). The trimmed footprint spans
are set by the on-plane point distribution inside the
outline, and a two-to-three-degree line rotation moves
them by at most 0.10 units -- about 6 percent of the
1.66-unit gap to the hand workflow reading. The wedge is
real geometry; it is a negligible term. The iteration-23
attribution is corrected here: the front-face line is
where the segments are, but it is not why the width reads
short.

### Where the gap actually sits (frame 246, measured)

- Winner outline at expand 0.03: 25.384. Hand outline at
  the same expand: 25.827. Hand outline at the packaged
  workflow's expand of 0.12: 27.042. The expand term
  (+1.21) belongs to the hand route's defaults; the winner
  quad at expand 0.12 reads 30.044 / 28.272 -- the wider
  gate admits the merged region around it -- so it is not
  available to the automatic path.
- The recoverable term is the far END edge's placement.
  The winner's far end edge sits about 25 px inside the
  deck's far edge (its segment group is an inset line;
  iteration 23 recorded that the deck's far edge has no
  segment group on its own line, its support split between
  an inset group and an on-line fragment). Shifting that
  edge outward on the winner quad: +12 px reads 25.946,
  +25 px reads 26.733 with the self-consistency spread
  tightening from 0.123 to 0.071; +40 px reaches the mesh's
  far-edge hole band and the measurement raises (a corner's
  bilinear cell is all holes). Shifting it inward degrades
  span and spread together (at -25 px: 23.503, spread
  0.200). The near end edge, by contrast, is correctly
  placed: +25 px outward inflates both spans (27.839 /
  26.524) and the spread worsens to 0.298 -- it admits the
  neighbouring surface. Frame 241 mirrors every figure
  (far edge +25 px: 26.753, spread 0.069; near edge +25 px:
  spread 0.326).

So the automatic width shortfall decomposes as: long-edge
angles at most 0.10 units; the remaining outline-placement
term concentrated in the far end edge (about +1.35 units
available at +25 px before the hole band, of which the
hand outline at equal expand realises +0.44); and the
workflow's wider expand, which only a hand-tight outline
can afford. A gated test pins the perturbation facts on
frame 246 so the attribution is not re-litigated.

What remains open, plainly: the far end edge's placement
from the point map is the next lever for the automatic
mesh accuracy -- a different mechanism from this
iteration's long-edge target, needing its own
diagnosis-first treatment (what in the point map marks
the deck's far edge, given the surface's warp, and what
stops the shift before the hole band and the screen
base). Even recovered in full it addresses the width term
only; the keyboard's +9.8 percent systematic on this mesh
(iteration 25) is untouched by it. Everything else from
iteration 25 stands: the automatic mesh solve is accepted
at +6.04 percent, the hand-picked packaged workflow
remains the more accurate route on this reconstruction,
frame 420 still defeats detection, and the pooled 355 ml
can still rests on one source.

## The far end edge has no surface break to read (iteration 27)

Iteration 26 closed by naming the far end edge's placement
as the next lever and asking what in the point map marks
the deck's far edge. This iteration ran that diagnosis --
an end-edge extension driven by surface continuation was
the proposed build -- and the answer is that nothing in
the point map marks it, by any of the strip statistics
measured. The iteration stops at the diagnosis, by its
own stop rule: the statistic does not separate an inset
end edge from a true one. No library code changed.

### The proposed statistic, and the control that decides it

The proposal: for each end edge of the winner outline,
fit a local surface to the interior band just inside the
edge, extrapolate it across the strip just outside, and
extend the edge while the strip continues the surface
(finite-sample density present, residuals at the interior
level). The deck's far edge should continue (the winner's
edge is inset by about 25 px of deck); the near edge,
correctly placed, should refuse (its strip is the
neighbouring surface).

Three forms of the statistic were measured on the
rendered point maps of frames 241 and 246, against the
winner outlines the automatic path selects there (long
spans 25.425 / 25.384):

- A single plane over the whole interior band (25 px
  deep): both edges' strips depart from it immediately --
  the near strips' median residuals run -0.54, -0.83,
  -1.03 units across the 0-12, 12-25, 25-40 px bands, the
  far strips' +0.64, +1.06, +1.55 (frame 246; frame 241
  the same). The deck's warp is several units against any
  one plane (iteration 26), so a plane is the wrong local
  model; this form separates nothing.
- Per-bin local planes (the edge split in eight along its
  length, a plane per bin): the interior profile is flat
  (median residuals within 0.08), but the outside
  profiles are smooth ramps on both edges, and the hand
  outline's near edge -- a true edge, desk beyond it --
  produces the same kind of smooth ramp (-0.20 to -0.99).
  A smooth departure is what any two distinct planes do;
  it does not certify the same surface.
- Trend extrapolation: a quadratic height field fitted
  over the interior band (residual scale about 0.27
  units), extrapolated across the strip; the strip's
  median departure from that extrapolation is the
  statistic. This is the faithful form of "the surface
  continues", and the control decides it: on frame 246
  the hand outline's far edge is the deck's true edge,
  about 25 px outside the winner's, so the two edges'
  strips sample the same physical region's two sides.

| strip band (px) | winner far (inset) | hand far (true) | winner near | hand near (true) |
|---|---|---|---|---|
| 0-5 | +0.48 | +0.48 | -0.54 | -0.52 |
| 5-10 | +0.65 | +0.61 | -0.75 | -0.70 |
| 10-15 | +0.86 | +0.79 | -0.93 | -0.89 |
| 15-20 | +1.04 | +0.96 | -1.09 | -1.08 |
| 20-25 | +1.22 | +1.14 | -1.25 | -1.29 |
| 25-30 | +1.40 | +1.31 | -1.48 | -1.60 |
| 30-35 | +1.59 | +1.50 | -1.86 | -2.33 |
| 35-40 | +1.78 | +1.69 | -2.20 | -3.38 |
| 40-45 | +1.99 | +1.88 | -2.83 | -4.37 |

(Median departure in mesh units from the interior band's
extrapolated quadratic trend, frame 246. Frame 241's
winner profiles match frame 246's to within 0.01 on the
far edge and 0.36 on the near.)

The inset far edge and the true far edge read the same
profile to within 0.11 units in every band, densities
alike (0.55 to 0.77 across the winner's bands, no
collapse anywhere within 45 px; the hand edge's first
band dips to 0.35, its remaining bands read 0.48 to
0.77); the two near edges likewise share a profile. The reason
is the reconstruction: the mesh renders deck and hinge
as one continuous warped surface, so the surface rises
smoothly through the winner's edge and through the true
edge alike. The deck's far boundary is a feature of the
colour image (the hinge line the hand outline was picked
on); in the point map it is not a surface event -- no
break, no density cliff, no trend change at either edge.
An extension rule driven by surface continuation would
therefore extend nothing on this mesh: it refuses the
near edge, correctly, and the far edge with it, because
by every strip statistic measured the far edge's strip
departs from the deck's local trend exactly as a true
edge's strip does.

### What this does and does not change

Iteration 26's perturbation facts stand untouched: the
+25 px outward shift of the winner's far edge recovers
about 1.35 units of long span and tightens the spread,
and the near edge's shift degrades both. What this
iteration rules out is the local-continuation
explanation of that recovery: the strip the shift adds
is not deck surface continuing the local trend (it
departs from the trend by +0.5 units within 5 px, like
the true edge's strip); the recovery runs through the
footprint's own global fit and on-plane selection over
the enlarged region, whose tolerance is loose against
the whole deck's warp in a way no 25 px band's local
model is. A gated test pins the strip profiles on frames
246 and 241 so the attribution is not re-litigated.

What remains open, plainly: the far end edge's placement
is not recoverable from the point map's local surface
behaviour on this reconstruction. A future route would
have to work from the colour image (where the boundary
exists) or from a criterion referenced to the footprint's
global fit rather than the local band -- and iteration
26's near-edge perturbation is the standing warning for
the second kind: a shift chosen by the measurement's own
response has no surface signal to stop it at the true
edge on the near side. Everything else from iterations
25 and 26 stands: the automatic mesh solve is accepted
at +6.04 percent with the keyboard's +9.8 percent
systematic its larger term, the hand-picked packaged
workflow remains the more accurate route on this
reconstruction, frame 420 still defeats detection, and
the pooled 355 ml can still rests on one source.

## The far end edge is already on the image boundary (iteration 28)

Iteration 27 closed the point-map side of the far end
edge's placement and named the colour image as the
remaining route: the deck's far boundary exists in the
photograph, but iteration 23 recorded that it has no LSD
segment group on its own line, so the selection never
sees it as an edge.  The proposed build was an end-edge
relocation driven by an image gradient-ridge scan: scan
outward from the winner outline's far end edge along its
normal, profile the boundary strength, and relocate the
edge to a ridge at a positive offset.  Measured on frames
246 and 241, there is no such ridge: the winner's far
edge already sits on the boundary, and the scan's stop
rule (no separating criterion, no build) applies.  No
library code changed.

### The scan and its controls

For each end edge, offsets from -10 to +50 px along the
edge's outward normal; at each offset, two statistics
along the line parallel to the edge (inset 8 percent at
each end): the mean Sobel gradient magnitude on the line,
and a two-sided intensity step (the absolute difference
of the mean intensities in the bands 2-6 px inside and
2-6 px outside the line, divided by their mean).  The
winner outlines are the automatic path's own selections
on the two frames (long spans 25.38 / 25.43 units, as
iterations 23-27 measured them).  Controls: the winner's
near end edge, scanned the same way; an interior line
(the far edge shifted to the quad's centroid) on frame
246; and the hand outline's far edge on frame 246, the
control the proposal expected to sit on the ridge.

### What the profiles show

The winner's far end edge, both frames (gradient at
offset 0, background elsewhere in the window 4 to 14):

| offset (px) | -4 | -2 | 0 | +2 | +10 | +25 | +40 | +50 |
|---|---|---|---|---|---|---|---|---|
| gradient, frame 246 | 2.1 | 6.6 | **29.4** | 10.4 | 8.1 | 9.5 | 12.4 | 12.1 |
| gradient, frame 241 | 2.2 | 6.9 | **29.7** | 9.7 | 8.6 | 8.8 | 12.7 | 12.0 |
| step, frame 246 | 0.17 | 0.33 | **0.36** | 0.28 | 0.09 | 0.01 | 0.05 | 0.00 |
| step, frame 241 | 0.18 | 0.33 | **0.36** | 0.28 | 0.09 | 0.01 | 0.06 | 0.01 |

The edge sits on the deck's visible far boundary -- the
base's aluminium side against the dark desk mat -- with
the window's only sharp gradient peak and its only
strong intensity step, both at offset 0.  From +4 px on,
the step is at most 0.11 and the gradient is background;
at +25 px, where iteration 26's point-map shift recovers
span, both statistics read background (gradient about
9, step about 0.00 to 0.02).  Per third of the edge the
same holds (peaks at offset 0 of 31.8 / 22.6 / 33.7 on
frame 246, 31.4 / 23.1 / 33.8 on frame 241; at +20 to
+30 px every third reads background), so no partial
ridge hides in the full-edge average.  The only other
feature in the window is a rise at +42 to +50 px in the
middle third only (gradient about 23) -- a cable lying
on the desk behind the laptop, beyond the hole-band
limit iteration 26 measured, spanning a third of the
edge; no edge criterion could use it.

The controls:

- The winner's near end edge carries only its own soft
  boundary (gradient at most 10.1 / 11.4 anywhere in the
  window, step at most 0.26 / 0.28 peaking at +3 to
  +5 px) -- no ridge at a positive offset, and nothing
  comparable to the far edge's peak.
- The interior line reads diffuse deck texture:
  gradient at most 14.2 with no sharp peak, step at
  most 0.14.
- The hand outline's far edge sits on no ridge at all:
  gradient 6.3 at its own position, step 0.07.  Relative
  to the winner's far line, its corners lie at +18.3 and
  -26.6 px -- the hand line is rotated about 6 degrees
  against the winner's and crosses it, so it is not an
  outward shift of the winner's edge and cannot serve as
  the relocation target the proposal imagined.  It was
  picked on the rendered point map (iteration 6), where
  the surface the mesh renders extends past the image
  silhouette; it does not follow the image boundary.

### What this closes

The far end edge's placement is now closed from every
side the project has approached it.  The long-edge line
is not the term (iteration 26); the point map carries
no surface break at the deck's far edge (iteration 27);
and the colour image has no boundary beyond the one the
winner's edge already sits on (this iteration).  What
iteration 26's +25 px shift recovers is surface the
mesh renders past the image silhouette of the base --
real surface in the point map, bounded by the far-edge
hole band, but marked by no line in the photograph, so
no image-driven relocation can find where it ends.  A
relocation rule keyed to a strong ridge at a positive
offset would fire nowhere on these frames; keyed to the
ridge at offset 0, it would move nothing.  The automatic
width shortfall on this mesh therefore stands where
iterations 25-27 left it: the expand term the hand route
alone can afford, the rendered surface past the
silhouette, and the keyboard's +9.8 percent systematic
as the solve's larger term.  A gated test pins the scan
profiles on both frames so the attribution is not
re-litigated.

Everything else stands as at iteration 27: the
automatic mesh solve is accepted at +6.04 percent, the
hand-picked packaged workflow remains the more accurate
route on this reconstruction, frame 420 still defeats
detection, and the pooled 355 ml can still rests on one
source.


## Automatic solving for PLY point clouds (iteration 29)

Since iteration 17 the automatic path has covered
point-map-shaped inputs only: a `ply_points` specification
could not carry an `auto` section, because a bare point
cloud has no image to detect rulers in. But a cloud that
comes out of a pipeline run does have an image -- the run's
frames, with their COLMAP cameras. This iteration closes
that gap: a `ply_points` input that also names `sparse_dir`
and `frame` (the same fields a `mesh_render` input carries)
may use `auto`; the cloud is projected through the frame's
camera into a point map (`render_cloud_point_map`), and the
existing automatic path -- detection on the frame's
photograph, box route, outline fallback, arbitration,
gates, the multi-frame pool -- runs on the projection
unchanged. A cloud without the camera still rejects with
the iteration-17 reason. The projection is a point-map
builder, nothing more: no measurement logic is duplicated
or cloud-specific downstream, and every report records the
provenance (`input.render.source` is
`"ply_points projection"`, with the splat radius and the
coverage, per frame in the multi-frame table), so a
projected map is never confused with a sensor map or a
mesh render.

### The obstacle, measured first

Projecting points gives a sparse map. On the pipeline
run's own mesh treated as a cloud (300,657 vertices through
frame 246's camera, a 1934 x 1445 grid; the mesh render of
the same frame covers 0.906 and its hand-outline spans are
27.04 / 20.04 units), with each point drawn as a disc of
the stated radius under z-buffering:

| splat radius | Coverage | Hand spans (frame 246) | Hand spans (frame 241) |
|---|---|---|---|
| 0 (raw) | 0.063 | footprint cannot fit a plane | -- |
| 1 | 0.240 | 28.88 / 26.71 (depth +33%) | -- |
| 2 | 0.448 | 27.50 / 26.09 (depth +30%) | -- |
| 3 | 0.665 | 27.46 / 20.41 (+1.6% / +1.8%) | 27.37 / 21.65 (depth +8.1%) |
| 4 | 0.801 | 27.51 / 20.79 (+1.7% / +3.7%) | 27.28 / 20.11 (+1.4% / +0.4%) |
| 5 | 0.899 | 27.58 / 20.71 | 27.58 / 20.71 |
| 6 | 0.935 | 27.52 / 20.63 | 27.47 / 20.02 |

At radii 1-2 the map is too sparse: the footprint's
on-plane selection reaches past the deck's edge and the
depth span reads a third long. Radius 3 is faithful on
frame 246 but reads frame 241's depth 8 percent long;
radius 4 holds both frames within +0.4 to +3.7 percent of
the mesh render's readings, and larger radii gain
coverage without gaining fidelity (the discs bridge
edges). Radius 4 is the shipped default
(`CLOUD_SPLAT_RADIUS_PX`); a specification may override it
with the input's `splat_radius` (a non-negative integer).

### The specification

```json
{
  "scene": "lidar desk, 98-frame pipeline run (PLY cloud)",
  "input": {
    "kind": "ply_points",
    "path": "/path/to/run/output/geometry/high_quality_mesh.ply",
    "sparse_dir": "/path/to/run/work/scene_undistorted/sparse/0",
    "frame": "frame_000246.jpg"
  },
  "auto": {
    "image": "/path/to/capture/rgb/frame_000246.jpg",
    "objects": ["... the usual per-object form ..."]
  }
}
```

The frame spread, `image_dir`, and the solve options work
exactly as for `mesh_render`; the scaled PLY is written on
an accepted verdict (the input cloud, scaled), and the
original is never modified.

### The proof: the pipeline mesh as a cloud

The run's TSDF mesh PLY, vertices only, through the
packaged workflow:

- Single frame (frame 246): the mesh_render single-frame
  stages reproduce. The laptop's outline winner measures
  and is suspect-blocked with the payload recorded --
  spans 25.38 / 19.92 against the mesh render's
  25.38 / 20.31, spread 0.102 against 0.121, residual
  0.061 against 0.062 (the depth term is the projection's
  sparsity). The keyboard contributes exactly one
  observation (10.793 against the mesh render's 10.692).
  Verdict rejected, no scaled PLY, original unchanged.
- Multi-frame (the gated test's stated spread of six
  frames): ACCEPTED at 0.012131 m per unit, +5.65 percent
  against the trajectory reference, posterior std 0.0318
  -- against the mesh render's own acceptance at
  0.012176 (+6.04 percent), a -0.4 percent difference. The
  decomposition is the measured one: the laptop's depth
  median reads 19.88 against the mesh render's 20.30 (the
  sparsity term above, pulling the scale up), partly
  offset by the keyboard contributing on three frames
  instead of six. The same three rulers are used, the
  iteration-25 override applies on the same two frames
  with the same evidence recorded, a scaled PLY is
  written, and the original mesh's hash is unchanged.

Two gated tests pin both cases beside their mesh_render
twins; offline tests pin the projection itself (z-buffer
order, coverage, footprint spans on a synthetic cloud) and
the specification validation (the camera-less rejection is
unchanged; `splat_radius` is validated).

What this does not change: the hand-picked `ply_points`
route is untouched, a Gaussian splat PLY remains what
iteration 7 measured it to be (its vertices are not a
surface; a cloud projection of one would inherit that),
and the remaining shortfalls stand as at iteration 28 --
the pooled 355 ml can rests on one source, frame 420
defeats detection, and no second capture exists.

## Frame 420: the objects separate in the image, not in the depth map (iteration 30)

Frame 420 was the last scene with no automatic solve: the
detector returns one box (the keyboard's) for both prompts,
the box route's cross-pairing was the iteration-21 false
consensus, and the colour-outline route's quadrilateral
merges the keyboard with the touching laptop's deck. This
iteration asked whether a third outline source --
segmentation masks -- separates the two touching objects.
The answer is a diagnosis, and it closes the frame-420
question: the objects separate cleanly in the image, by
rephrased detection and by masks, and the keyboard measures
to standard from its mask; the laptop base does not measure
from this frame at all, by any route, the hand-picked route
included, because this frame's depth map renders the base
11 to 18 percent large. No route is wired. The frame-420
gated test keeps pinning the honest rejection, now with the
blocker named as the frame's depth data rather than
detection.

### The detector sweep: boxes separate, box measurements do not

Twelve prompts (eight laptop phrasings, four keyboard
phrasings) at box thresholds 0.25 / 0.20 / 0.15 / 0.10 on
frame 420 (284 boxes recorded). The shipped configuration
("laptop", 0.25) returns only the keyboard's box, as
iteration 21 pinned. But the laptop base's box does exist
in the detector's answer:

| Prompt | Threshold | Laptop box (image px) | Score | IoU vs hand box |
|---|---|---|---|---|
| notebook computer | 0.25 | [702, 397, 1338, 1395] | 0.262 | 0.808 |
| MacBook | 0.25 | [697, 396, 1336, 1394] | 0.260 | 0.811 |
| laptop | 0.20 | [706, 398, 1337, 1393] | 0.231 | 0.804 |

Thresholds 0.15 and 0.10 add only noise boxes. Rephrasing
therefore separates the objects as rectangles. It does not
separate them as measurements: the box route on the
redetected laptop box reads span_long 0.4838 m and
span_short 0.2696 m against the true 0.3127 / 0.2212 m,
with coverage support 0.035 on the long axis and an
implied-scale spread of 0.238, over the 0.20 self-consistency
ceiling -- the box's single-plane fit still merges the
base with the touching keyboard, exactly as the shipped
keyboard box does on this frame (spread 0.379, the
iteration-21 contamination). A separated rectangle whose
measurement merges is not a separated ruler, so the sweep
alone changes nothing downstream; its boxes are, however,
what prompts the segmenter below.

### The segmenter and the masks

Segmenter: facebook/sam-vit-base (Segment Anything Model,
ViT-Base), about 1.13 GB across formats in the local cache;
licence: the SAM licence. It lives in the detector
environment only, like the detector and the line segment
detector before it. Prompt strategy: one box prompt per
object (the shipped keyboard box; the redetected laptop
box), three multimask proposals per box, and a grid of
point prompts over the frame as a cross-check. Scored
against the hand-picked outlines:

| Object | Best box-prompt mask IoU | Predicted IoU | Grid best IoU |
|---|---|---|---|
| keyboard | 0.886 | 0.971 | 0.910 |
| laptop base | 0.816 | 0.907 | 0.769 |

The viewed overlays confirm the numbers: the best keyboard
mask covers exactly the external keyboard, and the best
laptop mask covers exactly the laptop base -- not the
screen, not the keyboard. One caution is recorded for any
future wiring: ranking proposals by the segmenter's own
predicted IoU picks the wrong laptop mask (a sub-part,
predicted 0.925, true IoU 0.482) over the whole-base mask
(predicted 0.907, true IoU 0.816), so mask proposals would
need the same measurement arbitration as outline
candidates. Simplified to quadrilaterals, the best masks
deviate from their mask boundaries by at most 57.0 px
(keyboard, mean 20.7) and 39.3 px (laptop base, mean 5.5).

### The footprints: the keyboard measures, the laptop cannot

Each best mask, as a simplified quadrilateral through the
existing rectangle footprint on frame 420's metric point
map (true sizes: keyboard 0.4338 / 0.1348 m, laptop base
0.3127 / 0.2212 m):

| Route | Keyboard long / short | Laptop long / short |
|---|---|---|
| mask quadrilateral | 0.4380 (+0.96%) / 0.1329 (-1.38%) | 0.3568 (+14.11%) / 0.2460 (+11.21%) |
| mask polygon (all simplification levels) | +0.35% / +1.22% at the best level | long axis +14 to +16% at every level |
| mask as region (principal-axis extents) | 0.4514 (+4.05%) / 0.1284 (-4.77%), spread 0.089 | 0.3680 (+17.67%) / 0.2557 (+15.58%), spread 0.018 |
| hand-picked quadrilateral (control) | 0.4313 / 0.1329-0.1347 (iteration 14) | spans 0.370 / 0.357 / 0.239 / 0.238; corner distances +11% / +15% / +11% / -16% |

The keyboard's mask quadrilateral matches the iteration-14
hand measurements on this frame (width 0.4313 m; depth
0.1329 m trimmed, 0.1347 m coverage-supported) to within
1.6 percent, suspect flag clear, coverage support
0.818 / 0.693: the mask route clears the bar for the
keyboard. The laptop fails it under every route, and the
control row is the decisive evidence: a hand-picked
quadrilateral on the same point map reads the same
inflation, so the defect is not in any outline. The same
laptop reads within 1 percent on frames 250 and 120 of the
same capture, and the keyboard reads within 1.4 percent on
this frame's map, so the map is not globally wrong: at
this frame's grazing viewpoint the deck's fitted plane
residual is 1.1 mm -- the depth renders the base as a
clean, coherent, oversized surface, and no outline source
can recover a size the depth data does not contain.

Wiring the mask route anyway would hand the solver a sound
keyboard ruler and a laptop ruler about 0.15 of log space
away from it; the posterior gate would reject the frame, as
designed, and the route's only live effect would be a
differently worded rejection bought with a segmenter
dependency in the automatic path. It is therefore not
shipped, and the redetected phrasings are not wired either:
their box measurements merge (above), so they too would
only reword the rejection. What would change the answer is
a frame of this scene where the base is seen less obliquely
-- frames 250 and 120 already solve -- or depth data on
this surface that is faithful at this angle.

The remaining shortfalls stand as at iteration 29, with
frame 420 recharacterised: the pooled 355 ml can rests on
one source, no second capture exists, and frame 420's
blocker is its depth data at this viewpoint, not detection
and not segmentation, both of which now separate its
objects in the image.
