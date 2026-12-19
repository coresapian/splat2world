# splat2world: TSDF voxel-scope iteration 4 - detector concentration fix attempt: band-normalised clustering, profile repairs, and four measured variants (RESULTS14)

Date: 2026-12-01 (America/Denver). Iteration 4 on the user's order
"Fix all", aimed at the one fixable item on RESULTS13's "What binds
now" list: **detector concentration**. The mesh is a fixed input
(the scoped3 cleaned mesh, voxel 0.01495, 1,111,137 verts; not
refused, not refusioned), the crop and target are RESULTS13's,
reused unchanged (no `full5_crop.py`; the full5 target's vertex
array is byte-identical to full4's, verified). The base ring was
not re-chased (RESULTS13 section E proved it absent from the splat
itself; ceiling on this data is 5 of 6) and the residual acceptance
stayed **0.04 in every detector and every variant** - no gate was
loosened.

Headlines: the fix was built and measured four different ways, and
**the completeness score does not move: 2 of 6, verdict FALLBACK.**
That is now a characterised result, not an untested one. Amendment
E (band-normalised clustering) works exactly as designed - it
recovers 20 accepted circles the global bar never sees, including
clean fits in every quiet band - but none of them is one of the
three missing edges, and the missing edges fail for reasons that
are in the mesh, not in the thresholds:

- the slab top rim's sharp ridge in (r, z) is ~0.3 wide in r, so
  every point fit of it, under six detector variants, centres at
  r 2.62-2.69 (0.11-0.18 inside the true rim) and fails the
  residual at **0.0433-0.0518**;
- the slab underside corner produces almost no sharp midpoints at
  its own location at any smoothing scale (histogram cells of
  0-7 at the standard k=25), and its height band is coplanar with
  the ground surface, so no profile extent rule can separate it;
- the core top inner rim has **zero** sharp midpoints at
  r 0.45-0.55 in the core-top height band at smoothing k = 8, 15
  and 25 alike: the core top surface passes through the expected
  point (2,590 support verts) with no break - z_p99 varies
  smoothly 0.909 -> 0.919 across it. The one sharp circle the new
  detector finds on the core top, (0.348, 0.866, residual 0.0176),
  is the **central boss base**, a different feature, and was not
  counted.

No cage was built. The two fitted edges are the same two as
RESULTS13, fitted by the same unchanged global detector.

---

## What was measured before designing (full5_explore.py)

Sharp midpoints recomputed identically to full4 (smoothing k=25,
21,755 edges >= 15 deg) and tabulated against the three missing
edges:

| expected edge | sharp midpoints within +-0.10 (r and z) | best single 0.05 cell | global peak bar |
|---|---|---|---|
| slab top rim (2.80, 0.134) | ~968 in +-0.10 window (test2 box) | 106 | 111 |
| slab underside rim (2.742, -0.021) | 91 in +-0.10 window | 46 | 111 |
| core top inner rim (0.497, 0.869) | 57 in +-0.10 window | 50 | 111 |

Per-height-band sharp totals show the drowning mechanism
directly: the formwork band z 0.30-0.45 holds **10,049** of the
21,755 sharp edges, against 1,834 in the slab-top band
(z 0.00-0.15), 936 in the underside band (z -0.15-0.00) and 151
in the core-top band (z 0.75-0.90). One global bar priced in the
formwork's texture is a bar the quiet bands cannot reach.

## Fix E: band-normalised clustering (recorded spec amendment)

**Amendment E.** Clustering also runs separately within each
0.15-tall z-band (3 histogram rows), with amendment D's formula
and floors but S replaced by the band's own sharp-edge count:
`threshold = max(floor, round(base * S_band / S_smoke))`, floors
peak 20 / support 50 / circle 50. The circle-fit refine rules are
the global ones (the median-trim guard is the band's circle floor
instead of the global 200, since band clusters are smaller by
construction). The residual acceptance (median <= 0.04) does not
scale. Bookkeeping is recorded under both rules in
`full5_detect.json` (`clustering_*` for D, `band_amendment` for E).

**Result.** 25 band candidates, **20 accepted** - against the
global pass's 5 candidates / 2 accepted on the same midpoints.
The detector now finds real, residual-passing edges in every
quiet band (examples: (2.7446, -0.2738, res 0.0318) in the pit
band, (2.4773, 0.0896, res 0.0114), (0.348, 0.866, res 0.0176),
(3.1104, 0.3859, res 0.0227)). As a detector, amendment E is a
genuine improvement and it is kept. It changes no completeness
verdict, for the per-edge reasons below.

## Fix F: profile repairs (harness only, both recorded, both fail)

- **F1, low-envelope slab rule.** Counts only verts in the
  slab-top band (z 0.08-0.19) per radial bin and applies the
  iter3 50%-of-interior-median extent rule to those counts.
  Result: radius **3.20** (interior median 1,714). The band's
  counts decline gradually past the rim (3,055 at r 2.70 ->
  720 at r 3.20) instead of ending, because the rim is rounded
  in the mesh and the band also catches neighbouring surfaces.
- **F2, core-top-band density rule.** First radial bin whose
  core-top band (z 0.82-0.93) density per unit annulus area
  reaches 50% of the r 0.55-0.70 reference (7,606), sustained
  3 bins. Result: radius **0.20** - the density is already above
  half the reference at the innermost bin (5,475 at r 0.20):
  the band is populated at every radius by the boss and the
  sloping core top, so no inner-rim crossing exists to find.
- The unmodified iter3 profile is unchanged in the same run:
  slab rule saturates at 3.05 / z 0.589 again; core rim cliff
  at r 0.950, step 0.705 (the fitted core outer rim).

## Variant experiments (all measured, none adopted)

Scripts `full5_test2.py`, `full5_test3.py`, `full5_test4.py`;
full numbers in their logs on the GPU workstation.

1. **Peak-cell-only band fits** (test2): fitting only the
   midpoints inside a cluster's own peak cells instead of its
   bounding box. Slab top cluster: (2.663, 0.1407), n 535,
   residual **0.0433** - rejected. Formwork main cluster also
   stays rejected (0.0454-0.0471 in both fit styles).
2. **Finer histogram bins, 0.025** (test3 A): slab top
   (2.694, 0.1393), residual **0.0495** - rejected. Finer bins
   split other clusters cleanly but the slab ridge does not
   narrow: it is wide in the data, not in the binning.
3. **Reduced smoothing, k=8 and k=15** (test3 B), the test of
   whether k=25 diffusion blurs the slab's two corners (slab
   thickness 0.155, ~11 edges) into one ridge:
   - slab top: k=8 cluster (2.625, 0.1456) res **0.0502**;
     k=15 (2.650, 0.1415) res **0.0518** - both rejected, both
     centred further inside the rim than k=25.
   - slab underside: at its own location, window counts stay
     diffuse (k=8: 513 in +-0.10 but only 45 in +-0.05; k=15:
     111 / 6). The only rim-region fits are merged rim-side
     lines at (2.880, 0.068, res 0.0386, k=8) and
     (2.899, 0.057, res 0.0299, k=15) - the vertical side's
     mid-line, centred 0.14-0.16 outside the expected radius
     and 0.08-0.09 above the underside point. Not the underside
     corner; not counted.
   - core inner: **0** sharp midpoints within +-0.10 of
     (0.497, 0.869) at k=15, and at k=8 the window's 26 points
     are the boss-base cluster's tail (the boss fits at
     (0.342, 0.870) res 0.0216). No smoothing scale produces a
     break at the expected radius.
4. **Per-sector slab profile** (test4): 24 azimuth sectors,
   F1's rule per sector. Sector rims: median **3.30** (the crop
   edge), and **10 of 24 sectors hold no slab-top-band surface
   at all at interior radii** - the target's slab top coverage
   in that band is azimuthally patchy (the target is two parted
   masses), so sector extents are dominated by missing coverage
   and neighbouring structures. Only 3 sectors return a rim in
   2.80-2.90. Failed as a detector on this target.

## The retest: completeness 2 of 6, FALLBACK

Same crop, same local frame, global detector (D) + band detector
(E) + profile (iter3 + F1/F2). Target 629,341 verts / 1,209,731
faces (identical to full4, verified). Global pass reproduces
RESULTS13 exactly: 38 peak bins, 5 clusters, 5 candidates,
2 accepted.

| expected edge | fitted line? |
|---|---|
| slab top rim | NO - present as a wide sharp ridge (5,120 support verts; ~968 sharp midpoints in the +-0.10 window), but every general point fit of the ridge fails the unchanged 0.04 residual (0.0433-0.0518 across six variants) and centres at r 2.62-2.69, on the bevel's inner break rather than the outer corner at 2.80. All three profile rules fail separately (3.05 saturated / F1 3.20 / sectors median 3.30). The rim is rounded over ~0.3 in r in the TSDF mesh; a point-feature gate cannot fit a ridge of that width at a 0.04 residual, and loosening the residual for it is exactly the move RESULTS13's diagnostic ruled out. |
| slab bottom / underside rim | NO - the corner is sharp-signal-free at its own location at every smoothing scale (cells 0-7 at k=25; diffuse at k=8/15), and coplanar with the ground surface at profile level. 4,777 support verts pass through the expected point, but they form a rounded transition, not a break. |
| formwork ring | **YES** - global detector, unchanged from RESULTS13: accepted circles (2.4973, 0.2982, residual 0.0298) and (2.0602, 0.3281, residual 0.0384) in the formwork band. |
| core top inner rim | NO - zero sharp midpoints at r 0.45-0.55 in the core-top band at k = 8, 15, 25. The surface is present (2,590 support verts) and unbroken there. The accepted band circle at (0.348, 0.866, residual 0.0176) is the central boss base: boss radius in this target is 0.327 (verts above z 0.95 reach r_max 0.327), matching smoke's 0.331, and the frame checks (slab 2.80, core outer cliff 0.95) rule out a centre offset. A different feature; not counted. |
| core top outer rim | **YES** - profile: z_p99 cliff 0.824 -> 0.119 (step 0.705) at r 0.950, unchanged from RESULTS13. |
| base ring top edge | NO - absent from the splat itself (RESULTS13 section E, proven; not re-chased). Automatic failure on this data. |

Per the spec this is a stop before cage work: the fit and rim
gates are **not reached** rather than failed, and no cage was
built. The render check is advisory and moot; the fallback crop
rendered at iteration 6's exact cameras
(`render_full5_original.png`, `render_full5_original_zoom.png`;
the crop is the full4 crop, reused) reads as the tower with its
core top and formwork present in frame.

**Verdict: FALLBACK.** The subprocess returns the cleaned raw
segment, `full5_tower_only.ply` (629,341 verts / 1,209,731
faces; target identical to full4), with the failed completeness
scores in `full5_metadata.json`. Prop 6's verdict is unchanged.

**On the success bar:** 5 of 6 was the best case if all three
detector-blocked edges had fitted. They did not, and iteration
4's measurements show why in each case with numbers: on this
mesh the slab rim is a rounded ridge, the underside is a rounded
transition coplanar with the ground, and the core inner rim is
rounded over entirely. These are mesh-content properties. The
detector side is now in good shape (amendment E recovers
residual-passing edges in every band); what remains unfitted is
not hidden by thresholds any more.

## Six-way comparison

| measure | prop 6 (smoke) | RESULTS10 | RESULTS11 | RESULTS12 | RESULTS13 | RESULTS14 |
|---|---|---|---|---|---|---|
| voxel | n/a (GOF-era mesh) | 0.31146 | 0.0149487 | 0.0186859 | 0.0149487 | 0.0149487 (same mesh) |
| target verts | 3,516,258 | 638 | 553,800 | 375,174 | 629,341 | 629,341 (identical) |
| sharp edges >= 15 deg | 0.51% (~58,858) | 0 | 17,728 | 12,306 | 21,755 | 21,755 |
| circles fitted (accepted) | 13 | 0 | 0 (5 retro) | 1 (+1 profile) | 2 (+1 profile) | 2 global + 20 band (+1 profile) |
| core cliff step | 0.678 | 0.047 | 0.243 | 0.804 | 0.705 | 0.705 |
| completeness | PASS 6/6 | FAIL 0/6 | FAIL 0/6 | FAIL 1/6 | FAIL 2/6 | FAIL 2/6 |
| verdict | SHIP | FALLBACK | FALLBACK | FALLBACK | FALLBACK | FALLBACK |

## What binds now, in measured order

1. **Mesh content, for all four unfitted edges.** Base ring:
   absent from the splat (closed, RESULTS13). Slab top rim:
   rounded over ~0.3 in r in the TSDF fusion - its sharp ridge
   cannot pass a 0.04 point-fit residual (best of six variants
   0.0433) and no profile rule separates it from the surfaces
   around it. Slab underside: a rounded transition with no
   sharp signal and a ground-coplanar height. Core inner rim:
   rounded over at every smoothing scale; the surface is
   continuous through the expected point. None of these is a
   threshold, a binning, a smoothing or a normalisation choice -
   each was varied and measured in this iteration.
2. **The completeness gate's point-feature model itself.**
   The gate (from the smoke spec) expects every hard edge to
   exist as a fitted point in (r, z) at residual <= 0.04. The
   GOF-era smoke mesh held such points; the TSDF full-run mesh
   holds rounded versions of the same edges. Whether a future
   iteration should fit ridges/surfaces instead of points is a
   spec question for the user, not a change this iteration makes:
   redefining the gate to pass would be exactly the silent
   loosening this run was ordered not to do.
3. **Detector state after iteration 4:** amendment E is kept
   (band-normalised clustering, recorded above with D's formula
   and floors). It is the right detector for this mesh's
   density profile and it demonstrably finds every
   residual-passing sharp edge the mesh contains in the quiet
   bands. If the mesh side ever changes (a sharper fusion, a
   revisited splat), this harness is ready to score it.

## Files

Repo: branch `tsdf-voxel-scope` at 2550f14 - no new commit in
this iteration (no repo code changed; the harness is prop-side).

On the GPU workstation (`<DATA_ROOT>/nvme1/splat2world-run/prop-prototype/`):
`full5_detect.py`, `full5_detect.json`, `full5_profile.json`,
`full5_metadata.json`, `full5_metadata_build.py`,
`full5_tower_only.ply`, `full5_toweronly_local.npy`,
`full5_explore.py` + log, `full5_test2.py` / `full5_test3.py` /
`full5_test4.py` + logs, `full5_sharp.npz`,
`full5_sharp_k8.npz`, `full5_sharp_k15.npz`, `full5_detect.log`.
Mesh inputs untouched: `output-full/geometry/
high_quality_mesh_scoped3_clean.ply` and the full4 crop/target
files.

On the Mac (`<LOCAL_FOLDER>/`):
`full5_renders.py`, `full5_renders.log`,
`render_full5_original.png`, `render_full5_original_zoom.png`
(crop input is `full4_tower_crop.ply`, reused).

In this folder: `RESULTS14.md` (this file),
`full5_metadata.json`, `full5_tower_only.ply`,
`full5_detect.json`, `full5_profile.json`,
`render_full5_original.png`, `render_full5_original_zoom.png`,
`scripts/full5_detect.py`, `scripts/full5_explore.py`,
`scripts/full5_test2.py`, `scripts/full5_test3.py`,
`scripts/full5_test4.py`.
