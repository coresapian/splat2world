# splat2world: TSDF voxel-scope iteration 5 - the completeness gate redefined for TSDF meshes (amendment G), tower re-measured (RESULTS15)

Date: 2026-12-02 (America/Denver). The user's decision (2026-12-02,
button pick in the main chat): **redefine the completeness gate,
then re-measure the tower.** RESULTS14 closed by naming the gate
itself as the open item: its point-feature model matches the
GOF-era smoke mesh, while the TSDF mesh holds rounded versions of
the same edges. This iteration makes that spec decision, as one
design pass, validated on the known cases before the disputed
edges were scored, with no criterion iterated against the disputed
edges.

Headlines: the new gate (amendment G below) is validated - it
passes both known positives and fails the known absent edge on
every criterion - and applied once, it moves the tower to
**3 of 6**: the slab top rim passes as a rounded edge. The slab
underside and the core top inner rim still fail, now under both
gates, for the same measured reasons as RESULTS14 (no sharp signal
at the underside corner at any smoothing scale; no break of any
kind at the core inner rim). The base ring still fails, so
completeness still stops before cage work and the verdict is
**FALLBACK**. The old gate's 2 of 6 stays on record beside the
new 3 of 6; the 0.04 residual tolerance is unchanged everywhere a
point fit is used (RESULTS13's diagnostic settled that and it was
not revisited).

The mesh is a fixed input, reused unchanged: the committed target
`full5_tower_only.ply` (629,341 verts / 1,209,731 faces, 23,278,902
bytes, md5 `08b95b083072a9c39783fd16066e3071`; vertex array
byte-identical to the full4 target per RESULTS14). The run is CPU
analysis on the Mac (ai-gpu unreachable on 2026-12-02; nothing here
needs it): venv with numpy 2.5.5 / scipy 1.18.1, tmux session
`gate15`. The detector machinery is replicated exactly - the run
asserts the full5 record's edge counts (1,849,573 unique /
1,779,620 interior) and reproduces its sharp-edge count to the
edge (21,755 at k=25, >= 15 deg) and every RESULTS13 support count
(5,120 / 4,777 / 2,590 / 0) before scoring anything.

---

## The old gate (kept on record)

Completeness = each of the 6 expected edges fitted as a point
(r, z) by an accepted circle (residual median <= 0.04) from the
smoothed-normal clustering (amendments D/E), or by the radial
profile cliff rule. Tower score: **2 of 6** (formwork ring, core
top outer rim). That result is not erased or re-judged; the new
gate is scored beside it.

## Amendment G: the TSDF rounded-edge completeness gate

**Where it lives:** this file. RESULTS6.md is not rewritten; its
Step 4 completeness gate gains this amendment by reference, in the
same way amendments D (RESULTS12) and E (RESULTS14) were recorded
in their RESULTS files. The amendment applies to TSDF meshes; the
smoke/GOF record is untouched.

**Rule.** An expected edge at (r0, z0) passes the completeness
gate if it passes the OLD point-fit rule **OR** all three of the
following rounded-edge criteria. A TSDF mesh at voxel 0.01495 /
truncation 0.05979 holds an edge as a rounded transition spread
over roughly twice the truncation distance; the criteria test for
a curvature ridge that reaches the expected rim, not for a point.

| criterion | threshold | measured derivation |
|---|---|---|
| G1 support | >= 500 target verts within 0.06 of (r0, z0) | The measured gap on this target: 0 (base ring, absent) against 892 (core top outer, the smallest present edge; the others are 2,590-5,808). 500 is the harness's own component-keeping size floor (full3/4/5 target rule), inside the gap: 500 above the absent case, below every present case. |
| G2 ridge mass | >= 296 sharp midpoints (k=25 smoothed normals, >= 15 deg, full5 machinery) within +-0.10 in both r and z of (r0, z0) | 296 is amendment D's cluster-support threshold for this target (round(800 x 21,755 / 58,858)) - the count the harness already requires before a cluster counts as a feature at all. On this run's replicated machinery the measured gap is wide: genuine bevel 687 (slab top), formwork 1,219, against 26 (slab underside), 0 (core inner), 0 (base ring). (RESULTS14's explore pass reported ~968 / 91 / 57 for a +-0.10 window under its own bookkeeping; the ordering is the same and this run's counts are the ones scored.) |
| G3 ridge reach and straddle | among sharp midpoints with \|z - z0\| <= 0.10 and \|r - r0\| <= 0.35: >= 50 on each side of r0, and max(r) >= r0 - 0.05 | 50 is the floors value of amendments D and E (the smallest count any detector in this harness treats as real). 0.35 in r covers the widest measured bevel (the slab top ridge is ~0.3 wide in r, RESULTS14). The 0.05 reach is this fusion's truncation distance (0.05979) rounded down: a rounded transition whose curvature ridge never comes within one truncation length of the expected rim is not that rim's transition. The bevel's fitted centres sit 0.11-0.18 inside the rim (RESULTS14), so the test is on the ridge's extent, not its centre. |

**What the new gate certifies, and what it does not.** A pass
under G certifies that a rounded transition is present at the
expected rim: surface support, a substantial curvature ridge, and
that ridge reaching and straddling the rim position. It does not
certify point precision - a G-passed edge has no fitted (r, z) at
the 0.04 residual, and any later cage step that needs a snap
radius for such an edge must derive one from the ridge (for the
slab top, the ridge spans r 2.45-3.15 in its band and its box
median is 2.7836) and record that derivation. No cage step is
reached in this run, so no such derivation is made here.

## Validation (before the disputed edges were scored)

| known case | required | old gate | new rule alone | combined |
|---|---|---|---|---|
| formwork ring | pass | PASS (accepted circles, res 0.0298 / 0.0384) | PASS (G1 5,808; G2 1,219; G3 2,241 in / 1,762 out, reach 2.7298) | PASS |
| core top outer rim | pass | PASS (profile cliff, step 0.705 at r 0.950) | FAIL (G2 0, G3 0 - see note) | PASS |
| base ring top edge | fail | FAIL | FAIL (G1 0; G2 0 at k=8/15/25; G3 band empty) | FAIL |

Note on core top outer: the rounded rule alone does not certify
it. Its break is a height cliff between surfaces, and the
smoothed-normal midpoints near its expected point are zero - the
only midpoints in its band are the boss-base tail at r ~0.69.
That is the spec's two-detector complementarity (RESULTS6 Step 3)
appearing again: the profile detector owns cliffs, the ridge
criteria own bevels, and the combined gate passes the edge
because either detector is sufficient. The validation requirement
was on the combined gate, and it holds.

## Criteria rejected during design, with measured causes

Each candidate below was computed for all six edges
(`full6_gate.json`) and rejected for the stated reason; none was
repaired and retried against the disputed edges.

| candidate | measured cause for rejection |
|---|---|
| X1 support alone (>= 500) | Passes the slab underside (4,777) and the core inner rim (2,590), both of which have no break of any kind at the expected point (RESULTS14). Surface presence is not an edge. |
| X2 ridge mass alone at the D/E floor (>= 50 in the +-0.10 box) | Mass in a window does not localise a transition to the rim - there is no reach or straddle test - and its verdict is smoothing-scale fragile: the underside's box count is 513 at k=8, 111 at k=15, 26 at k=25. A criterion whose answer flips with the smoothing knob is not a gate. |
| X3 ridge-centroid point test (\|median r of box midpoints - r0\| <= 0.04) | Passes the slab underside (box median 2.7708 against r0 2.742), an edge with no break at its location: a centroid of diffuse midpoints can land on the expected radius without any transition being there. It also re-imposes the point model amendment G exists to replace. |
| X4 profile step alone (max adjacent-bin \|delta z_p99\| >= 0.05 within r0 +- 0.05) | **Fails validation**: it fires on the base ring (step 0.0856), an edge proven absent from the splat - the radial bins at r ~2.14 contain neighbouring structures whose heights step for unrelated reasons. A criterion that passes the known absent edge is wrong. (It also merely restates the old profile detector.) |

## The re-measurement: old gate 2 of 6, new gate 3 of 6

Target 629,341 verts; sharp midpoints at k=25: 21,755 (replicated
exactly). Per-edge measurements from `full6_gate.json`:

| expected edge | support (0.06) | box midpoints k=8 / 15 / 25 | ridge band (in / out, reach) | old | new rule | combined |
|---|---|---|---|---|---|---|
| slab top rim (2.80, 0.134) | 5,120 | 2,275 / 1,175 / 687 | 1,322 / 621, reach 3.1497 | NO | **YES** (G1, G2, G3 all pass) | **YES** |
| slab underside rim (2.742, -0.021) | 4,777 | 513 / 111 / 26 | 20 / 113, reach 3.0912 | NO | NO (G2 26 < 296; G3 inside side 20 < 50) | NO |
| formwork ring (band) | 5,808 | 4,826 / 2,316 / 1,219 | 2,241 / 1,762, reach 2.7298 | **YES** | **YES** | **YES** |
| core top inner rim (0.497, 0.869) | 2,590 | 26 / 0 / 0 | 150 / 2, reach 0.6922 | NO | NO (G2 0; G3 outside side 2 < 50) | NO |
| core top outer rim (0.950, 0.824) | 892 | 26 / 0 / 0 | 2 / 0, reach 0.6922 | **YES** (profile) | NO | **YES** |
| base ring top edge (2.141, -0.346) | 0 | 0 / 0 / 0 | 0 / 0, none | NO | NO | NO |

Reading of the three disputed edges, as measured:

- **Slab top rim: a rounded edge, present.** Its ridge holds 687
  midpoints in the +-0.10 box at k=25 and 1,943 in the band
  window, on both sides of the rim (1,322 inside, 621 outside),
  spanning the full +-0.35 window. Every point fit of that ridge
  fails the 0.04 residual because the ridge is ~0.3 wide
  (RESULTS14, six variants, 0.0433-0.0518); amendment G certifies
  the transition the point model could not.
- **Slab underside: still no edge to certify.** At its own
  location the sharp signal collapses with smoothing (513 -> 111
  -> 26) and what remains in its band sits mostly outside its
  radius (median r 3.0058 - the rim-side and table structures),
  with only 20 midpoints inside. Its height band is coplanar with
  the ground surface (RESULTS14), so no profile evidence exists
  either. The new gate agrees with the old: not fitted.
- **Core top inner rim: still no break.** Zero midpoints in its
  box at k=15 and k=25; the 26 at k=8 and the 152 in its band are
  the central boss base's ridge (band median r 0.3468, the boss
  fits at (0.348, 0.866)), which does not straddle the rim (2
  midpoints outside r0). The surface passes through the expected
  point unbroken (z_p99 0.909 -> 0.919, RESULTS14). Not fitted
  under either gate.

**Verdict: FALLBACK.** Completeness under the combined gate is
**3 of 6**, and the gate is a completeness gate: the base ring's
proven absence from the splat caps this data at 5 of 6, and two
further edges fail under both gates. Per the spec this remains a
stop before cage work - the fit and rim gates are not reached,
no cage was built, and the subprocess returns the cleaned raw
segment (`full5_tower_only.ply`, the same target) as the fallback.
Prop 6's verdict is unchanged.

**Renders:** none. The target, crop and verdict class are the
same as full5; a render would show the identical fallback crop at
the identical cameras and certify nothing new. Skipped by design,
not by omission.

## Seven-way comparison (old-gate scores kept as recorded)

| measure | prop 6 (smoke) | R10 | R11 | R12 | R13 | R14 | R15 |
|---|---|---|---|---|---|---|---|
| voxel | n/a (GOF) | 0.31146 | 0.0149487 | 0.0186859 | 0.0149487 | 0.0149487 | 0.0149487 (same mesh) |
| target verts | 3,516,258 | 638 | 553,800 | 375,174 | 629,341 | 629,341 | 629,341 (identical) |
| completeness, old gate | PASS 6/6 | FAIL 0/6 | FAIL 0/6 | FAIL 1/6 | FAIL 2/6 | FAIL 2/6 | FAIL 2/6 |
| completeness, combined gate (G) | n/a | n/a | n/a | n/a | n/a | n/a | **FAIL 3/6** |
| verdict | SHIP | FALLBACK | FALLBACK | FALLBACK | FALLBACK | FALLBACK | FALLBACK |

## What binds now, in measured order

1. **The base ring is the hard cap.** Absent from the splat
   itself (RESULTS13 E, re-confirmed here at 0 support and 0
   midpoints at every smoothing level). No gate definition can
   certify an edge that is not in the data, and amendment G does
   not try: it fails G1, G2 and G3 outright.
2. **Two edges are rounded past even ridge evidence.** The slab
   underside and core inner rim hold surface but no curvature
   concentration at their locations at any measured scale. If a
   future gate is to certify them it would have to certify
   surface continuity itself, which would also certify arbitrary
   points on any continuous surface - the X1/X3 rejections above
   are that failure measured. On this mesh they are, honestly,
   not edges.
3. **The gate question the user posed is now answered for the slab
   class.** A bevel with a real ridge (slab top) is certifiable
   as a rounded edge with stated numbers; a transition with no
   ridge (underside, core inner) is not, under any criterion this
   run could validate. The remaining distance to a fuller score
   is mesh content, not gate definition.

## Files

In this folder: `RESULTS15.md` (this file), `full6_gate.json`
(every per-edge measurement, every criterion including the
rejected candidates, and the validation table),
`scripts/full6_gate.py`.

On the Mac (`~/splat2world-prop-prototype/`): `full6_gate.log`,
`gate15-venv/` (numpy 2.5.5, scipy 1.18.1, plyfile; created for
this run because the Mac's system numpy is broken).

Repo: branch `tsdf-voxel-scope` at 2550f14 - untouched in this
iteration. Main untouched.
