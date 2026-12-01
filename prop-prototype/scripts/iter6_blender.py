"""Iteration 6: iteration 5 build + ONE added step: TRIM cage material
outside the slab top rim circle before subdivision.
Everything else identical to iter5: voxel 0.025, shrinkwrap, bias protocol,
snap tol 0.025 with half-cell-inside ring offsets, crease only same-circle
edges, Catmull-Clark L2, 150k object-only fit, same cameras.

TRIM definition (the only change):
  Band: cage verts with radius r > 2.800 (the fitted slab top rim circle,
  idx 11) AND z > -0.0207 (idx 4, the rim mid-height line) - i.e. material
  beyond the rim at slab-top heights. The slab side wall below the
  mid-height line, the underside, columns and base ring are NOT touched.
  Operation: PULL-IN (option b) - verts in the band are moved radially
  inward onto r = 2.7875 (the idx-11 crease ring's snap radius, so pulled
  material lands exactly on the creased ring and the evaluated edge is
  expected at the true rim 2.800 per the confirmed placement rule),
  preserving angle and z. Pull-in chosen over deletion because it keeps
  the cage closed/manifold; deletion counts are reported for comparison
  (faces that deletion would have removed).
  ORDER: trim runs AFTER shrinkwrap + snap + crease, immediately before
  subdivision. Reason: shrinkwrap after a pull-in would drag pulled verts
  back out onto the scan's rim-spread points beyond the rim, defeating
  the trim; trimming last preserves the fit everywhere else.
  Core rim is NOT trimmed: measured on the tower-only mesh, ZERO verts
  exist past r 0.975 at cap heights (z >= 0.60); the core cliffs cleanly
  in the scan and has no flat-past-rim signature. Slab only.
"""
import bpy, mathutils, numpy as np, json, os, time, resource
from mathutils import Matrix, Vector

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

BASE = os.path.expanduser("~/splat2world-prop-prototype")
CROP = os.path.join(BASE, "tower_crop.ply")
TARGET = os.path.join(BASE, "tower_only.ply")
FEATURES = os.path.join(BASE, "feature_lines3.json")
OUT_STATS = os.path.join(BASE, "fit_stats6.json")
VOXEL = 0.025
SNAP_TOL = 0.025
HALF_CELL = VOXEL / 2.0  # 0.0125

E1 = np.array([0.9999, 0.0091, 0.0135]); E2 = np.array([0.0, -0.8312, 0.5560]); U = np.array([0.0163, -0.5559, -0.8311])
E1 = E1/np.linalg.norm(E1); U = U/np.linalg.norm(U); E2 = E2/np.linalg.norm(E2)
CU, CV, OFF = 0.04, 1.32, 2.6369
Cw = CU*E1 + CV*E2 - OFF*U
Mrot = Matrix((tuple(E1), tuple(E2), tuple(U)))
M = Mrot.to_4x4(); M.translation = -(Mrot @ Vector(tuple(Cw)))

feat = json.load(open(FEATURES))
circles = feat["circles_used"]

# Per-circle ring placement offset dr (added to the snap-target radius).
# Rationale per circle index in feature_lines3.json circles_used order:
#  0 (1.046, +0.045) unidentified concentric slab feature - bounded side unknown -> 0
#  1 (0.497, +0.869) core top INNER rim - bounded core-top surface lies at larger r -> +half cell
#  2 (1.796, -0.058) unidentified slab joint - bounded side unknown -> 0
#  3 (2.141, -0.346) base ring top edge, INNER edge of the top annulus - surface at larger r -> +half cell
#  4 (2.742, -0.021) slab rim mid-height line on the vertical rim wall - slab body at smaller r -> -half cell
#  5 (2.291, -0.327) base ring top edge, OUTER edge - surface at smaller r -> -half cell
#  6 (2.972, -0.040) ground-contact ring - not a rim of the prop's own surface (snapped 0 verts in iters 2-4) -> 0
#  7 (2.278, -0.024) unidentified slab feature -> 0
#  8 (2.608, -0.045) slab underside ring, outer edge of the underside surface - surface at smaller r -> -half cell
#  9 (0.662, +0.842) line ON the sloping core top (contour, not an edge) - no bounded side -> 0
# 10 (1.449, -0.134) unidentified -> 0
# 11 (2.800, +0.134) slab top rim (profile), OUTER rim - slab top surface at smaller r -> -half cell
# 12 (0.950, +0.773) core top outer rim (profile), OUTER rim - core top surface at smaller r -> -half cell
RING_OFFSET = {0: 0.0, 1: +HALF_CELL, 2: 0.0, 3: +HALF_CELL, 4: -HALF_CELL, 5: -HALF_CELL,
               6: 0.0, 7: 0.0, 8: -HALF_CELL, 9: 0.0, 10: 0.0, 11: -HALF_CELL, 12: -HALF_CELL}
for ci, c in enumerate(circles):
    c["snap_radius"] = c["radius"] + RING_OFFSET[ci]
    log(f"circle {ci}: R={c['radius']:.3f} z={c['height_z']:+.3f} src={c.get('source')} offset={RING_OFFSET[ci]:+.4f} snap_R={c['snap_radius']:.4f}")

bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete(use_global=False)

def import_local(path, name):
    bpy.ops.wm.ply_import(filepath=path)
    ob = bpy.context.active_object; ob.name = name
    ob.data.transform(M); ob.matrix_world = Matrix.Identity(4)
    log("imported", name, "verts", len(ob.data.vertices), "polys", len(ob.data.polygons))
    return ob

orig = import_local(CROP, "CropOriginal")
target = import_local(TARGET, "TowerOnly")

def mesh_co(ob_mesh):
    co = np.empty(len(ob_mesh.vertices)*3, dtype=np.float32)
    ob_mesh.vertices.foreach_get("co", co); return co.reshape(-1, 3)
def mesh_normals(ob_mesh):
    nr = np.empty(len(ob_mesh.vertices)*3, dtype=np.float32)
    ob_mesh.vertices.foreach_get("normal", nr); return nr.reshape(-1, 3)
def build_kd(arr):
    k = mathutils.kdtree.KDTree(len(arr))
    for i, co in enumerate(arr): k.insert(tuple(co), i)
    k.balance(); return k
def dists(q, kd):
    out = np.empty(len(q), dtype=np.float64)
    for i, co in enumerate(q): _, _, d = kd.find(tuple(co)); out[i] = d
    return out
def summ(d):
    return {"mean": float(d.mean()), "median": float(np.median(d)), "p95": float(np.percentile(d, 95)),
            "max": float(d.max()), "n": int(len(d))}

rng = np.random.default_rng(11)
target_co = mesh_co(target.data)
tgt_samp_idx = rng.choice(len(target_co), min(300000, len(target_co)), replace=False)
kd_target = build_kd(target_co[tgt_samp_idx])
target_normals_samp = mesh_normals(target.data)[tgt_samp_idx]
tgt_query = target_co[rng.choice(len(target_co), 150000, replace=False)]
orig_co = mesh_co(orig.data)

def signed_bias(ev_co, n_samp=60000):
    r = np.random.default_rng(11)
    q = ev_co[r.choice(len(ev_co), min(n_samp, len(ev_co)), replace=False)]
    signed = np.empty(len(q))
    for i, co in enumerate(q):
        loc, idx, d = kd_target.find(tuple(co))
        signed[i] = np.dot(np.array(co) - np.array(loc), target_normals_samp[idx])
    return float(signed.mean()), float(np.abs(signed).mean())

def make_cage(voxel, name):
    target.hide_viewport = False; target.hide_render = True
    bpy.ops.object.select_all(action='DESELECT'); target.select_set(True)
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.duplicate()
    cage = bpy.context.active_object; cage.name = name
    cage.data.remesh_voxel_size = voxel; cage.data.remesh_voxel_adaptivity = 0.0
    bpy.ops.object.select_all(action='DESELECT'); cage.select_set(True)
    bpy.context.view_layer.objects.active = cage
    tv = time.time()
    log(f"voxel remesh at {voxel} ...")
    bpy.ops.object.voxel_remesh()
    remesh_s = time.time() - tv
    quad_frac = sum(1 for p in cage.data.polygons if len(p.vertices) == 4) / max(1, len(cage.data.polygons))
    log(f"cage voxel {voxel}: {len(cage.data.vertices)} verts, {len(cage.data.polygons)} faces, quad frac {quad_frac:.3f}, remesh {remesh_s:.1f}s, maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9:.2f} GB")
    sw = cage.modifiers.new("FitToScan", 'SHRINKWRAP'); sw.target = target
    sw.wrap_method = 'NEAREST_SURFACEPOINT'; sw.offset = 0.0
    bpy.ops.object.modifier_apply(modifier=sw.name)
    log("shrinkwrap applied")
    return cage, {"verts": len(cage.data.vertices), "faces": len(cage.data.polygons),
                  "quad_fraction": quad_frac, "voxel_size": voxel, "remesh_seconds": remesh_s}

def add_subsurf(cage, levels, name="CatmullClark"):
    sub = cage.modifiers.new(name, 'SUBSURF'); sub.subdivision_type = 'CATMULL_CLARK'
    sub.levels = levels; sub.render_levels = levels
    return sub

def evaluated_mesh(cage):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = cage.evaluated_get(dg)
    m = bpy.data.meshes.new_from_object(ev); m.calc_loop_triangles()
    return m

def snap_and_crease(cage, tol):
    """Assignment: nearest TRUE circle within tol (same as iter3/4).
    Projection: radius set to the circle's snap_radius (true R + ring offset),
    z set to the circle's fitted height (never offset)."""
    me = cage.data
    co = mesh_co(me)
    assign = np.full(len(co), -1, dtype=np.int32)
    rr = np.hypot(co[:, 0], co[:, 1]); zz = co[:, 2]
    best = np.full(len(co), 1e9)
    for ci, c in enumerate(circles):
        d = np.hypot(rr - c["radius"], zz - c["height_z"])
        m = (d < tol) & (d < best)
        assign[m] = ci; best[m] = d[m]
    snapped = assign >= 0
    co2 = co.copy()
    idx = np.where(snapped)[0]
    snap_r = np.array([circles[assign[i]]["snap_radius"] for i in idx])
    scale = np.ones(len(co)); scale[idx] = snap_r / np.maximum(rr[idx], 1e-9)
    co2[idx, 0] = co[idx, 0]*scale[idx]; co2[idx, 1] = co[idx, 1]*scale[idx]
    co2[idx, 2] = np.array([circles[assign[i]]["height_z"] for i in idx])
    me.vertices.foreach_set("co", co2.astype(np.float32).ravel()); me.update()
    per_circle = {int(ci): int((assign == ci).sum()) for ci in range(len(circles))}
    attr = me.attributes.get("crease_edge") or me.attributes.new("crease_edge", 'FLOAT', 'EDGE')
    n_creased = 0
    for e in me.edges:
        a0, a1 = assign[e.vertices[0]], assign[e.vertices[1]]
        if a0 >= 0 and a0 == a1:
            attr.data[e.index].value = 1.0; n_creased += 1
    out = {"snap_tolerance": tol, "snapped_vertices": int(snapped.sum()), "snapped_per_circle": per_circle,
           "snapped_slab_profile_rim_idx11": per_circle.get(11, 0), "snapped_core_profile_rim_idx12": per_circle.get(12, 0),
           "ring_offsets": {int(k): float(v) for k, v in RING_OFFSET.items()},
           "cage_edges": len(me.edges), "creased_edges": n_creased,
           "creased_fraction": n_creased / max(1, len(me.edges))}
    log(f"snap tol {tol}: snapped {out['snapped_vertices']} (slab rim {out['snapped_slab_profile_rim_idx11']}, core rim {out['snapped_core_profile_rim_idx12']}); creased {n_creased} of {len(me.edges)} ({100*out['creased_fraction']:.2f}%)")
    return out

def write_ply(path, mesh):
    vs = mesh_co(mesh)
    tris = np.empty(len(mesh.loop_triangles)*3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris); tris = tris.reshape(-1, 3)
    with open(path, 'wb') as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(vs)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(tris)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        vs.astype('<f4').tofile(f)
        rec = np.empty((len(tris), 13), dtype=np.uint8); rec[:, 0] = 3
        rec[:, 1:] = tris.astype('<i4').view(np.uint8).reshape(len(tris), 12); rec.tofile(f)
    log("wrote", path, os.path.getsize(path), "bytes")

def fit_stats_for(ev_co, S):
    kd_sub = build_kd(ev_co)
    S["obj_coverage_target_to_subd"] = summ(dists(tgt_query, kd_sub))
    r = np.random.default_rng(11)
    q2 = ev_co[r.choice(len(ev_co), 150000, replace=False)]
    S["obj_overshoot_subd_to_target"] = summ(dists(q2, kd_target))
    log("coverage", {k: round(v, 4) for k, v in S["obj_coverage_target_to_subd"].items()})
    log("overshoot", {k: round(v, 4) for k, v in S["obj_overshoot_subd_to_target"].items()})


RIM_R, RIM_TARGET_R, RIM_BAND_Z = 2.800, 2.7875, -0.02072738530114293
def trim_outside_rim(cage):
    me = cage.data
    co = mesh_co(me)
    rr = np.hypot(co[:, 0], co[:, 1]); zz = co[:, 2]
    mask = (rr > RIM_R) & (zz > RIM_BAND_Z)
    idx = np.where(mask)[0]
    # what deletion (option a) would have removed, for the record
    del_faces = 0; aff_faces = 0
    for p in me.polygons:
        vs = list(p.vertices)
        k = sum(1 for v in vs if mask[v])
        if k == len(vs): del_faces += 1
        if k > 0: aff_faces += 1
    co2 = co.copy()
    scale = RIM_TARGET_R / np.maximum(rr[idx], 1e-9)
    co2[idx, 0] = co[idx, 0] * scale; co2[idx, 1] = co[idx, 1] * scale
    me.vertices.foreach_set("co", co2.astype(np.float32).ravel()); me.update()
    rr2 = np.hypot(co2[:, 0], co2[:, 1])
    out = {"band_definition": "verts with r > 2.800 AND z > -0.0207 (rim mid-height line idx4)",
           "operation": "pull-in radially onto r = 2.7875 (idx11 snap radius), angle and z preserved",
           "verts_pulled_in": int(len(idx)),
           "faces_with_any_pulled_vert": int(aff_faces),
           "faces_deletion_would_have_removed": int(del_faces),
           "max_r_in_band_before": float(rr[mask].max()) if len(idx) else None,
           "verts_beyond_rim_in_band_after": int(((rr2 > RIM_R) & (zz > RIM_BAND_Z)).sum()),
           "order": "after shrinkwrap + snap + crease, immediately before subdivision"}
    log(f"TRIM: pulled {len(idx)} verts onto r={RIM_TARGET_R}; faces affected {aff_faces} (deletion would have removed {del_faces}); beyond-rim in band after: {out['verts_beyond_rim_in_band_after']}")
    return out

def make_mat(name, rgb):
    m = bpy.data.materials.new(name); m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*rgb, 1.0)
    m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
    return m
orig.data.materials.clear(); orig.data.materials.append(make_mat("ScanGrey", (0.62, 0.60, 0.58)))
target.hide_render = True
cam_data = bpy.data.cameras.new("Cam6"); cam = bpy.data.objects.new("Cam6", cam_data)
bpy.context.collection.objects.link(cam); bpy.context.scene.camera = cam
sun_data = bpy.data.lights.new("Sun6", 'SUN'); sun_data.energy = 3.0
sun = bpy.data.objects.new("Sun6", sun_data); bpy.context.collection.objects.link(sun)
sun.rotation_euler = (0.7, 0.2, 0.6)
bpy.context.scene.world = bpy.data.worlds.new("W6"); bpy.context.scene.world.use_nodes = True
bpy.context.scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'; scene.render.resolution_x = 768; scene.render.resolution_y = 768

def shoot(loc, tgt, lens, path, cage):
    cam.location = Vector(loc)
    cam.rotation_euler = (Vector(tgt) - cam.location).to_track_quat('-Z', 'Y').to_euler()
    cam.data.lens = lens
    cage.hide_render = False; orig.hide_render = True
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True); log("rendered", path)

all_stats = {}

# ================= Iteration 5: voxel 0.025 + half-cell-inside rings =================
log("=== ITERATION 6: iter5 build + trim outside slab rim, CC L2 ===")
tv = time.time()
S = {"variant": "iter6_iter5_plus_rim_trim", "voxel_size": VOXEL, "half_cell_offset": HALF_CELL}
cage, cs = make_cage(VOXEL, "PropCage6"); S["cage_voxel"] = cs
cage.data.materials.clear(); cage.data.materials.append(make_mat("PropTint6", (0.45, 0.62, 0.85)))
sub = add_subsurf(cage, 2)
ev0 = evaluated_mesh(cage); ev0_co = mesh_co(ev0)
b, ab = signed_bias(ev0_co)
S["bias_before_mean_signed"] = b; S["bias_before_mean_abs"] = ab; S["subd_verts_before_comp"] = len(ev0_co)
log(f"iter6 bias BEFORE: {b:+.4f} / abs {ab:.4f}; evaluated verts pre-comp {len(ev0_co)}")
bpy.data.meshes.remove(ev0); cage.modifiers.remove(sub)
if abs(b) > 1e-5:
    nr = mesh_normals(cage.data); co = mesh_co(cage.data)
    cage.data.vertices.foreach_set("co", (co + nr * (-b)).astype(np.float32).ravel()); cage.data.update()
    S["compensation_offset_applied"] = float(-b)
else:
    S["compensation_offset_applied"] = 0.0
S.update(snap_and_crease(cage, SNAP_TOL))
S["trim"] = trim_outside_rim(cage)
S["editable_cage_verts"] = len(cage.data.vertices); S["editable_cage_faces"] = len(cage.data.polygons)
sub = add_subsurf(cage, 2)
tev = time.time()
ev = evaluated_mesh(cage); ev_co = mesh_co(ev)
S["eval_seconds"] = time.time() - tev
S["subd_verts"] = len(ev_co); S["subd_faces_tri"] = len(ev.loop_triangles)
b2, ab2 = signed_bias(ev_co); S["bias_after_mean_signed"] = b2; S["bias_after_mean_abs"] = ab2
log(f"iter6 subdivided: {S['subd_verts']} verts, {S['subd_faces_tri']} tris; bias AFTER {b2:+.4f} / abs {ab2:.4f}; maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9:.2f} GB")
write_ply(os.path.join(BASE, "prop6_subdivided.ply"), ev)
bpy.data.meshes.remove(ev)
write_ply(os.path.join(BASE, "prop6_cage.ply"), cage.data)
fit_stats_for(ev_co, S)
shoot((8.2, -8.2, 5.2), (0, 0, 0), 50, os.path.join(BASE, "render_fitted6.png"), cage)
shoot((4.6, -4.6, 2.9), (0, 0, -0.1), 50, os.path.join(BASE, "render_fitted6_zoom.png"), cage)
bpy.ops.object.select_all(action='DESELECT'); cage.select_set(True); bpy.context.view_layer.objects.active = cage
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(BASE, "prop6_cage.blend")); log("saved prop6_cage.blend")
S["variant_seconds"] = time.time() - tv
S["total_script_seconds"] = time.time() - t0
S["maxrss_bytes_macos"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
S["maxrss_gb"] = S["maxrss_bytes_macos"] / 1e9
all_stats["iter6"] = S
json.dump(all_stats, open(OUT_STATS, 'w'), indent=2); log("stats written (iter6)")
log(f"=== ITER6 DONE in {S['variant_seconds']:.1f}s (script total {S['total_script_seconds']:.1f}s) ===")
log("ALL DONE")
