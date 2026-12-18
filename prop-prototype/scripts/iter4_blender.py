"""Iteration 4: finer cage at the feature lines. Two variants, everything else
identical to iteration 3 (same feature set feature_lines3.json, same tower-only
target, same shrinkwrap, same crease rule, same cameras, same fit protocol).

Variant 4A: voxel remesh 0.045, snap tol 0.045, crease, Catmull-Clark L2.
Variant 4B: voxel remesh 0.09 + shrinkwrap (iter3 cage, NO coarse snap/crease),
Catmull-Clark L1 APPLIED (that mesh becomes the shipped cage), snap tol 0.045 +
crease on the denser mesh, then a second Catmull-Clark L1 (effective L2).
"""
import bpy, mathutils, numpy as np, json, os, time, resource
from mathutils import Matrix, Vector

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

BASE = os.path.expanduser("~/splat2world-prop-prototype")
CROP = os.path.join(BASE, "tower_crop.ply")
TARGET = os.path.join(BASE, "tower_only.ply")
FEATURES = os.path.join(BASE, "feature_lines3.json")
OUT_STATS = os.path.join(BASE, "fit_stats4.json")

E1 = np.array([0.9999, 0.0091, 0.0135]); E2 = np.array([0.0, -0.8312, 0.5560]); U = np.array([0.0163, -0.5559, -0.8311])
E1 = E1/np.linalg.norm(E1); U = U/np.linalg.norm(U); E2 = E2/np.linalg.norm(E2)
CU, CV, OFF = 0.04, 1.32, 2.6369
Cw = CU*E1 + CV*E2 - OFF*U
Mrot = Matrix((tuple(E1), tuple(E2), tuple(U)))
M = Mrot.to_4x4(); M.translation = -(Mrot @ Vector(tuple(Cw)))

feat = json.load(open(FEATURES))
circles = feat["circles_used"]
log(f"feature circles used: {len(circles)} (idx 11 = slab profile rim, idx 12 = core profile rim)")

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
# fixed target query set, shared by both variants (iter3 protocol: 150k samples)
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
    log(f"cage voxel {voxel}: {len(cage.data.vertices)} verts, {len(cage.data.polygons)} faces, quad frac {quad_frac:.3f}, remesh {remesh_s:.1f}s")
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
    scale = np.ones(len(co)); scale[idx] = np.array([circles[assign[i]]["radius"] for i in idx]) / np.maximum(rr[idx], 1e-9)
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
           "cage_edges": len(me.edges), "creased_edges": n_creased,
           "creased_fraction": n_creased / max(1, len(me.edges))}
    log(f"snap tol {tol}: snapped {out['snapped_vertices']} (slab rim {out['snapped_slab_profile_rim_idx11']}, core rim {out['snapped_core_profile_rim_idx12']}); creased {n_creased} of {len(me.edges)} ({100*out['creased_fraction']:.2f}%)")
    return out

def compensate(cage, final_levels_fn):
    """Measure signed bias of the final-resolution surface (via final_levels_fn
    which adds the remaining subdiv modifier), apply -bias offset to cage verts.
    Mirrors iter3 protocol. final_levels_fn returns the modifier to KEEP for the
    final evaluation; caller removes/re-adds as needed. Here: we add a temp
    modifier, measure, remove it."""
    raise NotImplementedError  # replaced by inline code per variant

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

# ---------- scene setup for renders (same as iter3) ----------
def make_mat(name, rgb):
    m = bpy.data.materials.new(name); m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*rgb, 1.0)
    m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
    return m
orig.data.materials.clear(); orig.data.materials.append(make_mat("ScanGrey", (0.62, 0.60, 0.58)))
target.hide_render = True  # hide_viewport set inside make_cage/shoot only (hiding earlier breaks voxel_remesh poll)
cam_data = bpy.data.cameras.new("Cam4"); cam = bpy.data.objects.new("Cam4", cam_data)
bpy.context.collection.objects.link(cam); bpy.context.scene.camera = cam
sun_data = bpy.data.lights.new("Sun4", 'SUN'); sun_data.energy = 3.0
sun = bpy.data.objects.new("Sun4", sun_data); bpy.context.collection.objects.link(sun)
sun.rotation_euler = (0.7, 0.2, 0.6)
bpy.context.scene.world = bpy.data.worlds.new("W4"); bpy.context.scene.world.use_nodes = True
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

def maxrss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)  # macOS: bytes -> GB-ish; report raw too

all_stats = {}

# ================= Variant 4A: voxel 0.045 =================
log("=== VARIANT 4A: voxel 0.045, snap tol 0.045, CC L2 ===")
tv = time.time()
S = {"variant": "4A_finer_cage", "voxel_size": 0.045}
cageA, cs = make_cage(0.045, "PropCage4A"); S["cage_voxel"] = cs
cageA.data.materials.clear(); cageA.data.materials.append(make_mat("PropTint4A", (0.45, 0.62, 0.85)))
# bias before compensation, evaluated at final L2 (temp modifier)
sub = add_subsurf(cageA, 2)
ev0 = evaluated_mesh(cageA); ev0_co = mesh_co(ev0)
b, ab = signed_bias(ev0_co)
S["bias_before_mean_signed"] = b; S["bias_before_mean_abs"] = ab; S["subd_verts_before_comp"] = len(ev0_co)
log(f"4A bias BEFORE: {b:+.4f} / abs {ab:.4f}")
bpy.data.meshes.remove(ev0); cageA.modifiers.remove(sub)
if abs(b) > 1e-5:
    nr = mesh_normals(cageA.data); co = mesh_co(cageA.data)
    cageA.data.vertices.foreach_set("co", (co + nr * (-b)).astype(np.float32).ravel()); cageA.data.update()
    S["compensation_offset_applied"] = float(-b)
else:
    S["compensation_offset_applied"] = 0.0
S.update(snap_and_crease(cageA, 0.045))
S["editable_cage_verts"] = len(cageA.data.vertices); S["editable_cage_faces"] = len(cageA.data.polygons)
sub = add_subsurf(cageA, 2)
ev = evaluated_mesh(cageA); ev_co = mesh_co(ev)
S["subd_verts"] = len(ev_co); S["subd_faces_tri"] = len(ev.loop_triangles)
b2, ab2 = signed_bias(ev_co); S["bias_after_mean_signed"] = b2; S["bias_after_mean_abs"] = ab2
log(f"4A subdivided: {S['subd_verts']} verts; bias AFTER {b2:+.4f} / abs {ab2:.4f}")
write_ply(os.path.join(BASE, "prop4a_subdivided.ply"), ev)
bpy.data.meshes.remove(ev)
write_ply(os.path.join(BASE, "prop4a_cage.ply"), cageA.data)
fit_stats_for(ev_co, S)
shoot((8.2, -8.2, 5.2), (0, 0, 0), 50, os.path.join(BASE, "render_fitted4a.png"), cageA)
shoot((4.6, -4.6, 2.9), (0, 0, -0.1), 50, os.path.join(BASE, "render_fitted4a_zoom.png"), cageA)
bpy.ops.object.select_all(action='DESELECT'); cageA.select_set(True); bpy.context.view_layer.objects.active = cageA
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(BASE, "prop4a_cage.blend")); log("saved prop4a_cage.blend")
S["variant_seconds"] = time.time() - tv; S["maxrss_raw"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
all_stats["4A"] = S
json.dump(all_stats, open(OUT_STATS, 'w'), indent=2); log("stats written (4A)")
bpy.data.objects.remove(cageA, do_unlink=True)
log(f"=== 4A DONE in {S['variant_seconds']:.1f}s ===")

# ================= Variant 4B: subdiv, then snap+crease, then subdiv =================
log("=== VARIANT 4B: voxel 0.09 cage, CC L1 applied, snap tol 0.045 + crease, CC L1 ===")
tv = time.time()
S = {"variant": "4B_snap_after_subdiv"}
cageB, cs = make_cage(0.09, "PropCage4B"); S["cage_voxel"] = cs
cageB.data.materials.clear(); cageB.data.materials.append(make_mat("PropTint4B", (0.45, 0.62, 0.85)))
# first subdivision, applied: this mesh becomes the shipped cage
sub1 = add_subsurf(cageB, 1, "SubdivFirst")
bpy.ops.object.select_all(action='DESELECT'); cageB.select_set(True); bpy.context.view_layer.objects.active = cageB
bpy.ops.object.modifier_apply(modifier=sub1.name)
S["cage_after_first_subdiv"] = {"verts": len(cageB.data.vertices), "faces": len(cageB.data.polygons),
                                "edges": len(cageB.data.edges)}
log(f"4B after L1 applied: {S['cage_after_first_subdiv']}")
# bias before compensation at final resolution (temp L1 on the dense cage)
subT = add_subsurf(cageB, 1, "TempEval")
ev0 = evaluated_mesh(cageB); ev0_co = mesh_co(ev0)
b, ab = signed_bias(ev0_co)
S["bias_before_mean_signed"] = b; S["bias_before_mean_abs"] = ab; S["subd_verts_before_comp"] = len(ev0_co)
log(f"4B bias BEFORE: {b:+.4f} / abs {ab:.4f}")
bpy.data.meshes.remove(ev0); cageB.modifiers.remove(subT)
if abs(b) > 1e-5:
    nr = mesh_normals(cageB.data); co = mesh_co(cageB.data)
    cageB.data.vertices.foreach_set("co", (co + nr * (-b)).astype(np.float32).ravel()); cageB.data.update()
    S["compensation_offset_applied"] = float(-b)
else:
    S["compensation_offset_applied"] = 0.0
S.update(snap_and_crease(cageB, 0.045))
S["editable_cage_verts"] = len(cageB.data.vertices); S["editable_cage_faces"] = len(cageB.data.polygons)
sub2 = add_subsurf(cageB, 1, "SubdivSecond")
ev = evaluated_mesh(cageB); ev_co = mesh_co(ev)
S["subd_verts"] = len(ev_co); S["subd_faces_tri"] = len(ev.loop_triangles)
b2, ab2 = signed_bias(ev_co); S["bias_after_mean_signed"] = b2; S["bias_after_mean_abs"] = ab2
log(f"4B subdivided (L1+L1): {S['subd_verts']} verts; bias AFTER {b2:+.4f} / abs {ab2:.4f}")
write_ply(os.path.join(BASE, "prop4b_subdivided.ply"), ev)
bpy.data.meshes.remove(ev)
write_ply(os.path.join(BASE, "prop4b_cage.ply"), cageB.data)
fit_stats_for(ev_co, S)
shoot((8.2, -8.2, 5.2), (0, 0, 0), 50, os.path.join(BASE, "render_fitted4b.png"), cageB)
shoot((4.6, -4.6, 2.9), (0, 0, -0.1), 50, os.path.join(BASE, "render_fitted4b_zoom.png"), cageB)
bpy.ops.object.select_all(action='DESELECT'); cageB.select_set(True); bpy.context.view_layer.objects.active = cageB
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(BASE, "prop4b_cage.blend")); log("saved prop4b_cage.blend")
S["variant_seconds"] = time.time() - tv; S["maxrss_raw"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
all_stats["4B"] = S
json.dump(all_stats, open(OUT_STATS, 'w'), indent=2); log("stats written (4B)")
log(f"=== 4B DONE in {S['variant_seconds']:.1f}s ===")
log("ALL DONE")
