import bpy, mathutils, numpy as np, json, os, time
from mathutils import Matrix, Vector

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

BASE = os.path.expanduser("~/splat2world-prop-prototype")
CROP = os.path.join(BASE, "tower_crop.ply")
TARGET = os.path.join(BASE, "tower_only.ply")
FEATURES = os.path.join(BASE, "feature_lines2.json")
OUT_BLEND = os.path.join(BASE, "prop2_cage.blend")
OUT_GLB = os.path.join(BASE, "prop2.glb")
OUT_CAGE_PLY = os.path.join(BASE, "prop2_cage.ply")
OUT_SUBD_PLY = os.path.join(BASE, "prop2_subdivided.ply")
OUT_STATS = os.path.join(BASE, "fit_stats2.json")

VOXEL = 0.09
SNAP_TOL = 0.09      # = voxel size: cage vertex within this (r,z) distance of a fitted circle is projected onto it
stats = {}

E1 = np.array([0.9999, 0.0091, 0.0135]); E2 = np.array([0.0, -0.8312, 0.5560]); U = np.array([0.0163, -0.5559, -0.8311])
E1 = E1/np.linalg.norm(E1); U = U/np.linalg.norm(U); E2 = E2/np.linalg.norm(E2)
CU, CV, OFF = 0.04, 1.32, 2.6369
Cw = CU*E1 + CV*E2 - OFF*U
Mrot = Matrix((tuple(E1), tuple(E2), tuple(U)))
M = Mrot.to_4x4(); M.translation = -(Mrot @ Vector(tuple(Cw)))

bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete(use_global=False)

def import_local(path, name):
    bpy.ops.wm.ply_import(filepath=path)
    ob = bpy.context.active_object; ob.name = name
    ob.data.transform(M); ob.matrix_world = Matrix.Identity(4)
    log("imported", name, "verts", len(ob.data.vertices), "polys", len(ob.data.polygons))
    return ob

orig = import_local(CROP, "CropOriginal")
target = import_local(TARGET, "TowerOnly")

# ---------- cage from tower-only target ----------
bpy.ops.object.select_all(action='DESELECT'); target.select_set(True)
bpy.context.view_layer.objects.active = target
bpy.ops.object.duplicate()
cage = bpy.context.active_object; cage.name = "PropCage2"
cage.data.remesh_voxel_size = VOXEL; cage.data.remesh_voxel_adaptivity = 0.0
bpy.ops.object.select_all(action='DESELECT'); cage.select_set(True)
bpy.context.view_layer.objects.active = cage
log(f"voxel remesh at {VOXEL} ...")
bpy.ops.object.voxel_remesh()
quad_frac = sum(1 for p in cage.data.polygons if len(p.vertices) == 4) / max(1, len(cage.data.polygons))
stats.update({"cage_verts_voxel": len(cage.data.vertices), "cage_faces_voxel": len(cage.data.polygons),
              "cage_quad_fraction": quad_frac, "voxel_size": VOXEL})
log("cage:", stats["cage_verts_voxel"], "verts,", stats["cage_faces_voxel"], "faces, quad frac", round(quad_frac, 3))

# ---------- shrinkwrap fit ----------
sw = cage.modifiers.new("FitToScan", 'SHRINKWRAP'); sw.target = target
sw.wrap_method = 'NEAREST_SURFACEPOINT'; sw.offset = 0.0
bpy.ops.object.modifier_apply(modifier=sw.name)
stats["cage_verts"] = len(cage.data.vertices); stats["cage_faces"] = len(cage.data.polygons)
log("shrinkwrap applied")

# ---------- helpers ----------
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
def summarize(name, d):
    s = {"mean": float(d.mean()), "median": float(np.median(d)), "p95": float(np.percentile(d, 95)),
         "max": float(d.max()), "n": int(len(d))}
    stats[name] = s; log(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
    return s

rng = np.random.default_rng(11)
target_co = mesh_co(target.data)
tgt_samp_idx = rng.choice(len(target_co), min(300000, len(target_co)), replace=False)
kd_target = build_kd(target_co[tgt_samp_idx])
target_normals_samp = mesh_normals(target.data)[tgt_samp_idx]

def evaluated_mesh():
    dg = bpy.context.evaluated_depsgraph_get()
    ev = cage.evaluated_get(dg)
    m = bpy.data.meshes.new_from_object(ev); m.calc_loop_triangles()
    return m

def signed_bias(ev_co, n_samp=60000):
    q = ev_co[rng.choice(len(ev_co), min(n_samp, len(ev_co)), replace=False)]
    signed = np.empty(len(q))
    for i, co in enumerate(q):
        loc, idx, d = kd_target.find(tuple(co))
        signed[i] = np.dot(np.array(co) - np.array(loc), target_normals_samp[idx])
    return float(signed.mean()), float(np.abs(signed).mean())

# ---------- subdivision + bias BEFORE compensation ----------
sub = cage.modifiers.new("CatmullClark", 'SUBSURF'); sub.subdivision_type = 'CATMULL_CLARK'
sub.levels = 2; sub.render_levels = 2
ev0 = evaluated_mesh(); ev0_co = mesh_co(ev0)
bias_before, absb_before = signed_bias(ev0_co)
stats["bias_before_mean_signed"] = bias_before; stats["bias_before_mean_abs"] = absb_before
stats["subd_verts_before_comp"] = len(ev0_co)
log(f"signed bias BEFORE compensation: mean {bias_before:+.4f} (negative = fitted surface inside target), mean abs {absb_before:.4f}")
bpy.data.meshes.remove(ev0)

# ---------- compensation: offset cage verts along normals by -bias ----------
if abs(bias_before) > 1e-5:
    me = cage.data
    nr = mesh_normals(me)
    co = mesh_co(me)
    co2 = co + nr * (-bias_before)
    me.vertices.foreach_set("co", co2.astype(np.float32).ravel())
    me.update()
    stats["compensation_offset_applied"] = float(-bias_before)
    log(f"applied cage offset {-bias_before:+.4f} along vertex normals")
else:
    stats["compensation_offset_applied"] = 0.0

# ---------- snap cage vertices onto fitted feature circles ----------
feat = json.load(open(FEATURES))
circles = [c for c in feat["circles_b_fine_bins"] if c["n_points"] >= 600 and c["residual_median"] <= 0.04]
stats["circles_used"] = circles
log(f"feature circles used for snap/crease: {len(circles)}")
me = cage.data
co = mesh_co(me)
assign = np.full(len(co), -1, dtype=np.int32)
rr = np.hypot(co[:, 0], co[:, 1]); zz = co[:, 2]
best = np.full(len(co), 1e9)
for ci, c in enumerate(circles):
    d = np.hypot(rr - c["radius"], zz - c["height_z"])
    m = (d < SNAP_TOL) & (d < best)
    assign[m] = ci; best[m] = d[m]
snapped = assign >= 0
co2 = co.copy()
idx = np.where(snapped)[0]
scale = np.ones(len(co)); scale[idx] = np.array([circles[assign[i]]["radius"] for i in idx]) / np.maximum(rr[idx], 1e-9)
co2[idx, 0] = co[idx, 0]*scale[idx]; co2[idx, 1] = co[idx, 1]*scale[idx]
co2[idx, 2] = np.array([circles[assign[i]]["height_z"] for i in idx])
me.vertices.foreach_set("co", co2.astype(np.float32).ravel()); me.update()
per_circle = {int(ci): int((assign == ci).sum()) for ci in range(len(circles))}
stats["snapped_vertices"] = int(snapped.sum()); stats["snapped_per_circle"] = per_circle
stats["snap_tolerance"] = SNAP_TOL
log(f"snapped {int(snapped.sum())} cage vertices onto feature circles; per circle: {per_circle}")

# ---------- crease ONLY edges whose endpoints share a feature circle ----------
attr = me.attributes.get("crease_edge") or me.attributes.new("crease_edge", 'FLOAT', 'EDGE')
n_creased = 0
for e in me.edges:
    a0, a1 = assign[e.vertices[0]], assign[e.vertices[1]]
    if a0 >= 0 and a0 == a1:
        attr.data[e.index].value = 1.0; n_creased += 1
stats["cage_edges"] = len(me.edges); stats["creased_edges"] = n_creased
stats["creased_fraction"] = n_creased / max(1, len(me.edges))
log(f"creased edges: {n_creased} of {len(me.edges)} ({100*stats['creased_fraction']:.2f}%)")

# ---------- final evaluated subdivided mesh ----------
ev = evaluated_mesh(); ev_co = mesh_co(ev)
stats["subd_verts"] = len(ev_co); stats["subd_faces_tri"] = len(ev.loop_triangles)
log("subdivided:", stats["subd_verts"], "verts,", stats["subd_faces_tri"], "tris")
bias_after, absb_after = signed_bias(ev_co)
stats["bias_after_mean_signed"] = bias_after; stats["bias_after_mean_abs"] = absb_after
log(f"signed bias AFTER compensation+snap: mean {bias_after:+.4f}, mean abs {absb_after:.4f}")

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
write_ply(OUT_SUBD_PLY, ev)
write_ply(OUT_CAGE_PLY, cage.data)

# ---------- fit stats: object-only AND ground-included (iter1 protocol) ----------
kd_sub = build_kd(ev_co)
q = target_co[rng.choice(len(target_co), min(150000, len(target_co)), replace=False)]
summarize("obj_coverage_target_to_subd", dists(q, kd_sub))
q2 = ev_co[rng.choice(len(ev_co), min(150000, len(ev_co)), replace=False)]
summarize("obj_overshoot_subd_to_target", dists(q2, kd_target))
orig_co = mesh_co(orig.data)
q3 = orig_co[rng.choice(len(orig_co), min(150000, len(orig_co)), replace=False)]
summarize("full_coverage_crop_to_subd", dists(q3, kd_sub))
orig_samp = orig_co[rng.choice(len(orig_co), min(300000, len(orig_co)), replace=False)]
kd_orig = build_kd(orig_samp)
q4 = ev_co[rng.choice(len(ev_co), min(150000, len(ev_co)), replace=False)]
summarize("full_overshoot_subd_to_crop", dists(q4, kd_orig))

with open(OUT_STATS, 'w') as f: json.dump(stats, f, indent=2)
log("stats written")

# ---------- materials, cameras, renders (Eevee; same cameras as iteration 1) ----------
def make_mat(name, rgb):
    m = bpy.data.materials.new(name); m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*rgb, 1.0)
    m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
    return m
for ob, nm, rgb in ((orig, "ScanGrey", (0.62, 0.60, 0.58)), (cage, "PropTint2", (0.45, 0.62, 0.85))):
    ob.data.materials.clear(); ob.data.materials.append(make_mat(nm, rgb))
target.hide_render = True; target.hide_viewport = True

cam_data = bpy.data.cameras.new("Cam2"); cam = bpy.data.objects.new("Cam2", cam_data)
bpy.context.collection.objects.link(cam); bpy.context.scene.camera = cam
sun_data = bpy.data.lights.new("Sun2", 'SUN'); sun_data.energy = 3.0
sun = bpy.data.objects.new("Sun2", sun_data); bpy.context.collection.objects.link(sun)
sun.rotation_euler = (0.7, 0.2, 0.6)
bpy.context.scene.world = bpy.data.worlds.new("W2"); bpy.context.scene.world.use_nodes = True
bpy.context.scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'; scene.render.resolution_x = 768; scene.render.resolution_y = 768

def shoot(loc, tgt, lens, path, show_cage):
    cam.location = Vector(loc)
    cam.rotation_euler = (Vector(tgt) - cam.location).to_track_quat('-Z', 'Y').to_euler()
    cam.data.lens = lens
    cage.hide_render = not show_cage; orig.hide_render = show_cage
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True); log("rendered", path)

shoot((8.2, -8.2, 5.2), (0, 0, 0), 50, os.path.join(BASE, "render_fitted2.png"), True)
shoot((8.2, -8.2, 5.2), (0, 0, 0), 50, os.path.join(BASE, "render_original2.png"), False)
shoot((4.6, -4.6, 2.9), (0, 0, -0.1), 50, os.path.join(BASE, "render_fitted2_zoom.png"), True)
shoot((4.6, -4.6, 2.9), (0, 0, -0.1), 50, os.path.join(BASE, "render_original2_zoom.png"), False)
orig.hide_render = False; cage.hide_render = False

bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND); log("saved blend")
bpy.ops.object.select_all(action='DESELECT'); cage.select_set(True)
bpy.context.view_layer.objects.active = cage
bpy.ops.export_scene.gltf(filepath=OUT_GLB, use_selection=True, export_apply=True)
log("exported GLB ->", OUT_GLB)
log("ALL DONE")
