import bpy, bmesh, mathutils, numpy as np, json, os, time, sys
from mathutils import Matrix, Vector

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

BASE = os.path.expanduser("~/splat2world-prop-prototype")
CROP = os.path.join(BASE, "tower_crop.ply")
SHARP = os.path.join(BASE, "sharp_points_local.npy")
OUT_BLEND = os.path.join(BASE, "prop_cage.blend")
OUT_GLB = os.path.join(BASE, "prop.glb")
OUT_CAGE_PLY = os.path.join(BASE, "prop_cage.ply")
OUT_SUBD_PLY = os.path.join(BASE, "prop_subdivided.ply")
OUT_STATS = os.path.join(BASE, "fit_stats.json")
RENDER_FIT = os.path.join(BASE, "render_fitted.png")
RENDER_ORIG = os.path.join(BASE, "render_original.png")

VOXEL = 0.09          # cage voxel size: ~3-4 voxels across a ~0.3-unit column, ~1/30 of slab radius
CREASE_DIST = 0.05    # cage edge midpoint must be this close to a sharp-edge sample point
ANGLE_NOTE = "sharp points computed on ai-gpu: crop edges with face-normal angle >= 35 deg"

# local frame from ai-gpu analysis (ground-plane RANSAC + COLMAP camera look-at)
E1 = np.array([0.9999, 0.0091, 0.0135]); E2 = np.array([0.0, -0.8312, 0.5560]); U = np.array([0.0163, -0.5559, -0.8311])
E1 = E1/np.linalg.norm(E1); U = U/np.linalg.norm(U); E2 = E2/np.linalg.norm(E2)
CU, CV, OFF = 0.04, 1.32, 2.6369
Cw = CU*E1 + CV*E2 - OFF*U   # world point at tower centre, ground height

stats = {}

# ---------- clean scene ----------
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
for coll in (bpy.data.meshes, bpy.data.cameras, bpy.data.lights):
    pass

# ---------- import crop ----------
log("importing crop PLY ...")
bpy.ops.wm.ply_import(filepath=CROP)
orig = bpy.context.active_object
orig.name = "CropOriginal"
log("imported:", orig.name, "verts", len(orig.data.vertices), "polys", len(orig.data.polygons))

# transform both copies to local (u, v, height) frame: tower centre at origin, up = +Z
Mrot = Matrix((tuple(E1), tuple(E2), tuple(U)))
M = Mrot.to_4x4()
trans = -(Mrot @ Vector(tuple(Cw)))
M.translation = trans
orig.data.transform(M)
orig.matrix_world = Matrix.Identity(4)
log("transformed crop to local frame; bounds:",
    [tuple(round(c,2) for c in orig.dimensions)], "location", tuple(orig.location))

# ---------- duplicate for cage ----------
bpy.ops.object.select_all(action='DESELECT')
orig.select_set(True)
bpy.context.view_layer.objects.active = orig
bpy.ops.object.duplicate()
cage = bpy.context.active_object
cage.name = "PropCage"
log("duplicated cage")

# ---------- voxel remesh (coarse quad-dominant cage) ----------
cage.data.remesh_voxel_size = VOXEL
cage.data.remesh_voxel_adaptivity = 0.0
bpy.context.view_layer.objects.active = cage
bpy.ops.object.select_all(action='DESELECT')
cage.select_set(True)
log(f"voxel remesh at {VOXEL} ...")
bpy.ops.object.voxel_remesh()
log("cage after voxel remesh: verts", len(cage.data.vertices), "polys", len(cage.data.polygons))
quad_frac = sum(1 for p in cage.data.polygons if len(p.vertices) == 4) / max(1, len(cage.data.polygons))
log("cage quad fraction:", round(quad_frac, 3))
stats["cage_verts_voxel"] = len(cage.data.vertices)
stats["cage_faces_voxel"] = len(cage.data.polygons)
stats["cage_quad_fraction"] = quad_frac
stats["voxel_size"] = VOXEL

# ---------- shrinkwrap fit to original crop ----------
log("shrinkwrap cage -> original ...")
sw = cage.modifiers.new("FitToScan", 'SHRINKWRAP')
sw.target = orig
sw.wrap_method = 'NEAREST_SURFACEPOINT'
sw.offset = 0.0
bpy.context.view_layer.objects.active = cage
bpy.ops.object.modifier_apply(modifier=sw.name)
log("shrinkwrap applied. cage verts", len(cage.data.vertices), "polys", len(cage.data.polygons))
stats["cage_verts"] = len(cage.data.vertices)
stats["cage_faces"] = len(cage.data.polygons)

# ---------- crease transfer (proximity approximation) ----------
log("loading sharp points ...")
sharp = np.load(SHARP)
log("sharp sample points:", sharp.shape)
kd = mathutils.kdtree.KDTree(len(sharp))
for i, co in enumerate(sharp):
    kd.insert(tuple(co), i)
kd.balance()
log("kd balanced")
me = cage.data
attr = me.attributes.get("crease_edge")
if attr is None:
    attr = me.attributes.new("crease_edge", 'FLOAT', 'EDGE')
n_creased = 0
verts = me.vertices
for e in me.edges:
    v0 = verts[e.vertices[0]].co; v1 = verts[e.vertices[1]].co
    mid = (v0 + v1) * 0.5
    co, idx, dist = kd.find(mid)
    if dist < CREASE_DIST:
        attr.data[e.index].value = 1.0
        n_creased += 1
log(f"creased edges: {n_creased} of {len(me.edges)} ({100.0*n_creased/max(1,len(me.edges)):.1f}%) at dist<{CREASE_DIST}")
stats["cage_edges"] = len(me.edges)
stats["creased_edges"] = n_creased
stats["crease_dist_threshold"] = CREASE_DIST

# ---------- subdivision surface (Catmull-Clark, level 2) ----------
subd_levels = 2 if stats["cage_faces"] <= 80000 else 1
sub = cage.modifiers.new("CatmullClark", 'SUBSURF')
sub.subdivision_type = 'CATMULL_CLARK'
sub.levels = subd_levels
sub.render_levels = subd_levels
stats["subd_levels"] = subd_levels
log("subd modifier added, levels", subd_levels)

# ---------- evaluated subdivided mesh ----------
dg = bpy.context.evaluated_depsgraph_get()
ev = cage.evaluated_get(dg)
ev_mesh = bpy.data.meshes.new_from_object(ev)
ev_mesh.calc_loop_triangles()
log("subdivided: verts", len(ev_mesh.vertices), "triangles", len(ev_mesh.loop_triangles))
stats["subd_verts"] = len(ev_mesh.vertices)
stats["subd_faces_tri"] = len(ev_mesh.loop_triangles)

def write_ply(path, mesh, use_tris=True):
    vs = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", vs)
    vs = vs.reshape(-1, 3)
    if use_tris:
        mesh.calc_loop_triangles()
        tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", tris)
        tris = tris.reshape(-1, 3)
    else:
        tris = None
    with open(path, 'wb') as f:
        hdr = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(vs)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(tris)}\nproperty list uchar int vertex_indices\nend_header\n").encode()
        f.write(hdr)
        vs.astype('<f4').tofile(f)
        rec = np.empty((len(tris), 13), dtype=np.uint8)
        rec[:, 0] = 3
        rec[:, 1:] = tris.astype('<i4').view(np.uint8).reshape(len(tris), 12)
        rec.tofile(f)
    log("wrote", path, os.path.getsize(path), "bytes")

write_ply(OUT_SUBD_PLY, ev_mesh, use_tris=True)
# cage ply (triangulated copy for measurement convenience)
write_ply(OUT_CAGE_PLY, cage.data, use_tris=True)

# ---------- fit measurement with mathutils KDTree ----------
rng = np.random.default_rng(11)
orig_co = np.empty(len(orig.data.vertices) * 3, dtype=np.float32)
orig.data.vertices.foreach_get("co", orig_co)
orig_co = orig_co.reshape(-1, 3)
subd_co = np.empty(len(ev_mesh.vertices) * 3, dtype=np.float32)
ev_mesh.vertices.foreach_get("co", subd_co)
subd_co = subd_co.reshape(-1, 3)

def build_kd(arr):
    k = mathutils.kdtree.KDTree(len(arr))
    for i, co in enumerate(arr):
        k.insert(tuple(co), i)
    k.balance()
    return k

def dists(query_arr, kd):
    out = np.empty(len(query_arr), dtype=np.float64)
    for i, co in enumerate(query_arr):
        _, _, d = kd.find(tuple(co))
        out[i] = d
    return out

def summarize(name, d):
    s = {"mean": float(d.mean()), "median": float(np.median(d)),
         "p95": float(np.percentile(d, 95)), "max": float(d.max()), "n": int(len(d))}
    stats[name] = s
    log(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
    return s

N1 = min(150000, len(orig_co))
q1 = orig_co[rng.choice(len(orig_co), N1, replace=False)]
log("measuring crop -> subdivided (coverage) ...")
kd_sub = build_kd(subd_co)
summarize("dist_crop_to_subd", dists(q1, kd_sub))

sub_orig = orig_co[rng.choice(len(orig_co), min(300000, len(orig_co)), replace=False)]
log("measuring subdivided -> crop (overshoot), KD on 300k crop sample ...")
kd_orig = build_kd(sub_orig)
N2 = min(150000, len(subd_co))
q2 = subd_co[rng.choice(len(subd_co), N2, replace=False)]
summarize("dist_subd_to_crop", dists(q2, kd_orig))

with open(OUT_STATS, 'w') as f:
    json.dump(stats, f, indent=2)
log("stats written")

# ---------- materials + camera + renders ----------
def make_mat(name, rgb):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*rgb, 1.0)
    m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
    return m

orig.data.materials.clear(); orig.data.materials.append(make_mat("ScanGrey", (0.62, 0.60, 0.58)))
cage.data.materials.clear(); cage.data.materials.append(make_mat("PropTint", (0.45, 0.62, 0.85)))

cam_data = bpy.data.cameras.new("Cam")
cam = bpy.data.objects.new("Cam", cam_data)
bpy.context.collection.objects.link(cam)
cam.location = Vector((8.2, -8.2, 5.2))
target = Vector((0.0, 0.0, 0.0))
cam.rotation_euler = (target - cam.location).to_track_quat('-Z', 'Y').to_euler()
bpy.context.scene.camera = cam
sun_data = bpy.data.lights.new("Sun", 'SUN')
sun_data.energy = 3.0
sun = bpy.data.objects.new("Sun", sun_data)
bpy.context.collection.objects.link(sun)
sun.rotation_euler = (0.7, 0.2, 0.6)
bpy.context.scene.world = bpy.data.worlds.new("W")
bpy.context.scene.world.use_nodes = True
bpy.context.scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6

scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.render.resolution_x = 768
scene.render.resolution_y = 768
scene.render.film_transparent = False

orig.hide_render = True
cage.hide_render = False
scene.render.filepath = RENDER_FIT
log("rendering fitted ...")
bpy.ops.render.render(write_still=True)
log("rendered fitted ->", RENDER_FIT)

orig.hide_render = False
cage.hide_render = True
scene.render.filepath = RENDER_ORIG
log("rendering original ...")
bpy.ops.render.render(write_still=True)
log("rendered original ->", RENDER_ORIG)
orig.hide_render = False
cage.hide_render = False

# ---------- save blend + GLB ----------
bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
log("saved blend")
bpy.ops.object.select_all(action='DESELECT')
cage.select_set(True)
bpy.context.view_layer.objects.active = cage
bpy.ops.export_scene.gltf(filepath=OUT_GLB, use_selection=True, export_apply=True)
log("exported GLB ->", OUT_GLB)
log("ALL DONE")
