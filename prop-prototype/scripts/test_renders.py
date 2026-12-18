"""Renders for Tests A and B: the fallback segments (both runs stopped at the
pre-cage completeness gate, so no fitted mesh exists; these render the raw
segment that ships under the spec fallback rule, from two cameras each)."""
import bpy, os, time
from mathutils import Vector

BASE = os.path.expanduser("~/splat2world-prop-prototype")
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete(use_global=False)

def make_mat(name, rgb):
    m = bpy.data.materials.new(name); m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*rgb, 1.0)
    m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
    return m

cam_data = bpy.data.cameras.new("CamT"); cam = bpy.data.objects.new("CamT", cam_data)
bpy.context.collection.objects.link(cam); bpy.context.scene.camera = cam
sun_data = bpy.data.lights.new("SunT", 'SUN'); sun_data.energy = 3.0
sun = bpy.data.objects.new("SunT", sun_data); bpy.context.collection.objects.link(sun)
sun.rotation_euler = (0.7, 0.2, 0.6)
bpy.context.scene.world = bpy.data.worlds.new("WT"); bpy.context.scene.world.use_nodes = True
bpy.context.scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'; scene.render.resolution_x = 768; scene.render.resolution_y = 768

def shoot(ob, loc, tgt, lens, path):
    cam.location = Vector(loc)
    cam.rotation_euler = (Vector(tgt) - cam.location).to_track_quat('-Z', 'Y').to_euler()
    cam.data.lens = lens
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True); log("rendered", path)

def do(path, name, centre, d1, d2, rgb):
    bpy.ops.wm.ply_import(filepath=path)
    ob = bpy.context.active_object; ob.name = name
    ob.data.materials.clear(); ob.data.materials.append(make_mat(name + "Mat", rgb))
    log("imported", name, "verts", len(ob.data.vertices))
    c = Vector(centre)
    shoot(ob, c + Vector(d1), c, 50, os.path.join(BASE, f"render_{name}_original.png"))
    shoot(ob, c + Vector(d2), c, 50, os.path.join(BASE, f"render_{name}_original_zoom.png"))
    bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True)
    bpy.ops.object.delete(use_global=False)

# truck target: bbox x[-1.854,0.286] y[-0.362,0.328] z[0.056,0.547]
do(os.path.join(BASE, "truck_target.ply"), "truck", (-0.78, -0.02, 0.28), (2.6, -2.6, 1.6), (1.35, -1.35, 0.85), (0.62, 0.60, 0.58))
# seg target (object_000 background sheet): bbox x[-21.6,21.6] y[-8.5,8.5] z[0,5.84]
do(os.path.join(BASE, "seg_target.ply"), "seg", (0, 0, 2.2), (30, -30, 19), (16, -16, 10), (0.58, 0.62, 0.55))
log("ALL DONE")
