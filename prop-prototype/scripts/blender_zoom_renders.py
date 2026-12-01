import bpy, os, time
from mathutils import Vector
t0=time.time()
def log(*a): print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)
BASE=os.path.expanduser("~/splat2world-prop-prototype")
bpy.ops.wm.open_mainfile(filepath=os.path.join(BASE,"prop_cage.blend"))
orig=bpy.data.objects["CropOriginal"]; cage=bpy.data.objects["PropCage"]
cam=bpy.data.objects["Cam"]
cam.location=Vector((4.6,-4.6,2.9))
target=Vector((0.0,0.0,-0.1))
cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
cam.data.lens=50
scene=bpy.context.scene
scene.render.engine='BLENDER_EEVEE'
scene.render.resolution_x=768; scene.render.resolution_y=768
orig.hide_render=True; cage.hide_render=False
scene.render.filepath=os.path.join(BASE,"render_fitted_zoom.png")
bpy.ops.render.render(write_still=True); log("zoom fitted done")
orig.hide_render=False; cage.hide_render=True
scene.render.filepath=os.path.join(BASE,"render_original_zoom.png")
bpy.ops.render.render(write_still=True); log("zoom original done")
log("ALL DONE")
