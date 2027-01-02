"""Physics step: settle a reconstructed mesh with Physika.

Takes one reconstructed mesh (PLY, OBJ or glTF), assigns a material preset
from physika-adapter, drops it onto a floor in headless Blender through the
adapter's Blender route, and renders one still of the settled result.

    python physics_settle.py prop-prototype/truck_target.ply --material steel -o physics-out

Outputs in the output folder: rigid.baked.blend, rigid_report.json,
settled_final.png, settle_result.json (start and final positions, seconds).
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

RENDER_SCRIPT = r'''
import math, sys
import bpy

blend, png, frame = sys.argv[sys.argv.index("--") + 1:][:3]
bpy.ops.wm.open_mainfile(filepath=blend)
scene = bpy.context.scene
scene.frame_set(int(frame))
world = bpy.data.worlds.new("SettleWorld")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.08, 0.08, 0.09, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.25
scene.world = world
for obj in scene.objects:
    if obj.type != "MESH":
        continue
    mat = bpy.data.materials.new(obj.name + "Mat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.16, 0.17, 0.19, 1) if obj.name == "Floor" else (0.66, 0.5, 0.34, 1)
    bsdf.inputs["Roughness"].default_value = 0.85
    obj.data.materials.append(mat)
cam_data = bpy.data.cameras.new("SettleCam")
cam = bpy.data.objects.new("SettleCam", cam_data)
cam.location = (2.1, -2.1, 1.25)
cam.rotation_euler = (math.radians(64), 0, math.radians(45))
scene.collection.objects.link(cam)
scene.camera = cam
sun_data = bpy.data.lights.new("SettleSun", type="SUN")
sun = bpy.data.objects.new("SettleSun", sun_data)
sun.data.energy = 3.0
sun.rotation_euler = (math.radians(50), 0, math.radians(30))
scene.collection.objects.link(sun)
scene.render.engine = "CYCLES"
# Deliverable still at maximum quality: no reduced sample count.
# Adaptive sampling is off so every pixel takes the full sample
# count; the denoiser only cleans the converged result. PNG is
# written 16-bit lossless.
scene.cycles.samples = 4096
scene.cycles.use_adaptive_sampling = False
scene.cycles.use_denoising = True
scene.cycles.denoiser = "OPENIMAGEDENOISE"
scene.cycles.device = "CPU"
scene.render.resolution_x, scene.render.resolution_y = 800, 600
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_depth = "16"
scene.render.image_settings.compression = 0
scene.render.filepath = png
bpy.ops.render.render(write_still=True)
print("SETTLE_RENDER_DONE", png)
'''


def settle_reconstructed_mesh(mesh_path, output, material: str = "steel",
                                frames: int = 48, drop_height: float = 3.0) -> dict:
    from physika_adapter import blender, preset

    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    p = preset(material)
    start = time.perf_counter()
    report = blender.bake_mesh_settle(mesh_path, out, frames=frames,
                                      mass=p.mass_for_volume(1.0), drop_height=drop_height)
    final = report["final_locations"]["SettleMesh"]
    render_script = out / "render_still.py"
    render_script.write_text(RENDER_SCRIPT)
    png = out / "settled_final.png"
    proc = subprocess.run(
        [blender.find_blender(), "-b", "--disable-autoexec", "--python-exit-code", "1",
         "--python", str(render_script), "--", report["blend"], str(png), str(frames)],
        capture_output=True, text=True, timeout=1200)
    if proc.returncode or not png.exists():
        raise RuntimeError("Still render failed:\n" + (proc.stdout + proc.stderr)[-2000:])
    result = {"mesh": str(mesh_path), "material": material,
              "density_kg_m3": p.density, "friction": p.friction,
              "frames": frames, "drop_height": drop_height,
              "final_location": final, "settled_below_drop": final[2] < drop_height,
              "blend": report["blend"], "still": str(png),
              "seconds": time.perf_counter() - start}
    (out / "settle_result.json").write_text(json.dumps(result, indent=1))
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mesh")
    ap.add_argument("--material", default="steel")
    ap.add_argument("-o", "--output", default="physics-out")
    ap.add_argument("--frames", type=int, default=48)
    args = ap.parse_args(argv)
    print(json.dumps(settle_reconstructed_mesh(args.mesh, args.output, args.material,
                                               frames=args.frames), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
