"""Headless Blender: build the janim scene from a fitted job, save janim.blend and render every frame."""
import bpy, os, sys

BASE = sys.argv[sys.argv.index("--") + 1]
HERE = os.path.dirname(os.path.abspath(__file__))
for name in ("blender_build.py", "blender_apply.py", "blender_look.py"):
    code = open(os.path.join(HERE, name), encoding="utf-8").read()
    exec(compile(code, name, "exec"), {"BASE": BASE})
sc = next(s for s in bpy.data.scenes if s.get("janim_scene"))
for other in [s for s in bpy.data.scenes if s != sc]:
    bpy.data.scenes.remove(other)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(BASE, "janim.blend"))
sc.render.image_settings.file_format = "PNG"
sc.eevee.taa_render_samples = 16
sc.render.filepath = os.path.join(BASE, "render", "")
bpy.ops.render.render(animation=True, scene=sc.name)
