# janim look: lighting fitted from the reference and its white flashes (no words are added).
# Run inside Blender with BASE set. Changes only the janim scene.
import bpy, json, math
import numpy as np

sc = next(s for s in bpy.data.scenes if s.get("janim_scene"))
cfg = json.load(open(BASE + "/fit/light.json"))
alpha = np.load(BASE + "/fit/seg.npz")["alpha"]

def lin(v):
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
def hexlin(h):
    return [lin(int(h[i:i+2], 16) / 255) for i in (1, 3, 5)]

def shaded(name, colour, floor_k, gain):
    m = bpy.data.materials["janim_" + name]
    nt = m.node_tree; nt.nodes.clear()
    new = nt.nodes.new
    out = new("ShaderNodeOutputMaterial"); em = new("ShaderNodeEmission")
    nt.links.new(em.outputs[0], out.inputs[0])
    geo = new("ShaderNodeNewGeometry")
    def math_(op, a, b):
        n = new("ShaderNodeMath"); n.operation = op
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)): n.inputs[i].default_value = v
            else: nt.links.new(v, n.inputs[i])
        return n.outputs[0]
    k = cfg["amb"]
    for key in ("L1", "L2"):
        dot = new("ShaderNodeVectorMath"); dot.operation = "DOT_PRODUCT"
        nt.links.new(geo.outputs["Normal"], dot.inputs[0])
        dot.inputs[1].default_value = cfg[key]
        k = math_("ADD", math_("MAXIMUM", dot.outputs["Value"], 0.0), k)
    k = math_("MULTIPLY", math_("MAXIMUM", k, floor_k), gain)
    mul = new("ShaderNodeVectorMath"); mul.operation = "SCALE"
    mul.inputs[0].default_value = hexlin(colour)
    nt.links.new(k, mul.inputs["Scale"])
    nt.links.new(mul.outputs[0], em.inputs["Color"])

for face, colour in cfg["base"].items():
    shaded("RM_Face_" + face, colour, 0.30, 1.0)    # floor: shadowed faces stay coloured, as in the video
    shaded("RM_Edge_" + face, colour, 0.85, 2.5)     # the bright rim along every edge

cam = sc.objects["RM_Camera"]
cam.data.dof.use_dof = False          # a lens blur would also smear the caption and flash planes
sc.render.filter_size = 2.2           # slightly soft, like the compressed reference

# ---------- screen-space planes in front of the camera ----------
JOB = json.load(open(BASE + "/job.json"))
FPX, CX, CY = JOB["camera"]["f"], JOB["camera"]["cx"], JOB["camera"]["cy"]
def screen_plane(name, box, depth, mat):
    old = sc.objects.get(name)
    if old: bpy.data.objects.remove(old, do_unlink=True)
    u0, v0, u1, v1 = box
    def p(u, v): return ((u - CX) / FPX * depth, -(v - CY) / FPX * depth, -depth)
    me = bpy.data.meshes.new(name)
    me.from_pydata([p(u0, v1), p(u1, v1), p(u1, v0), p(u0, v0)], [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new()
    for loop, c in zip(uv.data, [(0, 0), (1, 0), (1, 1), (0, 1)]): loop.uv = c
    me.materials.append(mat)
    o = bpy.data.objects.new(name, me); sc.collection.objects.link(o)
    o.parent = cam
    o.visible_shadow = False
    return o

def overlay_material(name):
    name = "janim_" + name
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True; m.surface_render_method = "BLENDED"
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent"); em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(tr.outputs[0], mix.inputs[1]); nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    return m, nt, mix, em

flash, nt, mix, em = overlay_material("RM_FlashMat")
em.inputs["Color"].default_value = (lin(253/255),) * 3 + (1,)
# the reference fades in screen (sRGB) values; convert to the linear factor that gives the same backdrop
bg, white = lin(60/255), lin(253/255)
for f in range(len(alpha)):
    a = float(alpha[f])
    target = lin((60 * (1 - a) + 253 * a) / 255)
    mix.inputs[0].default_value = max(0.0, min(1.0, (target - bg) / (white - bg))) if a > 0.005 else 0.0
    mix.inputs[0].keyframe_insert("default_value", frame=f)

screen_plane("RM_Flash", (-30, -30, 750, 1310), 2.0, flash)
print("look updated")
