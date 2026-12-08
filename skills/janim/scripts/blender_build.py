# janim: matched camera, floor and R6 rig in their own scene. Run inside Blender with BASE set.
import bpy, bmesh, math
from mathutils import Vector

import json
JOB = json.load(open(BASE + "/job.json"))
N = JOB["n"]
LETTERS = bool(JOB.get("face_letters", False))
F_PX, VPX, VPY = JOB["camera"]["f"], JOB["camera"]["cx"], JOB["camera"]["cy"]
CAM = Vector(JOB["camera"]["pos"])
TILE = 3.50
COL0 = 0.113          # a column boundary (world x)
ROW0 = -6.56          # a row boundary (world y)

for old in [s_ for s_ in bpy.data.scenes if s_.get("janim_scene")]:      # only ever replace a scene janim made
    for o in list(old.collection.all_objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.scenes.remove(old)
sc = bpy.data.scenes.new("janim")
sc["janim_scene"] = True
bpy.context.window.scene = sc

def lin(h):
    def c(v):
        v /= 255
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    h = h.lstrip("#")
    return (c(int(h[0:2], 16)), c(int(h[2:4], 16)), c(int(h[4:6], 16)), 1.0)

def link(o, parent=None):
    sc.collection.objects.link(o)
    if parent:
        o.parent = parent
    return o

def mat(name, color, shade=False, fog=False, gain=1.0):
    name = "janim_" + name
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(em.outputs[0], out.inputs[0])
    col = [min(1, v * gain) for v in lin(color)[:3]] + [1]
    def math_(op, a, b=None, clamp=False):
        n = nt.nodes.new("ShaderNodeMath"); n.operation = op; n.use_clamp = clamp
        for i, v in enumerate((a, b)):
            if v is None: continue
            if isinstance(v, (int, float)): n.inputs[i].default_value = v
            else: nt.links.new(v, n.inputs[i])
        return n.outputs[0]
    if shade:   # baked key light: lit front = 1.0, grazing = 0.35
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        dot = nt.nodes.new("ShaderNodeVectorMath"); dot.operation = "DOT_PRODUCT"
        nt.links.new(geo.outputs["Normal"], dot.inputs[0])
        dot.inputs[1].default_value = Vector((-0.25, -1.0, 0.45)).normalized()
        k = math_("ADD", math_("MULTIPLY", math_("MAXIMUM", dot.outputs["Value"], 0.0), 0.74), 0.35)
        mul = nt.nodes.new("ShaderNodeVectorMath"); mul.operation = "SCALE"
        mul.inputs[0].default_value = col[:3]
        nt.links.new(k, mul.inputs["Scale"])
        nt.links.new(mul.outputs[0], em.inputs["Color"])
    elif fog:   # floor fades into the backdrop with distance
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(geo.outputs["Position"], sep.inputs[0])
        t = math_("DIVIDE", math_("SUBTRACT", sep.outputs["Y"], 18.0), 38.0, clamp=True)
        mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"
        nt.links.new(t, mix.inputs[0])
        mix.inputs[6].default_value = col
        mix.inputs[7].default_value = lin("#3c3c3c")
        nt.links.new(mix.outputs[2], em.inputs["Color"])
    else:
        em.inputs["Color"].default_value = col
    return m

def mesh_obj(name, verts, faces, mats, midx, parent=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    for m in mats: me.materials.append(m)
    for p, i in zip(me.polygons, midx): p.material_index = i
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me); bm.free()
    return link(bpy.data.objects.new(name, me), parent)

# ---------- render settings ----------
sc.render.resolution_x, sc.render.resolution_y = 720, 1280
sc.render.fps = max(1, round(JOB["fps"]))
sc.render.fps_base = sc.render.fps / JOB["fps"]
sc.frame_start, sc.frame_end = 0, N - 1
sc.view_settings.view_transform = "Standard"
w = bpy.data.worlds.new("RM_World"); sc.world = w
w.use_nodes = True
bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs["Color"].default_value = lin("#3c3c3c"); bg.inputs["Strength"].default_value = 1.0

# ---------- camera ----------
cam = bpy.data.cameras.new("RM_Camera")
cam.sensor_fit = "VERTICAL"; cam.sensor_height = 36.0
cam.lens = F_PX * 36.0 / 1280
cam.shift_x = (360 - VPX) / 1280
cam.shift_y = (VPY - 640) / 1280
co = link(bpy.data.objects.new("RM_Camera", cam))
co.location = CAM; co.rotation_euler = (math.radians(90), 0, 0)
sc.camera = co

# ---------- floor ----------
dark, light = mat("RM_TileDark", "#4e4e4e", fog=True), mat("RM_TileLight", "#717171", fog=True)
verts, faces, idx = [], [], []
for i in range(-16, 16):
    for j in range(-3, 22):
        x0, y0 = COL0 + i * TILE, ROW0 + j * TILE
        n = len(verts)
        verts += [(x0, y0, 0), (x0 + TILE, y0, 0), (x0 + TILE, y0 + TILE, 0), (x0, y0 + TILE, 0)]
        faces.append((n, n + 1, n + 2, n + 3))
        idx.append(0 if (i == -1 and j == 0) or (i + 1 + j) % 2 == 0 else 1)
mesh_obj("RM_Floor", verts, faces, [dark, light], idx)

def world_of(px, py):
    d = F_PX * CAM.z / (py - VPY)
    return CAM.x + (px - VPX) * d / F_PX, CAM.y + d

crosses = [(78,1172,"#a17c0f"),(540,1173,"#4da614"),(134,1067,"#af0032"),(505,1067,"#9a7614"),
           (174,996,"#937319"),(483,996,"#a60032"),(691,907,"#816a30"),(655,876,"#5c8047"),
           (31,876,"#2a5c80"),(628,852,"#2f8056"),(65,851,"#704a7c"),(605,832,"#508576"),
           (93,832,"#7a2c5e"),(116,814,"#80606a")]
fill = ["#a17c0f", "#af0032", "#4da614", "#2a5c80", "#704a7c", "#2f8056"]
known = {}
for px, py, c in crosses:
    x, y = world_of(px, py)
    known[(math.floor((x - COL0) / TILE), math.floor((y - ROW0) / TILE))] = c
for i in range(-9, 9):
    for j in range(-1, 11):
        c = known.get((i, j), fill[(i * 5 + j * 3) % len(fill)])
        x, y = COL0 + (i + .5) * TILE, ROW0 + (j + .5) * TILE
        m = mat("RM_Cross_" + c[1:], c)
        for k, (hx, hy) in enumerate(((0.38, 0.06), (0.05, 0.38))):
            z = 0.004 + k * 0.001
            mesh_obj("RM_Cross", [(x-hx,y-hy,z),(x+hx,y-hy,z),(x+hx,y+hy,z),(x-hx,y+hy,z)], [(0,1,2,3)], [m], [0])

# ---------- R6 rig (joint empties = Motor6D pivots) ----------
FACE = {  # key: (axis, sign, base colour)   character faces -Y; its left is +X
    "F": (1, -1, "#a60913"), "B": (1, 1, "#0f6aa8"), "L": (0, 1, "#d7ab0c"),
    "R": (0, -1, "#0ea64a"), "U": (2, 1, "#2690c8"), "D": (2, -1, "#d98a12")}
fm = [mat("RM_Face_" + k, v[2], shade=True) for k, v in FACE.items()]
em_ = [mat("RM_Edge_" + k, v[2], shade=True, gain=1.7) for k, v in FACE.items()]
keys = list(FACE)

def box(name, size, parent, offset, b=0.045):
    h = [s / 2 for s in size]
    V, F, I, vid = [], [], [], {}
    def v(corner, axis):   # vertex of `corner` lying on the face normal to `axis`
        k = (corner, axis)
        if k not in vid:
            p = [corner[a] * (h[a] - (0 if a == axis else b)) for a in range(3)]
            vid[k] = len(V); V.append(p)
        return vid[k]
    def key_of(axis, s):
        return next(n for n, f in enumerate(keys) if FACE[f][0] == axis and FACE[f][1] == s)
    for axis in range(3):
        u, w_ = [a for a in range(3) if a != axis]
        for s in (-1, 1):
            quad = []
            for su, sw in ((-1,-1),(1,-1),(1,1),(-1,1)):
                c = [0,0,0]; c[axis] = s; c[u] = su; c[w_] = sw
                quad.append(v(tuple(c), axis))
            F.append(quad); I.append(key_of(axis, s))
    for a1, a2 in ((0,1),(0,2),(1,2)):
        a3 = 3 - a1 - a2
        for s1 in (-1,1):
            for s2 in (-1,1):
                c0 = [0,0,0]; c0[a1], c0[a2], c0[a3] = s1, s2, -1
                c1 = list(c0); c1[a3] = 1
                F.append([v(tuple(c0),a1), v(tuple(c1),a1), v(tuple(c1),a2), v(tuple(c0),a2)])
                pref = (a1, s1) if (a1 == 1 or a2 != 1) else (a2, s2)
                I.append(6 + key_of(*pref))
    for sx in (-1,1):
        for sy in (-1,1):
            for sz in (-1,1):
                c = (sx,sy,sz)
                F.append([v(c,0), v(c,1), v(c,2)]); I.append(6 + key_of(1, sy))
    o = mesh_obj(name, V, F, fm + em_, I, parent)
    o.location = offset
    return o

white = mat("RM_Text", "#e8e8e8")
ROT = {"F": (90,0,0), "B": (90,0,180), "L": (90,0,90), "R": (90,0,-90), "U": (0,0,0), "D": (180,0,0)}
def label(part, size, face, text, s):
    if not LETTERS:
        return
    axis, sign, _ = FACE[face]
    cu = bpy.data.curves.new("RM_Lbl", "FONT")
    cu.body = text; cu.size = s; cu.align_x = "CENTER"; cu.align_y = "CENTER"
    cu.materials.append(white)
    t = link(bpy.data.objects.new("RM_Lbl", cu), part)
    p = [0,0,0]; p[axis] = sign * (size[axis] / 2 + 0.004)
    t.location = p; t.rotation_euler = [math.radians(a) for a in ROT[face]]

def empty(name, parent, loc, size=0.15):
    e = bpy.data.objects.new(name, None); e.empty_display_size = size
    e.location = loc; e.rotation_mode = "XYZ"
    return link(e, parent)

root = empty("RM_Root", None, (0, 0, 3.11), 1.0)          # HumanoidRootPart
jt = empty("RM_J_Torso", root, (0, 0, 0), 0.6)             # RootJoint
torso = box("RM_Torso", (2,1,2), jt, (0,0,0))
for f, t, s in (("F","FRONT",0.42),("B","BACK",0.42),("D","DOWN",0.42),("U","UP",0.42),("L","L",0.45),("R","R",0.45)):
    label(torso, (2,1,2), f, t, s)

def limb(joint, name, pivot, offset):
    j = empty("RM_J_" + joint, jt, pivot)
    o = box("RM_" + name, (1,1,2), j, offset)
    for f in "FBLRUD":
        label(o, (1,1,2), f, f, 0.42)

limb("RightShoulder", "RightArm", (-1,0,0.5), (-0.5,0,-0.5))
limb("LeftShoulder",  "LeftArm",  ( 1,0,0.5), ( 0.5,0,-0.5))
limb("RightHip",      "RightLeg", (-1,0,-1),  ( 0.5,0,-1))
limb("LeftHip",       "LeftLeg",  ( 1,0,-1),  (-0.5,0,-1))

# head: rounded cylinder + face
neck = empty("RM_J_Neck", jt, (0,0,1))
R, H, rb, N = 0.575, 1.15, 0.28, 48
prof = []
for k in range(7):
    a = math.radians(-90 + 15 * k); prof.append((R - rb + rb*math.cos(a), -H/2 + rb + rb*math.sin(a)))
for k in range(7):
    a = math.radians(15 * k); prof.append((R - rb + rb*math.cos(a), H/2 - rb + rb*math.sin(a)))
V = [(r*math.cos(2*math.pi*i/N), r*math.sin(2*math.pi*i/N), z) for r, z in prof for i in range(N)]
F = [(p*N+i, p*N+(i+1)%N, (p+1)*N+(i+1)%N, (p+1)*N+i) for p in range(len(prof)-1) for i in range(N)]
F += [tuple(range(N))[::-1], tuple(range((len(prof)-1)*N, len(prof)*N))]
head = mesh_obj("RM_Head", V, F, [mat("RM_Head", "#9a999c", shade=True)], [0]*len(F), neck)
head.location = (0, 0, 0.575)
for p in head.data.polygons: p.use_smooth = True

black = mat("RM_Black", "#0a0a0a")
def on_head(x, z, lift=0.006):
    return (x, -math.sqrt((R+lift)**2 - x*x), z)
def patch(name, pts):
    V = [on_head(x, z) for x, z in pts]
    mesh_obj(name, V, [tuple(range(len(V)))], [black], [0], head)
for ex in (-0.15, 0.15):
    patch("RM_Eye", [(ex + 0.04*math.cos(t/12*2*math.pi), 0.25 + 0.085*math.sin(t/12*2*math.pi)) for t in range(12)])
arc = [(-0.23 + 0.46*i/14, -0.17 - 0.17*math.sin(math.pi*i/14)) for i in range(15)]
for (x0,z0),(x1,z1) in zip(arc, arc[1:]):
    patch("RM_Mouth", [(x0,z0-0.028),(x1,z1-0.028),(x1,z1+0.028),(x0,z0+0.028)])

# reference video behind the camera view
clip = bpy.data.images.load(BASE + "/reference/frames/0000.png", check_existing=True)
clip.source = "SEQUENCE"
bgi = cam.background_images.new()
bgi.image = clip; bgi.alpha = 0.5; bgi.display_depth = "FRONT"
bgi.image_user.frame_duration = N; bgi.image_user.frame_start = 0
bgi.image_user.frame_offset = -1; bgi.image_user.use_auto_refresh = True
cam.show_background_images = True
print("built", len(sc.collection.objects), "objects in scene", sc.name)
