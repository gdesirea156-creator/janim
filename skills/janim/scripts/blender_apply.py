# janim: key the fitted poses (fit/poses_final.npz) onto the rig. Run inside Blender with BASE set.
import bpy, numpy as np
from mathutils import Matrix, Vector

d = np.load(BASE + "/fit/poses_final.npz")
P, Q = d["P"], d["Q"]                      # (444,6,3), (444,6,3,3)
sc = next(s for s in bpy.data.scenes if s.get("janim_scene"))
names = ["Torso", "RightShoulder", "LeftShoulder", "RightHip", "LeftHip", "Neck"]
PIV = [(0,0,0),(-1,0,.5),(1,0,.5),(-1,0,-1),(1,0,-1),(0,0,1)]
ROOT = Vector((0, 0, 3.0))
sc.objects["RM_Root"].location = ROOT

for k, n in enumerate(names):
    j = sc.objects["RM_J_" + n]
    j.animation_data_clear()
    j.rotation_mode = "QUATERNION"
    prev = None
    for f in range(len(P)):
        j.location = (Vector(P[f, k]) - ROOT) if k == 0 else (Vector(PIV[k]) + Vector(P[f, k]))
        q = Matrix(Q[f, k].tolist()).to_quaternion()
        if prev is not None:
            q.make_compatible(prev)
        j.rotation_quaternion = prev = q
        j.keyframe_insert("location", frame=f)
        j.keyframe_insert("rotation_quaternion", frame=f)
sc.frame_set(0)
print("keyed", len(P), "frames on", len(names), "joints")
