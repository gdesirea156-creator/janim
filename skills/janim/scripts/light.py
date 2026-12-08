"""Fit the reference's lighting and face colours: linear_rgb = base[face] * (amb + max(0,n.L1) + max(0,n.L2))."""
import os, sys, json, numpy as np, cv2
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit, fit3, jcfg

def lin(c):
    c = c / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

def srgb(l):
    return np.where(l <= 0.0031308, l * 12.92, 1.055 * np.clip(l, 0, None) ** (1/2.4) - 0.055) * 255

fit3.init_worker()
d = np.load("fit/poses_final.npz")
N, F, C, E_F, E_C, E_N = [], [], [], [], [], []
AXIS = {0: (0, 1), 1: (0, -1), 2: (1, 1), 3: (1, -1), 4: (2, 1), 5: (2, -1)}   # face id -> local normal
# cast3 face ids: 0 = -X (entered with ex>0), 1 = +X, 2 = -Y, 3 = +Y, 4 = -Z, 5 = +Z
NORMAL = [(-1,0,0), (1,0,0), (0,-1,0), (0,1,0), (0,0,-1), (0,0,1)]
rng = np.random.default_rng(0)
for i in range(0, jcfg.N, 3):
    if fit.ALPHA[i] > 0.02:
        continue
    fr = fit3.make_frame(i, [])
    _, cb, ib = fr.layers(d["P"][i], d["Q"][i])
    img = cv2.imread(f"reference/frames/{i:04d}.png")
    border = np.zeros(ib.shape, bool)
    border[1:] |= ib[1:] != ib[:-1]; border[:-1] |= ib[1:] != ib[:-1]
    border[:, 1:] |= ib[:, 1:] != ib[:, :-1]; border[:, :-1] |= ib[:, 1:] != ib[:, :-1]
    deep = ~(cv2.dilate(border.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    ok = (ib > 0) & (ib <= 40) & (cb == fr.ref) & deep
    ys, xs = np.nonzero(ok)
    pick = rng.permutation(len(ys))[:500]
    for y, x in zip(ys[pick], xs[pick]):
        part, face = (ib[y, x] - 1) // 8, (ib[y, x] - 1) % 8
        _, R = fit.world(d["P"][i], d["Q"][i], part)
        px = img[fit.Y0 + y*fit.S + 1, fit.X0 + x*fit.S + 1][::-1].astype(float)
        N.append(R @ NORMAL[face]); F.append(face); C.append(px)
N, F, C = np.array(N), np.array(F), lin(np.array(C))
# drop letters (pale pixels)
keep = ~((C.min(1) > 0.25) & (C.max(1) - C.min(1) < 0.3))
N, F, C = N[keep], F[keep], C[keep]

def shade(p, n):
    return p[0] + np.maximum(n @ p[1:4], 0) + np.maximum(n @ p[4:7], 0)

def bases(s):
    return np.array([[np.median(C[F == f, ch] / s[F == f]) for ch in range(3)] for f in range(6)])

def res(p):
    s = np.maximum(shade(p, N), 0.02)
    B = bases(s)
    r = (srgb(np.clip(B[F] * s[:, None], 0, 1)) - srgb(C)).ravel() / 255
    return r

best = None
for start in ([0.35, -0.2, -0.7, 0.35, 0.0, 0.0, 0.2], [0.2, 0.4, -0.5, 0.5, -0.5, -0.3, 0.2], [0.3, 0.0, -0.8, 0.1, 0.2, 0.3, 0.6]):
    s = least_squares(res, start, loss="soft_l1", f_scale=0.08, max_nfev=60)
    if best is None or s.cost < best.cost:
        best = s
p = best.x
s = shade(p, N); B = bases(s)
# normalise so that a camera-facing face has shade 1
k = shade(p, np.array([[0.0, -1.0, 0.0]]))[0]
amb, L1, L2, B = p[0]/k, p[1:4]/k, p[4:7]/k, B*k
hexes = ["#%02x%02x%02x" % tuple(int(v) for v in np.clip(srgb(np.clip(b, 0, 1)), 0, 255)) for b in B]
names = ["R", "L", "F", "B", "D", "U"]        # face ids 0..5 are -X,+X,-Y,+Y,-Z,+Z
json.dump({"amb": float(amb), "L1": L1.tolist(), "L2": L2.tolist(), "base": dict(zip(names, hexes))}, open("fit/light.json", "w"), indent=1)
err = np.abs(res(p)).mean() * 255
old = {"F": "#a60913", "B": "#0f6aa8", "L": "#d7ab0c", "R": "#0ea64a", "U": "#2690c8", "D": "#d98a12"}
n_old = np.array([-0.25, -1.0, 0.45]); n_old /= np.linalg.norm(n_old)
so = 0.35 + 0.74*np.maximum(N @ n_old, 0)
old_pred = srgb(np.clip(np.array([lin(np.array([int(old[names[f]][j:j+2], 16) for j in (1, 3, 5)], float)) for f in F]) * so[:, None], 0, 1))
print(f"samples {len(F)}; mean colour error {err:.1f} levels (old lighting {np.abs(old_pred - srgb(C)).mean():.1f})")
print(json.dumps(json.load(open('fit/light.json'))))
