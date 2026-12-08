"""Analysis-by-synthesis R6 pose fit: ray-cast the rig through the solved camera and match face-colour classes.

State per frame: P[6,3] translations and Q[6,3,3] rotations.
Part 0 = torso (world position / rotation). Parts 1-5 = RA, LA, RL, LL, head (offset from joint, rotation in torso space).
"""
import os, sys, time, numpy as np
from numba import njit
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jcfg

CAM = np.array(jcfg.J["camera"]["pos"], float)
FPX, CX, CY = [float(jcfg.J["camera"][k]) for k in ("f", "cx", "cy")]
X0, Y0, S = jcfg.J["roi"][0], jcfg.J["roi"][1], 3
N = jcfg.N
PIV = np.array([[0,0,0],[-1,0,.5],[1,0,.5],[-1,0,-1],[1,0,-1],[0,0,1]], float)
OFF = np.array([[0,0,0],[-.5,0,-.5],[.5,0,-.5],[.5,0,-1],[-.5,0,-1],[0,0,.575]], float)
HALF = np.array([[1,.5,1],[.5,.5,1],[.5,.5,1],[.5,.5,1],[.5,.5,1],[.575,.575,.575]], float)
REST_ROOT = np.array([0, 0, 3.05])

# mismatch cost [reference class][rendered class]; reference 7 = ignore
W = np.ones((8, 7)); np.fill_diagonal(W[:7, :7], 0); W[7] = 0
W[0, 6] = 0.5; W[6, 0] = 0.7
W[5, 3] = W[3, 5] = 0.55; W[5, 1] = W[1, 5] = 0.75

@njit(fastmath=True)
def cast(c, R, half, is_head, h, w, zb, cb):
    """ray-cast one part into depth buffer zb / class buffer cb; returns its pixel box"""
    u0, v0, u1, v1 = 1e9, 1e9, -1e9, -1e9
    for k in range(8):
        sx = half[0] if k & 1 else -half[0]
        sy = half[1] if k & 2 else -half[1]
        sz = half[2] if k & 4 else -half[2]
        px = c[0] + R[0,0]*sx + R[0,1]*sy + R[0,2]*sz - CAM[0]
        py = c[1] + R[1,0]*sx + R[1,1]*sy + R[1,2]*sz - CAM[1]
        pz = c[2] + R[2,0]*sx + R[2,1]*sy + R[2,2]*sz - CAM[2]
        u = (CX + FPX*px/py - X0)/S; v = (CY - FPX*pz/py - Y0)/S
        u0 = min(u0, u); u1 = max(u1, u); v0 = min(v0, v); v1 = max(v1, v)
    i0, i1 = max(0, int(u0)), min(w, int(u1) + 2)
    j0, j1 = max(0, int(v0)), min(h, int(v1) + 2)
    ox, oy, oz = CAM[0]-c[0], CAM[1]-c[1], CAM[2]-c[2]
    lox = R[0,0]*ox + R[1,0]*oy + R[2,0]*oz
    loy = R[0,1]*ox + R[1,1]*oy + R[2,1]*oz
    loz = R[0,2]*ox + R[1,2]*oy + R[2,2]*oz
    for j in range(j0, j1):
        dz = -(Y0 + (j+0.5)*S - CY)/FPX
        for i in range(i0, i1):
            dx = (X0 + (i+0.5)*S - CX)/FPX
            ex = R[0,0]*dx + R[1,0] + R[2,0]*dz
            ey = R[0,1]*dx + R[1,1] + R[2,1]*dz
            ez = R[0,2]*dx + R[1,2] + R[2,2]*dz
            if is_head:
                r = half[0]; hz = half[2]
                a = ex*ex + ey*ey; b = lox*ex + loy*ey; cc = lox*lox + loy*loy - r*r
                disc = b*b - a*cc
                if disc <= 0: continue
                sq = np.sqrt(disc)
                t0 = (-b - sq)/a; t1 = (-b + sq)/a
                ta = (-hz - loz)/ez; tb = (hz - loz)/ez
                t0 = max(t0, min(ta, tb)); t1 = min(t1, max(ta, tb))
                if t0 > t1 or t0 <= 0: continue
                if t0 < zb[j, i]:
                    zb[j, i] = t0; cb[j, i] = 6
                continue
            ax = (-half[0]-lox)/ex; bx = (half[0]-lox)/ex
            ay = (-half[1]-loy)/ey; by = (half[1]-loy)/ey
            az = (-half[2]-loz)/ez; bz = (half[2]-loz)/ez
            nx, fx = min(ax, bx), max(ax, bx)
            ny, fy = min(ay, by), max(ay, by)
            nz, fz = min(az, bz), max(az, bz)
            tn = max(nx, max(ny, nz)); tf = min(fx, min(fy, fz))
            if tn > tf or tn <= 0 or tn >= zb[j, i]: continue
            if tn == nx:   cls = 4 if ex > 0 else 3      # -X right green, +X left yellow
            elif tn == ny: cls = 1 if ey > 0 else 2      # -Y front red, +Y back blue
            else:          cls = 5 if ez > 0 else 2      # -Z down orange, +Z up blue
            zb[j, i] = tn; cb[j, i] = cls
    return i0, j0, i1, j1

@njit(fastmath=True)
def full_loss(ref, cb, W):
    s = 0.0
    for j in range(ref.shape[0]):
        for i in range(ref.shape[1]):
            s += W[ref[j, i], cb[j, i]]
    return s

@njit(fastmath=True)
def delta_loss(ref, zbase, cbase, zt, ct, box, W):
    """loss change from adding one part (drawn alone in zt/ct) on top of the base; clears zt"""
    i0, j0, i1, j1 = box
    s = 0.0
    for j in range(j0, j1):
        for i in range(i0, i1):
            z = zt[j, i]
            if z < zbase[j, i]:
                s += W[ref[j, i], ct[j, i]] - W[ref[j, i], cbase[j, i]]
            zt[j, i] = 1e9
    return s

def rotv(v):
    a = np.linalg.norm(v)
    if a < 1e-12: return np.eye(3)
    k = v / a
    K = np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3) + np.sin(a)*K + (1-np.cos(a))*(K@K)

def world(P, Q, k):
    if k == 0:
        return P[0], Q[0]
    c = P[0] + Q[0] @ (PIV[k] + P[k] + Q[k] @ OFF[k])
    return c, Q[0] @ Q[k]

def limb_prior(P, Q, k):
    if k < 3:        # arms: free to spin, only the joint offset is held
        return 90*np.sum(P[k]**2)
    # legs mostly hang under the hips (kicks reach about 70 degrees) and barely twist
    return 220*np.sum(P[k]**2) + 260*np.sum((Q[k][:, 2] - (0, 0, 1))**2) + 25*np.sum((Q[k][:, 0] - (1, 0, 0))**2)

class Frame:
    def __init__(self, ref, weight, neigh):
        self.ref = np.where(ref == 255, 7, ref).astype(np.uint8)
        self.h, self.w = ref.shape
        self.weight = weight            # data weight (flash frames count less)
        self.neigh = neigh              # list of (P, Q) of adjacent frames
        self.heading, self.heading_w = None, 0.0
        self.zt = np.full(ref.shape, 1e9); self.ct = np.zeros(ref.shape, np.uint8)

    def prior(self, P, Q, k):
        s = 0.0
        if k == 0:
            d = P[0] - REST_ROOT
            s += 6*d[0]**2 + 90*d[1]**2 + 25*d[2]**2
            s += 160*np.sum((Q[0][:, 2] - (0, 0, 1))**2)
            if self.heading is not None:
                s += self.heading_w*np.sum((-Q[0][:, 1] - self.heading)**2)
        elif k == 5:
            s += 500*np.sum(P[5]**2) + 60*np.sum((Q[5] - np.eye(3))**2)
        else:
            s += limb_prior(P, Q, k)
        for Pn, Qn in self.neigh:
            if k == 0:
                s += 110*np.sum((P[0]-Pn[0])**2) + 45*np.sum((Q[0]-Qn[0])**2)
            elif k != 5:
                s += 60*np.sum((P[k]-Pn[k])**2) + 14*np.sum((Q[k]-Qn[k])**2)
        return s

    def draw(self, P, Q, skip=-1):
        zb = np.full((self.h, self.w), 1e9); cb = np.zeros((self.h, self.w), np.uint8)
        for k in range(6):
            if k != skip:
                c, R = world(P, Q, k)
                cast(c, np.ascontiguousarray(R), HALF[k], k == 5, self.h, self.w, zb, cb)
        return zb, cb

    def total(self, P, Q):
        _, cb = self.draw(P, Q)
        return self.weight*full_loss(self.ref, cb, W) + sum(self.prior(P, Q, k) for k in range(6))

    # evaluator for one part with everything else fixed
    def part_eval(self, P, Q, k):
        if k == 0:
            def ev(p, q):
                P2, Q2 = P.copy(), Q.copy(); P2[0], Q2[0] = p, q
                _, cb = self.draw(P2, Q2)
                return self.weight*full_loss(self.ref, cb, W) + self.prior(P2, Q2, 0)
            return ev
        zb, cb = self.draw(P, Q, skip=k)
        base = full_loss(self.ref, cb, W)
        P2, Q2 = P.copy(), Q.copy()
        def ev(p, q):
            P2[k], Q2[k] = p, q
            c, R = world(P2, Q2, k)
            box = cast(c, np.ascontiguousarray(R), HALF[k], k == 5, self.h, self.w, self.zt, self.ct)
            return self.weight*(base + delta_loss(self.ref, zb, cb, self.zt, self.ct, box, W)) + self.prior(P2, Q2, k)
        return ev

def refine(ev, p, q, best, steps_r, steps_t, free_t=True):
    for sr, st in zip(steps_r, steps_t):
        for _ in range(4):
            moved = False
            for ax in range(3):
                for sg in (1, -1):
                    v = np.zeros(3); v[ax] = sg*sr
                    q2 = rotv(v) @ q
                    l = ev(p, q2)
                    if l < best: best, q, moved = l, q2, True; break
            if free_t:
                for ax in range(3):
                    for sg in (1, -1):
                        p2 = p.copy(); p2[ax] += sg*st
                        l = ev(p2, q)
                        if l < best: best, p, moved = l, p2, True; break
            if not moved: break
    return p, q, best

def random_rot(rng):
    a = rng.normal(size=4); a /= np.linalg.norm(a)
    w, x, y, z = a
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

STEPS_R = np.radians([20, 10, 5, 2.5, 1.2])
STEPS_T = [0.24, 0.14, 0.08, 0.045, 0.025]

def optimise(fr, P, Q, rng, n_rand, sweeps, parts=(0,1,2,3,4,5)):
    P, Q = P.copy(), Q.copy()
    for sw in range(sweeps):
        for k in parts:
            ev = fr.part_eval(P, Q, k)
            p, q = P[k].copy(), Q[k].copy()
            best = ev(p, q)
            if n_rand and sw == 0 and k != 5:
                cands = []
                for i in range(n_rand if k else n_rand//4):
                    if k == 0:
                        v = rng.normal(0, 0.35, 3)
                        if i % 2: v = np.array([0, 0, rng.uniform(-np.pi, np.pi)])
                        c = (p, rotv(v) @ q)
                    elif i % 3 == 0:
                        c = (np.zeros(3), random_rot(rng))
                    elif i % 3 == 1:
                        c = (p, rotv(rng.normal(0, 0.6, 3)) @ q)
                    else:   # roll about the limb's own long axis, plus a little swing
                        c = (p, q @ rotv(np.array([0, 0, rng.choice([-1, 1])*np.pi/2])) if i % 6 == 2 else rotv(rng.normal(0, 0.25, 3)) @ q)
                    cands.append((ev(*c), i, c))
                cands.sort(key=lambda x: x[0])
                for _, _, c in cands[:4]:
                    p2, q2, l2 = refine(ev, c[0].copy(), c[1], ev(*c), STEPS_R[:3], STEPS_T[:3])
                    if l2 < best: p, q, best = p2, q2, l2
            p, q, best = refine(ev, p, q, best, STEPS_R, STEPS_T)
            P[k], Q[k] = p, q
    return P, Q

# ---------------------------------------------------------------- jobs
SEG = ALPHA = None
def init_worker():
    global SEG, ALPHA
    d = np.load("fit/seg.npz"); SEG, ALPHA = d["seg"], d["alpha"]

def linked(a, b):          # a shot cut breaks continuity
    return not any(min(a, b) < c <= max(a, b) for c in jcfg.CUTS)

def weight(i):
    a = ALPHA[i]
    return 0.0 if a > 0.9 else float(1 - 0.7*a)

def base_state(yaw):
    P = np.zeros((6, 3)); P[0] = REST_ROOT
    Q = np.tile(np.eye(3), (6, 1, 1)); Q[0] = rotv(np.array([0, 0, np.radians(yaw)]))
    return P, Q

YAW = jcfg.yaw_track()
TURN = jcfg.turning()
def yaw_guess(i):          # 0 = facing the camera, -90 = facing screen-left
    return float(YAW[i])

def make_frame(i, neigh):
    """a Frame with the torso held near the heading seen in the video (arms often cover the torso)"""
    fr = Frame(SEG[i], weight(i), neigh)
    y = np.radians(yaw_guess(i))
    fr.heading = np.array([np.sin(y), -np.cos(y), 0.0])
    fr.heading_w = 80.0 if TURN[i] else 600.0
    return fr

def job_cold(i):
    """independent multi-start fit of one frame"""
    rng = np.random.default_rng(i)
    fr = make_frame(i, [])
    best = None
    for dy in ((0,) if jcfg.FAST else (0, -20, 20)):
        P, Q = base_state(yaw_guess(i) + dy)
        P, Q = optimise(fr, P, Q, rng, 0, 1, parts=(0,))
        P, Q = optimise(fr, P, Q, rng, jcfg.rand(240), 1, parts=(3,4,1,2,0,5))
        P, Q = optimise(fr, P, Q, rng, jcfg.rand(120), 1, parts=(1,2,3,4))
        l = fr.total(P, Q)
        if best is None or l < best[0]: best = (l, P, Q)
    return i, best[1], best[2]

def job_prop(args):
    """try the neighbours' solutions on this frame, keep whatever scores best with temporal terms"""
    i, own, nb, rnd, seed = args
    rng = np.random.default_rng(seed*1000 + i)
    fr = make_frame(i, [s for j, s in nb if linked(i, j)])
    starts = [own] + [s for j, s in nb if linked(i, j)]
    if len(starts) == 3:    # midpoint of the two neighbours
        (Pa, Qa), (Pb, Qb) = starts[1], starts[2]
        Qm = []
        for a, b in zip(Qa, Qb):
            u, _, vt = np.linalg.svd(a + b); Qm.append(u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt)
        starts.append(((Pa+Pb)/2, np.array(Qm)))
    # per part: adopt the best candidate among all starts
    P, Q = own[0].copy(), own[1].copy()
    for k in range(6):
        ev = fr.part_eval(P, Q, k)
        l, n = min((ev(s[0][k], s[1][k]), n) for n, s in enumerate(starts))
        P[k], Q[k] = starts[n][0][k], starts[n][1][k]
    P, Q = optimise(fr, P, Q, rng, rnd, 2)
    if fr.total(P, Q) > fr.total(*own): P, Q = own
    return i, P, Q

def mismatch(i, P, Q):
    fr = Frame(SEG[i], 1.0, [])
    _, cb = fr.draw(P, Q)
    fg = ((fr.ref > 0) & (fr.ref < 7)) | (cb > 0)
    body = fg & (fr.ref != 7) & (fr.ref != 6) & (cb != 6)
    inter = ((fr.ref > 0) & (fr.ref < 7) & (cb > 0)).sum()
    union = (fg & (fr.ref != 7)).sum()
    colour_ok = ((fr.ref == cb) & body).sum() / max(body.sum(), 1)
    return inter / max(union, 1), colour_ok

def run(label, pool, fn, jobs, state):
    t = time.time()
    for i, P, Q in pool.imap_unordered(fn, jobs, chunksize=1):
        state[i] = (P, Q)
    ids = [i for i in range(N) if ALPHA[i] < 0.5 and i in state]
    m = np.array([mismatch(i, *state[i]) for i in ids])
    print(f"{label}: {time.time()-t:.0f}s silhouette IoU {m[:,0].mean():.3f}  colour match {m[:,1].mean():.3f}", flush=True)

def save(state):
    np.savez("fit/poses.npz", P=np.stack([state[i][0] for i in range(N)]), Q=np.stack([state[i][1] for i in range(N)]))

if __name__ == "__main__":
    init_worker()
    state = {}
    with Pool(jcfg.WORKERS, initializer=init_worker) as pool:
        run("cold", pool, job_cold, range(N), state); save(state)
        for it, rnd in enumerate([30, 0] if jcfg.FAST else [90, 60, 60, 30, 30, 0, 0, 0]):
            for parity in (it % 2, 1 - it % 2):
                jobs = [(i, state[i], [(j, state[j]) for j in (i-1, i+1) if 0 <= j < N], rnd, it+1)
                        for i in range(parity, N, 2)]
                run(f"sweep {it} parity {parity}", pool, job_prop, jobs, state)
            save(state)
