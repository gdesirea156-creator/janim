"""Pass 3 fit: face colours + part/face outlines, and a torso that can move while the limbs stay put.

Starts from the pass 2 poses (fit/poses_pass2.npz). Importing this module swaps the evaluator used by fit/track.
"""
import os, sys, time, numpy as np, cv2
from numba import njit
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit, track, jcfg
N = jcfg.N
from fit import CAM, FPX, CX, CY, X0, Y0, S, HALF, PIV, OFF, W, rotv, world, random_rot

MISS, STRAY = 1.6, 0.45          # cost of a reference outline not drawn / a drawn outline where there is none

@njit(fastmath=True)
def cast3(c, R, half, part, h, w, zb, cb, ib):
    """like fit.cast, but also writes a part/face id used to find outlines"""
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
            if part == 5:
                r = half[0]; hz = half[2]
                a = ex*ex + ey*ey; b = lox*ex + loy*ey; cc = lox*lox + loy*loy - r*r
                disc = b*b - a*cc
                if disc <= 0: continue
                sq = np.sqrt(disc)
                t0 = (-b - sq)/a; t1 = (-b + sq)/a
                ta = (-hz - loz)/ez; tb = (hz - loz)/ez
                t0 = max(t0, min(ta, tb)); t1 = min(t1, max(ta, tb))
                if t0 > t1 or t0 <= 0 or t0 >= zb[j, i]: continue
                zb[j, i] = t0; cb[j, i] = 6; ib[j, i] = 41
                continue
            ax = (-half[0]-lox)/ex; bx = (half[0]-lox)/ex
            ay = (-half[1]-loy)/ey; by = (half[1]-loy)/ey
            az = (-half[2]-loz)/ez; bz = (half[2]-loz)/ez
            nx, fx = min(ax, bx), max(ax, bx)
            ny, fy = min(ay, by), max(ay, by)
            nz, fz = min(az, bz), max(az, bz)
            tn = max(nx, max(ny, nz)); tf = min(fx, min(fy, fz))
            if tn > tf or tn <= 0 or tn >= zb[j, i]: continue
            if tn == nx:   cls = 4 if ex > 0 else 3; face = 0 if ex > 0 else 1
            elif tn == ny: cls = 1 if ey > 0 else 2; face = 2 if ey > 0 else 3
            else:          cls = 5 if ez > 0 else 2; face = 4 if ez > 0 else 5
            zb[j, i] = tn; cb[j, i] = cls; ib[j, i] = part*8 + face + 1

@njit(fastmath=True)
def loss3(ref, edge, dt, zbase, cbase, ibase, zt, ct, it, W, cb, ib):
    """colour mismatch + outline mismatch of base with one part layered on top"""
    h, w = ref.shape
    s = 0.0
    for j in range(h):
        for i in range(w):
            if zt[j, i] < zbase[j, i]:
                cb[j, i] = ct[j, i]; ib[j, i] = it[j, i]
            else:
                cb[j, i] = cbase[j, i]; ib[j, i] = ibase[j, i]
            zt[j, i] = 1e9
            s += W[ref[j, i], cb[j, i]]
    for j in range(1, h-1):
        for i in range(1, w-1):
            v = ib[j, i]
            if edge[j, i]:
                if not (ib[j, i+1] != v or ib[j+1, i] != v or ib[j, i-1] != v or ib[j-1, i] != v
                        or ib[j+1, i+1] != v or ib[j-1, i-1] != v or ib[j+1, i-1] != v or ib[j-1, i+1] != v):
                    s += MISS
            if (ib[j, i+1] != v or ib[j+1, i] != v):
                s += STRAY * dt[j, i]
    return s

class Frame3(fit.Frame):
    edge = None
    dt = None

    def layers(self, P, Q, skip=-1):
        zb = np.full((self.h, self.w), 1e9); cb = np.zeros((self.h, self.w), np.uint8); ib = np.zeros_like(cb)
        for k in range(6):
            if k != skip:
                c, R = world(P, Q, k)
                cast3(c, np.ascontiguousarray(R), HALF[k], k, self.h, self.w, zb, cb, ib)
        return zb, cb, ib

    def buffers(self):
        shape = (self.h, self.w)
        return (np.full(shape, 1e9), np.zeros(shape, np.uint8), np.zeros(shape, np.uint8),
                np.zeros(shape, np.uint8), np.zeros(shape, np.uint8))

    def data(self, base, P, Q, k, buf):
        zt, ct, it, cb, ib = buf
        c, R = world(P, Q, k)
        cast3(c, np.ascontiguousarray(R), HALF[k], k, self.h, self.w, zt, ct, it)
        return self.weight * loss3(self.ref, self.edge, self.dt, base[0], base[1], base[2], zt, ct, it, W, cb, ib)

    def total(self, P, Q):
        base = self.layers(P, Q, skip=5)
        return self.data(base, P, Q, 5, self.buffers()) + sum(self.prior(P, Q, k) for k in range(6))

    def part_eval(self, P, Q, k):
        buf = self.buffers()
        if k == 0:
            def ev(p, q):
                P2, Q2 = P.copy(), Q.copy(); P2[0], Q2[0] = p, q
                base = self.layers(P2, Q2, skip=5)
                return self.data(base, P2, Q2, 5, buf) + self.prior(P2, Q2, 0)
            return ev
        base = self.layers(P, Q, skip=k)
        P2, Q2 = P.copy(), Q.copy()
        def ev(p, q):
            P2[k], Q2[k] = p, q
            return self.data(base, P2, Q2, k, buf) + self.prior(P2, Q2, k)
        return ev

def prior3(self, P, Q, k):
    s = 0.0
    if k == 0:
        d = P[0] - fit.REST_ROOT
        s += 6*d[0]**2 + 90*d[1]**2 + 25*d[2]**2
        up = np.sum((Q[0][:, 2] - (0, 0, 1))**2)          # lean is free to about 45 degrees
        s += 15*up + 600*max(0.0, up - 0.6)
        if self.heading is not None:
            s += self.heading_w*np.sum((-Q[0][:, 1] - self.heading)**2)
    elif k == 5:
        s += 500*np.sum(P[5]**2) + 60*np.sum((Q[5] - np.eye(3))**2)
    else:
        s += fit.limb_prior(P, Q, k)
    for Pn, Qn in self.neigh:
        s += 0.5*(track.LP[k]*np.sum((P[k]-Pn[k])**2) + track.LR[k]*np.sum((Q[k]-Qn[k])**2))
    return s
Frame3.prior = prior3

EDGE = None
def init_worker():
    global EDGE
    fit.init_worker()
    EDGE = np.load("fit/edges.npz")["edge"]

def make_frame(i, neigh):
    if EDGE is None:
        init_worker()
    fr = Frame3(fit.SEG[i], fit.weight(i), neigh)
    e = EDGE[i]
    fr.edge = np.ascontiguousarray(e)
    fr.dt = np.minimum(cv2.distanceTransform((1 - e).astype(np.uint8), cv2.DIST_L2, 3), 4.0).astype(np.float64) if e.any() else np.zeros(e.shape)
    y = np.radians(fit.yaw_guess(i))
    fr.heading = np.array([np.sin(y), -np.cos(y), 0.0])
    fr.heading_w = 80.0 if fit.TURN[i] else 300.0
    return fr
fit.make_frame = make_frame

def move_torso(P, Q, p0, q0):
    """new torso pose with every other part left exactly where it is in the world"""
    P2, Q2 = P.copy(), Q.copy()
    P2[0], Q2[0] = p0, q0
    for k in range(1, 6):
        c, Rw = world(P, Q, k)
        Q2[k] = q0.T @ Rw
        P2[k] = q0.T @ (c - p0) - PIV[k] - Q2[k] @ OFF[k]
    return P2, Q2

def torso_alone(fr, P, Q):
    best = fr.total(P, Q)
    for sr, st in zip(fit.STEPS_R[:4], fit.STEPS_T[:4]):
        for _ in range(3):
            moved = False
            for ax in range(3):
                for sg in (1, -1):
                    v = np.zeros(3); v[ax] = sg*sr
                    c = move_torso(P, Q, P[0], rotv(v) @ Q[0])
                    l = fr.total(*c)
                    if l < best: best, (P, Q), moved = l, c, True; break
                for sg in (1, -1):
                    p = P[0].copy(); p[ax] += sg*st
                    c = move_torso(P, Q, p, Q[0])
                    l = fr.total(*c)
                    if l < best: best, (P, Q), moved = l, c, True; break
            if not moved: break
    return P, Q

def frame_job(args):
    i, own, nb, rnd, seed = args
    rng = np.random.default_rng(seed*5000 + i)
    near = [s for j, s in nb if fit.linked(i, j) and abs(j - i) == 1]
    fr = make_frame(i, near)
    start = fr.total(*own)
    P, Q = own[0].copy(), own[1].copy()
    # per part, adopt whichever neighbouring frame's version explains this picture best
    others = [s for j, s in nb if fit.linked(i, j)]
    for k in range(1, 5):
        ev = fr.part_eval(P, Q, k)
        cands = [(P[k], Q[k])] + [(s[0][k], s[1][k]) for s in others]
        n = int(np.argmin([ev(*c) for c in cands]))
        P[k], Q[k] = cands[n]
    # arm/arm and leg/leg swaps are invisible to a one-part-at-a-time search
    for a, b in ((1, 2), (3, 4)):
        ca, Ra = world(P, Q, a); cb_, Rb = world(P, Q, b)
        P2, Q2 = P.copy(), Q.copy()
        for k, c, R in ((a, cb_, Rb), (b, ca, Ra)):
            Q2[k] = Q[0].T @ R
            P2[k] = Q[0].T @ (c - P[0]) - PIV[k] - Q2[k] @ OFF[k]
        if fr.total(P2, Q2) < fr.total(P, Q):
            P, Q = P2, Q2
    P, Q = torso_alone(fr, P, Q)
    P, Q = fit.optimise(fr, P, Q, rng, rnd, 1, parts=(3, 4, 1, 2, 0))
    P, Q = torso_alone(fr, P, Q)
    P, Q = fit.optimise(fr, P, Q, rng, 0, 1, parts=(1, 2, 3, 4))
    return (i, P, Q) if fr.total(P, Q) < start else (i, own[0], own[1])

def metrics(state):
    ids = [i for i in range(N) if fit.ALPHA[i] < 0.5]
    miss = []
    for i in ids:
        fr = make_frame(i, [])
        _, _, ib = fr.layers(*state[i])
        b = np.zeros(ib.shape, np.uint8)
        b[:-1] |= (ib[:-1] != ib[1:]).astype(np.uint8); b[:, :-1] |= (ib[:, :-1] != ib[:, 1:]).astype(np.uint8)
        near = cv2.dilate(b, np.ones((3, 3), np.uint8)) > 0
        miss.append((near & (fr.edge > 0)).sum() / max(fr.edge.sum(), 1))
    return track.metrics(state) + f" outlines found {np.mean(miss):.3f}"

def save(state):
    np.savez("fit/poses.npz", P=np.stack([s[0] for s in state]), Q=np.stack([s[1] for s in state]))

def sweep(pool, state, span, rnd, seed):
    for parity in (0, 1):
        jobs = [(i, state[i], [(j, state[j]) for j in range(i-span, i+span+1) if j != i and 0 <= j < N], rnd, seed)
                for i in range(parity, N, 2)]
        for i, P, Q in pool.imap_unordered(frame_job, jobs, chunksize=1):
            state[i] = (P, Q)

if __name__ == "__main__":
    init_worker()
    stage = sys.argv[1]
    d = np.load("fit/poses.npz")
    state = [(d["P"][i], d["Q"][i]) for i in range(N)]
    t0 = time.time()
    if stage == "a":
        print("start:", metrics(state), flush=True)
    with Pool(jcfg.WORKERS, initializer=init_worker) as pool:
        if stage in ("a", "b"):
            for n, (span, rnd) in enumerate(([(3, jcfg.rand(150))] if jcfg.FAST else [(3, 150), (2, 90)]) if stage == "a" else ([(2, 0)] if jcfg.FAST else [(4, 90), (2, 60), (1, 0)])):
                sweep(pool, state, span, rnd, n + (1 if stage == "a" else 10)); save(state)
                print(f"sweep {stage}{n} at {time.time()-t0:.0f}s:", metrics(state), flush=True)
        else:   # consistent path through the clip, then a last polish
            for it, span in enumerate([3] if jcfg.FAST else [5, 3]):
                for k in (1, 2, 3, 4):
                    jobs = []
                    for i in range(N):
                        near = [j for j in range(i-span, i+span+1) if 0 <= j < N and fit.linked(i, j)]
                        jobs.append((i, state[i], [(state[j][0][k], state[j][1][k]) for j in near], k))
                    C = [None]*N
                    for i, c in pool.imap_unordered(track.cands_job, jobs, chunksize=4):
                        C[i] = c
                    for i, j in enumerate(track.viterbi(C, k)):
                        P, Q = state[i][0].copy(), state[i][1].copy()
                        P[k], Q[k] = C[i][j][0], C[i][j][1]
                        state[i] = (P, Q)
                sweep(pool, state, 1, 0, 20 + it); save(state)
                print(f"track c{it} at {time.time()-t0:.0f}s:", metrics(state), flush=True)
