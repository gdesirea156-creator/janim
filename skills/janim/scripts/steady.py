"""Remove shaking: solve a smooth path through the whole clip (penalising acceleration), let each frame re-fit
while being pulled towards that path, and repeat with a stronger pull. Works on each part's WORLD pose.

fit/poses.npz -> fit/poses_final.npz
"""
import os, sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit, fit3, jcfg
N = jcfg.N
from fit import PIV, OFF, world

SEGMENTS = jcfg.SEGMENTS
LAM, CLIP = 1.4, 4.0                           # acceleration penalty: keeps a 12-frame swing, kills frame-to-frame noise

def to_quat(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat()

def from_quat(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q / np.linalg.norm(q, axis=-1, keepdims=True)).as_matrix()

def to_world(P, Q):
    C = np.zeros((len(P), 6, 3)); R = np.zeros((len(P), 6, 3, 3))
    for f in range(len(P)):
        for k in range(6):
            C[f, k], R[f, k] = world(P[f], Q[f], k)
    return C, R

def to_local(C, R):
    P = np.zeros((len(C), 6, 3)); Q = np.zeros((len(C), 6, 3, 3))
    for f in range(len(C)):
        P[f, 0], Q[f, 0] = C[f, 0], R[f, 0]
        for k in range(1, 6):
            Q[f, k] = R[f, 0].T @ R[f, k]
            P[f, k] = R[f, 0].T @ (C[f, k] - C[f, 0]) - PIV[k] - Q[f, k] @ OFF[k]
    return P, Q

def solve(x, w, lam):
    """min sum w (z-x)^2 + lam sum (second difference of z)^2, robust to one-off outliers"""
    n = len(x)
    D = np.zeros((n-2, n))
    for i in range(n-2):
        D[i, i:i+3] = 1, -2, 1
    DtD = lam * D.T @ D
    z = x.copy(); ww = w.copy()
    scale = np.maximum(np.median(np.linalg.norm(np.diff(x, axis=0), axis=1)), 0.08)
    for _ in range(5):
        z = np.linalg.solve(np.diag(ww) + DtD, ww[:, None] * x)
        r = np.linalg.norm(x - z, axis=1) / (CLIP * scale)
        ww = w / (1 + r**2)
    return z

def smooth_path(C, R, vis):
    C2, R2 = C.copy(), R.copy()
    for a, b in SEGMENTS:
        for k in range(6):
            q = to_quat(R[a:b, k])
            for i in range(1, len(q)):
                if q[i] @ q[i-1] < 0:
                    q[i] = -q[i]
            w = vis[a:b, k]
            R2[a:b, k] = from_quat(solve(q, w, LAM if k else 3 * LAM))
            c = C[a:b, k]
            C2[a:b, k, [0, 2]] = solve(c[:, [0, 2]], w, LAM if k else 2 * LAM)
            C2[a:b, k, 1:2] = solve(c[:, 1:2], 0.25 * w, 12 * LAM)       # depth is barely visible: keep it very calm
    return C2, R2

def visibility(P, Q):
    """how much each frame can be trusted for each part (visible pixels, flash strength)"""
    vis = np.zeros((N, 6))
    for f in range(N):
        fr = fit3.make_frame(f, [])
        _, _, ib = fr.layers(P[f], Q[f])
        for k in range(6):
            n = ((ib > k*8) & (ib <= k*8 + 6)).sum() if k < 5 else (ib == 41).sum()
            vis[f, k] = np.clip(n / 700.0, 0.06, 1.0) * max(fr.weight, 0.02)
    return vis

def pulled_job(args):
    i, start, target, mu = args
    fr = fit3.make_frame(i, [])
    Ct, Rt = target
    def prior(self, P, Q, k, base=fit3.prior3):
        s = base(self, P, Q, k)
        c, R = world(P, Q, k)
        s += mu * (np.sum((c - Ct[k])[[0, 2]]**2) * 3 + (c - Ct[k])[1]**2 + np.sum((R - Rt[k])**2))
        return s
    fr.prior = prior.__get__(fr)
    P, Q = start
    P, Q = fit.optimise(fr, P, Q, np.random.default_rng(i), 0, 2, parts=(1, 2, 3, 4))
    P, Q = fit3.torso_alone(fr, P, Q)
    return i, P, Q

def jitter(P, Q):
    """mean distance (deg, studs) of a part from the midpoint of its neighbouring frames"""
    C, R = to_world(P, Q)
    ang, pos = [], []
    for a, b in SEGMENTS:
        for k in range(5):
            q = to_quat(R[a:b, k])
            for i in range(1, len(q)):
                if q[i] @ q[i-1] < 0:
                    q[i] = -q[i]
            mid = q[:-2] + q[2:]; mid /= np.linalg.norm(mid, axis=1, keepdims=True)
            ang += list(np.degrees(2*np.arccos(np.clip(np.abs((q[1:-1]*mid).sum(1)), 0, 1))))
            pos += list(np.linalg.norm(C[a+1:b-1, k] - (C[a:b-2, k] + C[a+2:b, k])/2, axis=1))
    return f"shake: rotation mean {np.mean(ang):.1f} deg (p95 {np.percentile(ang,95):.0f}), position {np.mean(pos):.3f} studs"

if __name__ == "__main__":
    fit3.init_worker()
    d = np.load("fit/poses.npz"); P, Q = d["P"], d["Q"]
    print("before:", jitter(P, Q), "|", fit3.metrics(list(zip(P, Q))), flush=True)
    with Pool(jcfg.WORKERS, initializer=fit3.init_worker) as pool:
        for mu in ((150,) if jcfg.FAST else (60, 150, 350)):
            vis = visibility(P, Q)
            Cs, Rs = smooth_path(*to_world(P, Q), vis)
            Ps, Qs = to_local(Cs, Rs)
            jobs = [(i, (Ps[i], Qs[i]), (Cs[i], Rs[i]), mu) for i in range(N)]
            P, Q = P.copy(), Q.copy()
            for i, p, q in pool.imap_unordered(pulled_job, jobs, chunksize=2):
                P[i], Q[i] = p, q
            print(f"pull {mu}:", jitter(P, Q), "|", fit3.metrics(list(zip(P, Q))), flush=True)
    vis = visibility(P, Q)
    for lam, clip in ((0.3, 6.0),):
        LAM, CLIP = lam, clip
        Cs, Rs = smooth_path(*to_world(P, Q), vis)
        Ps, Qs = to_local(Cs, Rs)
        np.savez(f"fit/final_{int(lam*100)}_{int(clip)}.npz", P=Ps, Q=Qs)
        print(f"final lam {lam} clip {clip}:", jitter(Ps, Qs), "|", fit3.metrics(list(zip(Ps, Qs))), flush=True)
