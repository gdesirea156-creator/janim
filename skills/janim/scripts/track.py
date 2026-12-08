"""Make the per-frame fit consistent in time: per part, gather candidate orientations, choose the best path
through the whole clip (dynamic programming), then re-refine each frame against its neighbours. Repeat."""
import os, sys, time, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit, jcfg
N = jcfg.N

FLIPS = [np.eye(3), np.diag([1., -1, -1]), np.diag([-1., 1, -1]), np.diag([-1., -1, 1])]
# transition weights (torso, limbs): rotation |dR|^2 and position |dp|^2
LR = [260, 70, 70, 70, 70, 40]
LP = [300, 90, 90, 90, 90, 120]

def cands_job(args):
    i, state_i, pool_k, k = args          # pool_k: list of (p, q) proposals for part k
    fr = fit.make_frame(i, [])
    P, Q = state_i
    ev = fr.part_eval(P, Q, k)
    out = []
    def add(p, q, l):
        for p2, q2, l2 in out:
            if np.sum((q - q2) ** 2) < 0.06 and np.sum((p - p2) ** 2) < 0.02:
                return
        out.append((p, q, l))
    for p, q in pool_k:
        add(p, q, ev(p, q))
    out.sort(key=lambda c: c[2])
    for p, q, _ in list(out[:6]):
        for F in FLIPS:
            q2 = q @ F
            p2, q3, l = fit.refine(ev, p.copy(), q2, ev(p, q2), fit.STEPS_R[1:4], fit.STEPS_T[1:4])
            add(p2, q3, l)
    out.sort(key=lambda c: c[2])
    return i, out[:14]

def viterbi(C, k):
    n = len(C)
    cost = [np.array([c[2] for c in C[0]])]
    back = [None]
    for f in range(1, n):
        P0 = np.array([c[0] for c in C[f-1]]); Q0 = np.array([c[1] for c in C[f-1]])
        P1 = np.array([c[0] for c in C[f]]);   Q1 = np.array([c[1] for c in C[f]])
        T = (LR[k] * ((Q1[:, None] - Q0[None]) ** 2).sum((2, 3)) + LP[k] * ((P1[:, None] - P0[None]) ** 2).sum(2))
        if not fit.linked(f-1, f):
            T = T * 0
        tot = T + cost[-1][None]
        back.append(tot.argmin(1))
        cost.append(tot.min(1) + np.array([c[2] for c in C[f]]))
    j = int(cost[-1].argmin()); path = [j]
    for f in range(n-1, 0, -1):
        j = int(back[f][j]); path.append(j)
    return path[::-1]

def refine_job(args):
    i, own, nb = args
    fr = fit.make_frame(i, [s for j, s in nb if fit.linked(i, j)])
    P, Q = fit.optimise(fr, own[0], own[1], np.random.default_rng(i), 0, 2)
    return i, P, Q

def stronger_prior(self, P, Q, k):
    s = 0.0
    if k == 0:
        d = P[0] - fit.REST_ROOT
        s += 6*d[0]**2 + 90*d[1]**2 + 25*d[2]**2 + 160*np.sum((Q[0][:, 2] - (0, 0, 1))**2)
        if self.heading is not None:
            s += self.heading_w*np.sum((-Q[0][:, 1] - self.heading)**2)
    elif k == 5:
        s += 500*np.sum(P[5]**2) + 60*np.sum((Q[5] - np.eye(3))**2)
    else:
        s += fit.limb_prior(P, Q, k)
    for Pn, Qn in self.neigh:
        s += 0.5*(LP[k]*np.sum((P[k]-Pn[k])**2) + LR[k]*np.sum((Q[k]-Qn[k])**2))
    return s
fit.Frame.prior = stronger_prior

def rescue_job(args):
    """if tracking made a frame clearly worse than its own best fit, go back and re-refine gently"""
    i, own, alone, nb = args
    plain = fit.make_frame(i, [])
    if plain.total(*own) - plain.total(*alone) < 220:
        return i, own[0], own[1]
    fr = fit.make_frame(i, [])
    fr.neigh = [s for j, s in nb if fit.linked(i, j)][:1]
    P, Q = fit.optimise(fr, alone[0], alone[1], np.random.default_rng(i), 60, 2)
    return (i, P, Q) if plain.total(P, Q) < plain.total(*own) else (i, own[0], own[1])

def init_worker():
    fit.init_worker()

def metrics(state):
    ids = [i for i in range(N) if fit.ALPHA[i] < 0.5]
    m = np.array([fit.mismatch(i, *state[i]) for i in ids])
    st = [np.degrees(np.arccos(np.clip((np.trace(state[f-1][1][k].T @ state[f][1][k]) - 1)/2, -1, 1)))
          for f in range(1, N) if f not in jcfg.CUTS for k in range(5)]
    return f"IoU {m[:,0].mean():.3f} colour {m[:,1].mean():.3f} rot step p95 {np.percentile(st,95):.0f} max {max(st):.0f}"

if __name__ == "__main__":
    init_worker()
    d = np.load("fit/poses.npz")
    state = [(d["P"][i], d["Q"][i]) for i in range(N)]
    with Pool(jcfg.WORKERS, initializer=init_worker) as pool:
        for it, span in enumerate([4] if jcfg.FAST else [6, 4, 3]):
            t = time.time()
            for k in (0, 1, 2, 3, 4):
                jobs = []
                for i in range(N):
                    near = [j for j in range(i-span, i+span+1) if 0 <= j < N and fit.linked(i, j)]
                    jobs.append((i, state[i], [(state[j][0][k], state[j][1][k]) for j in near], k))
                C = [None]*N
                for i, c in pool.imap_unordered(cands_job, jobs, chunksize=4):
                    C[i] = c
                for i, j in enumerate(viterbi(C, k)):
                    P, Q = state[i][0].copy(), state[i][1].copy()
                    P[k], Q[k] = C[i][j][0], C[i][j][1]
                    state[i] = (P, Q)
            for parity in (0, 1, 0, 1):
                jobs = [(i, state[i], [(j, state[j]) for j in (i-1, i+1) if 0 <= j < N]) for i in range(parity, N, 2)]
                for i, P, Q in pool.imap_unordered(refine_job, jobs, chunksize=2):
                    state[i] = (P, Q)
            print(f"track {it}: {time.time()-t:.0f}s {metrics(state)}", flush=True)
            np.savez("fit/poses.npz", P=np.stack([s[0] for s in state]), Q=np.stack([s[1] for s in state]))
        a = np.load("fit/poses_perframe.npz")
        jobs = [(i, state[i], (a["P"][i], a["Q"][i]), [(j, state[j]) for j in (i-1, i+1) if 0 <= j < N]) for i in range(N)]
        for i, P, Q in pool.imap_unordered(rescue_job, jobs, chunksize=2):
            state[i] = (P, Q)
        print("rescued:", metrics(state), flush=True)
        np.savez("fit/poses.npz", P=np.stack([s[0] for s in state]), Q=np.stack([s[1] for s in state]))
