"""Choose both arms (then both legs) together along one path through the clip, so same-colour limbs
cannot trade places from frame to frame. fit/poses_outline.npz -> fit/poses.npz"""
import os, sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit, fit3, track, jcfg
N = jcfg.N

def explore(args):
    """fresh random restarts of arms, legs and torso for one frame"""
    i, start = args
    fr = fit3.make_frame(i, [])
    rng = np.random.default_rng(900 + i)
    out = []
    for n in range(3):
        P, Q = start[0].copy(), start[1].copy()
        if n == 1:
            for k in (1, 2, 3, 4):
                P[k] = 0; Q[k] = np.eye(3)
        P, Q = fit.optimise(fr, P, Q, rng, jcfg.rand(360), 1, parts=(3, 4, 1, 2))
        P, Q = fit3.torso_alone(fr, P, Q)
        P, Q = fit.optimise(fr, P, Q, rng, 0, 1, parts=(1, 2, 3, 4))
        out.append((P, Q))
    return i, out

def similar(i, count=4, reach=40):
    """other frames whose picture looks most like this one (a repeating march or dance gives good starts)"""
    a = fit.SEG[i]
    scored = []
    for j in range(max(0, i-reach), min(N, i+reach+1)):
        if abs(j - i) > 4 and fit.linked(i, j) and fit.ALPHA[j] < 0.3:
            b = fit.SEG[j]
            m = ((a > 0) & (a < 6)) | ((b > 0) & (b < 6))
            scored.append((((a != b) & m).sum() / max(m.sum(), 1), j))
    return [j for _, j in sorted(scored)[:count]]


def relabel(P, Q, a, b):
    """put part a where part b is and the other way round"""
    P2, Q2 = P.copy(), Q.copy()
    for k, other in ((a, b), (b, a)):
        c, R = fit.world(P, Q, other)
        Q2[k] = Q[0].T @ R
        P2[k] = Q[0].T @ (c - P[0]) - fit.PIV[k] - Q2[k] @ fit.OFF[k]
    return P2, Q2

def job(args):
    i, own, near, a, b = args
    fr = fit3.make_frame(i, [])
    P0, Q0 = own
    cands = [(P0[[a, b]], Q0[[a, b]])] + [(s[0][[a, b]], s[1][[a, b]]) for s in near]
    out = []
    def put(p, q):
        P, Q = P0.copy(), Q0.copy()
        P[[a, b]], Q[[a, b]] = p, q
        return P, Q
    for p, q in cands:
        P, Q = put(p, q)
        for P2, Q2 in ((P, Q), relabel(P, Q, a, b)):
            l = fr.total(P2, Q2)
            p2, q2 = P2[[a, b]], Q2[[a, b]]
            if all(np.sum((q2 - c[1])**2) > 0.1 or np.sum((p2 - c[0])**2) > 0.04 for c in out):
                out.append((p2.copy(), q2.copy(), l))
    out.sort(key=lambda c: c[2])
    refined = []
    for p, q, _ in out[:6]:
        P, Q = put(p, q)
        P, Q = fit.optimise(fr, P, Q, np.random.default_rng(i), 0, 1, parts=(a, b))
        refined.append((P[[a, b]], Q[[a, b]], fr.total(P, Q)))
    return i, refined + out[6:14]

def viterbi(C, a):
    cost = [np.array([c[2] for c in C[0]])]; back = [None]
    for f in range(1, N):
        P0 = np.array([c[0] for c in C[f-1]]); Q0 = np.array([c[1] for c in C[f-1]])
        P1 = np.array([c[0] for c in C[f]]);   Q1 = np.array([c[1] for c in C[f]])
        T = (110 * ((Q1[:, None] - Q0[None])**2).sum((2, 3, 4)) + 140 * ((P1[:, None] - P0[None])**2).sum((2, 3)))
        if not fit.linked(f-1, f):
            T *= 0
        tot = T + cost[-1][None]
        back.append(tot.argmin(1)); cost.append(tot.min(1) + np.array([c[2] for c in C[f]]))
    j = int(cost[-1].argmin()); path = [j]
    for f in range(N-1, 0, -1):
        j = int(back[f][j]); path.append(j)
    return path[::-1]

if __name__ == "__main__":
    fit3.init_worker()
    d = np.load("fit/poses.npz")
    state = [(d["P"][i], d["Q"][i]) for i in range(N)]
    print("start:", fit3.metrics(state), flush=True)
    with Pool(jcfg.WORKERS, initializer=fit3.init_worker) as pool:
        extra = {}
        if not jcfg.FAST:
            weak = [i for i in range(N) if fit.ALPHA[i] < 0.5 and fit.mismatch(i, *state[i])[1] < 0.88]
            extra = dict(pool.map(explore, [(i, state[i]) for i in weak], chunksize=1))
            print(f"extra restarts on {len(weak)} weak frames", flush=True)
        for it in range(1 if jcfg.FAST else 2):
            for a, b in ((3, 4), (1, 2)):
                jobs = [(i, state[i], [state[j] for j in range(i-4, i+5) if j != i and 0 <= j < N and fit.linked(i, j)] + [state[j] for j in similar(i)] + extra.get(i, []), a, b)
                        for i in range(N)]
                C = [None]*N
                for i, c in pool.imap_unordered(job, jobs, chunksize=2):
                    C[i] = c
                for i, j in enumerate(viterbi(C, a)):
                    P, Q = state[i][0].copy(), state[i][1].copy()
                    P[[a, b]], Q[[a, b]] = C[i][j][0], C[i][j][1]
                    state[i] = (P, Q)
            fit3.sweep(pool, state, 1, 0, 40 + it)
            print(f"pairs {it}:", fit3.metrics(state), flush=True)
            fit3.save(state)
