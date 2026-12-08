"""Second anti-shake stage: start from the smooth path and re-fit each frame against the picture while it is
held to the curve its neighbours define (so accuracy comes back without the jitter)."""
import os, sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit, fit3, steady, jcfg
N = jcfg.N
from steady import to_world, to_local, from_quat, to_quat, SEGMENTS

def targets(C, R):
    """for each frame: where the acceleration penalty would put it, given the neighbouring frames"""
    Ct, Rt = C.copy(), R.copy()
    for a, b in SEGMENTS:
        for k in range(6):
            q = to_quat(R[a:b, k])
            for i in range(1, len(q)):
                if q[i] @ q[i-1] < 0:
                    q[i] = -q[i]
            for arr, out in ((q, None), (C[a:b, k], None)):
                n = len(arr)
                pad = np.concatenate([2*arr[:1] - arr[2:0:-1], arr, 2*arr[-1:] - arr[-2:-4:-1]])
                t = (4*(pad[1:n+1] + pad[3:n+3]) - (pad[0:n] + pad[4:n+4])) / 6
                if arr is q:
                    Rt[a:b, k] = from_quat(t)
                else:
                    Ct[a:b, k] = t
    return Ct, Rt

def looseness():
    """where the picture changes fast (a march, a spin) hold the smooth path less, or the swing gets flattened"""
    S = fit.SEG
    change = np.zeros(N)
    for i in range(1, N):
        a, b = S[i-1], S[i]
        m = ((a > 0) & (a < 6)) | ((b > 0) & (b < 6))
        change[i] = ((a != b) & m).sum() / max(m.sum(), 1) if fit.linked(i-1, i) else 0
    change = np.convolve(np.pad(change, 6, "edge"), np.ones(13) / 13, "valid")
    return np.where(change > 0.32, 0.18, 1.0)

if __name__ == "__main__":
    fit3.init_worker()
    d = np.load("fit/final_30_6.npz"); P, Q = d["P"].copy(), d["Q"].copy()
    print("start:", steady.jitter(P, Q), "|", fit3.metrics(list(zip(P, Q))), flush=True)
    loose = looseness()
    with Pool(jcfg.WORKERS, initializer=fit3.init_worker) as pool:
        for it, mu in enumerate([2500, 6000] if jcfg.FAST else [2500, 4000, 4000, 6000, 6000]):
            for colour in range(3):
                C, R = to_world(P, Q)
                Ct, Rt = targets(C, R)
                jobs = [(i, (P[i], Q[i]), (Ct[i], Rt[i]), mu * loose[i]) for i in range(colour, N, 3)]
                for i, p, q in pool.imap_unordered(steady.pulled_job, jobs, chunksize=1):
                    P[i], Q[i] = p, q
            print(f"mu {mu}:", steady.jitter(P, Q), "|", fit3.metrics(list(zip(P, Q))), flush=True)
    # depth is barely visible from one camera: keep it calm
    C, R = to_world(P, Q)
    for a, b in SEGMENTS:
        for k in range(6):
            C[a:b, k, 1:2] = steady.solve(C[a:b, k, 1:2], np.ones(b-a)*0.3, 3.0)
    P, Q = to_local(C, R)
    np.savez("fit/poses_final.npz", P=P, Q=Q)
    print("final:", steady.jitter(P, Q), "|", fit3.metrics(list(zip(P, Q))), flush=True)
