"""Extra multi-start attempts on the weakest frames; a new pose is kept only if it scores clearly better."""
import os, sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit, track, jcfg    # track installs the temporal prior
N = jcfg.N

def job(args):
    i, state = args
    own = state[i]
    rng = np.random.default_rng(7000 + i)
    near = [(j, state[j]) for j in (i-1, i+1) if j in state]
    def scorer():
        fr = fit.make_frame(i, [s for j, s in near if fit.linked(i, j)])
        return fr
    soft = lambda P, Q: scorer().total(P, Q)
    best = (soft(*own), own)
    starts = [state[j] for j in (i-3, i-2, i-1, i+1, i+2, i+3) if j in state and fit.linked(i, j)]
    cold = fit.job_cold(i)
    starts.append((cold[1], cold[2]))
    for s in starts:
        fr = fit.make_frame(i, [])
        P, Q = fit.optimise(fr, s[0], s[1], rng, jcfg.rand(150), 2, parts=(0, 3, 4, 1, 2, 5))
        l = soft(P, Q)
        if l < best[0]:
            best = (l, (P, Q))
    return i, best[1]

if __name__ == "__main__":
    fit.init_worker()
    d = np.load("fit/poses.npz")
    state = {i: (d["P"][i], d["Q"][i]) for i in range(N)}
    with Pool(jcfg.WORKERS, initializer=fit.init_worker) as pool:
        for it in range(1 if jcfg.FAST else 2):
            weak = [i for i in range(N) if fit.ALPHA[i] < 0.6 and fit.mismatch(i, *state[i])[1] < 0.82]
            if not weak:
                break
            before = np.mean([fit.mismatch(i, *state[i])[1] for i in weak])
            for i, s in pool.map(job, [(i, state) for i in weak], chunksize=1):
                state[i] = s
            after = np.mean([fit.mismatch(i, *state[i])[1] for i in weak])
            print(f"repair {it}: {len(weak)} weak frames, colour {before:.3f} -> {after:.3f}; all: {track.metrics(state)}", flush=True)
            np.savez("fit/poses.npz", P=np.stack([state[i][0] for i in range(N)]), Q=np.stack([state[i][1] for i in range(N)]))
