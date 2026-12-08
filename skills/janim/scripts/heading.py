"""Which way the character faces, from how much of each face colour is on screen; also finds shot cuts."""
import numpy as np, jcfg

def estimate(seg, alpha):
    r, b, y, g = [(seg == c).sum((1, 2)).astype(float) for c in (1, 2, 3, 4)]
    v = np.stack([r - b, g - y], 1)                  # (towards camera, towards screen right)
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1)
    w = np.clip(1 - 2 * alpha, 0.02, 1)[:, None]
    return v * w

if __name__ == "__main__":
    d = np.load("fit/seg.npz"); seg, alpha = d["seg"], d["alpha"]
    n = len(alpha); v = estimate(seg, alpha)
    cuts = jcfg.J["cuts"]
    if cuts is None:                                 # a flash that hides a jump in heading is a cut
        cuts, i = [], 0
        while i < n:
            if alpha[i] > 0.5:
                j = i
                while j < n and alpha[j] > 0.5:
                    j += 1
                a, b = i, j
                while a > 0 and alpha[a] > 0.2: a -= 1
                while b < n - 1 and alpha[b] > 0.2: b += 1
                before, after = v[max(0, a-4):a+1].sum(0), v[b:b+5].sum(0)
                cos = before @ after / max(np.linalg.norm(before) * np.linalg.norm(after), 1e-6)
                if cos < 0.5:
                    cuts.append(i + int(np.argmax(alpha[i:j])))
                i = j
            else:
                i += 1
    if jcfg.J["yaw"] is None:
        out = np.zeros(n)
        edges = [0] + list(cuts) + [n]
        k = np.ones(11) / 11
        for a, b in zip(edges[:-1], edges[1:]):
            pad = np.pad(v[a:b], ((5, 5), (0, 0)), "edge")
            s = np.stack([np.convolve(pad[:, c], k, "valid") for c in (0, 1)], 1)
            ang = np.unwrap(np.arctan2(s[:, 1], s[:, 0]))
            out[a:b] = np.degrees(ang)
        jcfg.save(yaw=[round(float(x), 1) for x in out], cuts=[int(c) for c in cuts])
    else:
        jcfg.save(cuts=[int(c) for c in cuts])
    print("cuts:", cuts, flush=True)
