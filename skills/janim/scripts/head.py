"""Fit head tilt / turn from its grey outline and the eyes and mouth, then smooth. Updates fit/poses_final.npz."""
import os, sys, numpy as np, cv2
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit, steady, jcfg
N = jcfg.N
from fit import CAM, FPX, CX, CY, rotv, world

plate = cv2.imread("reference/plate.png").astype(np.float32)
# the shared plate still carries a grey ghost of the head, which cut the lower half off the head mask: take the
# backdrop behind the head row by row from the empty left margin instead
_clean = cv2.imread(f"reference/frames/{int(np.argmin(np.load('fit/seg.npz')['alpha'])):04d}.png").astype(np.float32)
plate[:700] = np.median(_clean[:700, 20:90], axis=1)[:, None, :]
R_H, H_H, RB = 0.575, 1.15, 0.28
ALPHA = np.load("fit/seg.npz")["alpha"]

# head surface points (for the outline) and face feature points
_t = np.linspace(0, 2*np.pi, 28, endpoint=False)
PROFILE = [(R_H - RB + RB*np.cos(a), s*(H_H/2 - RB + RB*np.sin(a))) for s in (-1, 1) for a in np.radians([0, 30, 60, 90])]
SURF = np.array([(r*np.cos(t), r*np.sin(t), z) for r, z in PROFILE for t in _t])
def on_face(x, z):
    return (x, -np.sqrt(R_H**2 - x*x), z)
FEAT = np.array([on_face(ex, 0.25 + dz) for ex in (-0.15, 0.15) for dz in (-0.05, 0.0, 0.05)] +
                [on_face(-0.23 + 0.46*i/10, -0.17 - 0.17*np.sin(np.pi*i/10)) for i in range(11)])

def project(X):
    d = X - CAM
    return np.stack([CX + FPX*d[:, 0]/d[:, 1], CY - FPX*d[:, 2]/d[:, 1]], 1)

def observe(i, guess):
    """head mask, face-feature pixels and ignore mask in a 220 px window around the expected head"""
    f = cv2.imread(f"reference/frames/{i:04d}.png").astype(np.float32)
    a = float(ALPHA[i])
    if a > 0.02:
        f = np.clip((f - 255*a) / max(1 - a, 0.1), 0, 255)
    u, v = project(guess[None])[0]
    x0, y0 = int(u) - 110, int(v) - 110
    x0, y0 = max(0, min(x0, 500)), max(0, min(y0, 1060))
    roi = f[y0:y0+220, x0:x0+220].astype(np.uint8)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    diff = np.abs(cv2.GaussianBlur(roi, (3, 3), 0).astype(np.float32) - plate[y0:y0+220, x0:x0+220]).max(2)
    colour = (hsv[..., 1] > 120) & (hsv[..., 2] > 22) & (diff > 22)
    grey = ((hsv[..., 1] < 80) & (diff > 11) & (hsv[..., 2] > 30)).astype(np.uint8)
    grey = cv2.morphologyEx(grey, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    n, lab, st, cen = cv2.connectedComponentsWithStats(grey)
    best, score = 0, 0
    for k in range(1, n):
        dist = np.hypot(cen[k][0] - (u - x0), cen[k][1] - (v - y0))
        s = st[k, 4] / (1 + (dist/45.0)**2)
        if dist < 90 and s > score:
            best, score = k, s
    mask = (lab == best).astype(np.uint8) if best else np.zeros(grey.shape, np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask, cnts, -1, 1, -1)
    # eyes and mouth: near-black pixels just inside the head
    inner = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    hull = np.zeros_like(mask)
    if cnts:
        cv2.fillConvexPoly(hull, cv2.convexHull(max(cnts, key=cv2.contourArea)), 1)
    hull = cv2.erode(hull, np.ones((7, 7), np.uint8))
    dark = (roi.max(2) < 55) & (hull > 0) & (inner > 0) & ~colour
    pts = np.argwhere(dark)[:, ::-1].astype(float)
    if len(pts) > 160:
        pts = pts[np.linspace(0, len(pts)-1, 160).astype(int)]
    return mask, pts, colour, np.array([x0, y0], float)

def job(args):
    i, P, Q = args
    if ALPHA[i] > 0.75:
        return i, P[5], Q[5], 0.0
    c0, _ = world(P, Q, 5)
    mask, feat, colour, org = observe(i, c0)
    area = int(mask.sum())
    if area < 900:
        return i, P[5], Q[5], 0.02
    torsoR = Q[0]

    def loss(t, q):
        c = P[0] + torsoR @ (fit.PIV[5] + t + q @ fit.OFF[5])
        R = torsoR @ q
        poly = (project(c + SURF @ R.T) - org).astype(np.float32)
        r = np.zeros(mask.shape, np.uint8)
        cv2.fillConvexPoly(r, cv2.convexHull(poly).astype(np.int32), 1)
        s = float((((r != mask) & ~colour)).sum())
        # face points that look towards the camera
        X = c + FEAT @ R.T
        normals = (FEAT * (1, 1, 0)) @ R.T
        front = ((CAM - X) * normals).sum(1) > 0.25 * np.linalg.norm(CAM - X, axis=1) * np.linalg.norm(normals, axis=1)
        uv = project(X) - org
        inside = np.array([0 <= x < 220 and 0 <= y < 220 and not colour[int(y), int(x)] for x, y in uv])
        vis = uv[front & inside]
        if len(feat) > 12 and len(vis):
            d = np.linalg.norm(feat[:, None] - vis[None], axis=2)
            s += 22 * (np.minimum(d.min(1), 25).mean() + np.minimum(d.min(0), 25).mean())
        elif len(feat) > 12:
            s += 900
        elif ALPHA[i] < 0.05:          # under a flash the face just washes out: not proof it is turned away
            s += 18 * len(vis)
        return s + 120*np.sum((q - np.eye(3))**2) + 900*np.sum(t**2)

    best = (loss(np.zeros(3), np.eye(3)), np.zeros(3), np.eye(3))
    for yaw in np.radians([-60, -35, -15, 15, 35, 60]):
        for pitch in np.radians([-20, 0, 20]):
            q = rotv(np.array([0, 0, yaw])) @ rotv(np.array([pitch, 0, 0]))
            l = loss(np.zeros(3), q)
            if l < best[0]:
                best = (l, np.zeros(3), q)
    l, t, q = best
    for sr, st in zip(np.radians([14, 7, 3.5, 1.8]), [0.1, 0.06, 0.035, 0.02]):
        for _ in range(5):
            moved = False
            for ax in range(3):
                for sg in (1, -1):
                    v = np.zeros(3); v[ax] = sg*sr
                    l2 = loss(t, rotv(v) @ q)
                    if l2 < l: l, q, moved = l2, rotv(v) @ q, True; break
                for sg in (1, -1):
                    t2 = t.copy(); t2[ax] += sg*st
                    l2 = loss(t2, q)
                    if l2 < l: l, t, moved = l2, t2, True; break
            if not moved: break
    return i, t, q, min(area / 5000.0, 1.0) * (1.6 if len(feat) > 12 else 0.6) * max(0.05, 1 - 2.5*float(ALPHA[i]))

if __name__ == "__main__":
    d = np.load("fit/poses_final.npz"); P, Q = d["P"].copy(), d["Q"].copy()
    w = np.zeros(N)
    with Pool(jcfg.WORKERS) as pool:
        for i, t, q, conf in pool.imap_unordered(job, [(i, P[i], Q[i]) for i in range(N)], chunksize=2):
            P[i, 5], Q[i, 5], w[i] = t, q, max(conf, 0.02)
    # smooth relative to the torso
    for a, b in steady.SEGMENTS:
        q = steady.to_quat(Q[a:b, 5])
        for n in range(1, len(q)):
            if q[n] @ q[n-1] < 0:
                q[n] = -q[n]
        Q[a:b, 5] = steady.from_quat(steady.solve(q, w[a:b], 2.0))
        P[a:b, 5] = steady.solve(P[a:b, 5], w[a:b], 3.0)
    np.savez("fit/poses_final.npz", P=P, Q=Q)
    ang = np.degrees(np.arccos(np.clip((np.trace(Q[:, 5], axis1=1, axis2=2) - 1)/2, -1, 1)))
    print(f"head fitted on {int((w > 0.1).sum())} frames; turn from rest mean {ang.mean():.0f} deg, max {ang.max():.0f} deg")
