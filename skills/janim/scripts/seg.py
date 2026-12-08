import os
"""Reference frames -> per-pixel face-colour classes (0 bg, 1 red, 2 blue, 3 yellow, 4 green, 5 orange, 6 head, 255 ignore)."""
import cv2, numpy as np, jcfg
N = jcfg.N

X0, Y0, X1, Y1 = jcfg.J["roi"]
S = 3      # region of interest and downscale
PAL = np.array([(60,60,60),(30,20,200),(200,120,20),(20,190,230),(80,180,20),(20,130,240),(180,180,180),(255,0,255)], np.uint8)

plate = cv2.imread("reference/plate.png").astype(np.float32)

def alpha_of(f):
    """strength of the white flash overlay, from the empty top strip"""
    b = f[20:200].mean()
    return float(np.clip((b - 60.0) / (253.0 - 60.0), 0, 1))

def segment(f):
    a = alpha_of(f)
    g = f.astype(np.float32)
    if a > 0.02:
        g = np.clip((g - 255 * a) / max(1 - a, 0.06), 0, 255)
    g8 = g.astype(np.uint8)[Y0:Y1, X0:X1]
    hsv = cv2.cvtColor(g8, cv2.COLOR_BGR2HSV)
    H, Sa, V = [hsv[..., i].astype(np.int16) for i in range(3)]
    diff = np.abs(cv2.GaussianBlur(g8, (3, 3), 0).astype(np.float32) - plate[Y0:Y1, X0:X1]).max(2)
    col = (Sa > 120) & (V > 22) & (diff > 22 + 40 * a)
    c = np.zeros(H.shape, np.uint8)
    c[col & ((H <= 9) | (H >= 160))] = 1
    c[col & (H > 88) & (H <= 135)] = 2
    c[col & (H > 19) & (H <= 36)] = 3
    c[col & (H > 38) & (H <= 88)] = 4
    c[col & (H > 9) & (H <= 19)] = 5
    # grey things that are not background: the head (large) or letters / soft edges (small)
    grey = ((Sa < 70) & (diff > 20 + 40 * a)).astype(np.uint8)
    head = cv2.morphologyEx(grey, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    n, lab, st, cen = cv2.connectedComponentsWithStats(head)
    if n > 1:
        k = 1 + int(np.argmax(st[1:, 4]))
        c[(lab == k) & (c == 0)] = 6
    c[(c == 0) & ((grey > 0) | ((diff > 30 + 40 * a) & (Sa >= 70)))] = 255
    # drop isolated specks (floor markers, compression noise)
    fg = ((c > 0) & (c < 255)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
    big = np.isin(lab, [i for i in range(1, n) if st[i, 4] > 900])
    keep = cv2.dilate(big.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    c[(~keep) & (c > 0)] = 0
    small = cv2.resize(c, ((X1 - X0) // S, (Y1 - Y0) // S), interpolation=cv2.INTER_NEAREST)
    return small, a

def colorize(c):
    return PAL[np.where(c == 255, 7, c)]

if __name__ == "__main__":
    out, alphas = [], []
    for i in range(N):
        c, a = segment(cv2.imread(f"reference/frames/{i:04d}.png"))
        out.append(c); alphas.append(a)
    np.savez_compressed("fit/seg.npz", seg=np.stack(out), alpha=np.array(alphas))
