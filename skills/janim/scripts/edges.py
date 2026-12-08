"""Reference outlines between parts and faces (letters removed), at fit resolution -> fit/edges.npz"""
import os, sys, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seg, jcfg

d = np.load("fit/seg.npz"); SEG, ALPHA = d["seg"], d["alpha"]
out = []
for i in range(jcfg.N):
    f = cv2.imread(f"reference/frames/{i:04d}.png").astype(np.float32)
    a = float(ALPHA[i])
    if a > 0.02:
        f = np.clip((f - 255*a) / max(1 - a, 0.1), 0, 255)
    roi = cv2.bilateralFilter(f.astype(np.uint8)[seg.Y0:seg.Y1, seg.X0:seg.X1], 5, 30, 3)
    e = np.zeros(roi.shape[:2], np.uint8)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    for ch in range(3):
        e |= cv2.Canny(lab[..., ch], 30, 75)
    full = cv2.resize(SEG[i], (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
    colour = ((full >= 1) & (full <= 5)).astype(np.uint8)
    near = cv2.dilate(colour, np.ones((7, 7), np.uint8)) > 0
    # letters: pale pixels sitting inside a coloured face
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    pale = ((hsv[..., 1] < 110) & (hsv[..., 2] > 120)).astype(np.uint8)
    inside = cv2.morphologyEx(colour, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    inside = cv2.erode(inside, np.ones((9, 9), np.uint8))
    letters = cv2.dilate(pale & inside, np.ones((7, 7), np.uint8)) > 0
    e[(~near) | letters] = 0
    small = cv2.resize(e, (SEG.shape[2], SEG.shape[1]), interpolation=cv2.INTER_AREA)
    out.append((small > 50).astype(np.uint8) if a < 0.75 else np.zeros_like(small))
np.savez_compressed("fit/edges.npz", edge=np.stack(out))
