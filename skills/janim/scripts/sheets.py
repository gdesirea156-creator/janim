"""Numbered contact sheets of the reference plus the basics for a pose sheet.  python sheets.py <video> <out folder>"""
import os, sys, cv2, numpy as np

def main(video, out):
    os.makedirs(out, exist_ok=True)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit("cannot open the video: " + video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, change, flash, last = [], [], [], None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        small = cv2.resize(f, (216, int(216 * f.shape[0] / f.shape[1])), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(float)
        change.append(0.0 if last is None else float(np.abs(g - last).mean()))
        flash.append(g[:len(g)//7].mean() > 150)
        last = g
        frames.append(small)
    n = len(frames)
    step = max(1, round(fps / 7.5))                 # about 7 poses a second
    ids = list(range(0, n, step))
    for page, start in enumerate(range(0, len(ids), 24)):
        tiles = []
        for i in ids[start:start+24]:
            t = frames[i].copy()
            cv2.putText(t, f"#{i} {i/fps:.2f}s", (5, 18), 0, 0.5, (0, 255, 255), 1)
            tiles.append(t)
        while len(tiles) % 8:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(os.path.join(out, f"sheet_{page+1:02d}.jpg"), np.vstack([np.hstack(tiles[r:r+8]) for r in range(0, len(tiles), 8)]))
    runs = []
    for i, on in enumerate(flash):
        if on and runs and i - runs[-1][1] <= 1:
            runs[-1][1] = i
        elif on:
            runs.append([i, i])
    peaks = sorted(sorted(range(n), key=lambda i: -change[i])[:12])
    info = [f"frames: {n}", f"fps: {fps:.2f}", f"length: {n/fps:.2f} s", f"white flashes (frames): {runs or 'none'}",
            f"biggest changes (frames): {peaks}", f"sheets: every {step} frames"]
    open(os.path.join(out, "video.txt"), "w").write("\n".join(info) + "\n")
    print("\n".join(info))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
