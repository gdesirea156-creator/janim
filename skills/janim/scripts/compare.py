"""Score every rendered frame and part against the reference; write sheets, a side-by-side video and report.md.
Run with the job folder as the working directory."""
import os, sys, json, subprocess, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit, seg, jcfg

N = jcfg.N
fit.init_worker()
d = np.load("fit/poses_final.npz"); P, Q = d["P"], d["Q"]
os.makedirs("compare", exist_ok=True)
NAMES = ["torso", "right arm", "left arm", "right leg", "left leg"]
frames = []
for i in range(N):
    ref = cv2.imread(f"reference/frames/{i:04d}.png")
    r = cv2.imread(f"render/{i:04d}.png")
    a = float(fit.ALPHA[i])
    rec = {"f": i, "alpha": round(a, 2)}
    if a < 0.5:
        # score the actual Blender render, colour classes only
        sr, _ = seg.segment(r)
        s = fit.SEG[i]
        A = (s >= 1) & (s <= 5); B = (sr >= 1) & (sr <= 5)
        rec["iou"] = round(float((A & B).sum() / max((A | B).sum(), 1)), 3)
        rec["colour"] = round(float((A & B & (s == sr)).sum() / max((A | B).sum(), 1)), 3)
        # which part is wrong
        zb = np.full(s.shape, 1e9); cb = np.zeros(s.shape, np.uint8); owner = -np.ones(s.shape, int)
        for k in range(6):
            c, R = fit.world(P[i], Q[i], k)
            before = zb.copy()
            fit.cast(c, np.ascontiguousarray(R), fit.HALF[k], k == 5, *s.shape, zb, cb)
            owner[zb < before] = k
        rec["parts"] = {}
        for k, n in enumerate(NAMES):
            m = (owner == k) & (s != 255)
            vis = int(m.sum())
            bad = float(((s != cb) & m).sum() / max(vis, 1))
            rec["parts"][n] = [vis, round(bad, 2)]
    frames.append(rec)
json.dump(frames, open("compare/frame_scores.json", "w"))

def ranges(ids):
    out = []
    for i in sorted(ids):
        if out and i - out[-1][1] <= 2: out[-1][1] = i
        else: out.append([i, i])
    return ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in out)

ok = [x for x in frames if "iou" in x]
iou = np.array([x["iou"] for x in ok]); col = np.array([x["colour"] for x in ok])
lines = ["# janim comparison", "",
         f"Scored {len(ok)} of {N} frames (white flashes left out).",
         f"Silhouette overlap {iou.mean():.0%}, same face colour {col.mean():.0%}.",
         "", "## Off by frame", "", f"- Poor (colour under 75%): {ranges([x['f'] for x in ok if x['colour'] < .75]) or 'none'}"]
for n in NAMES:
    wrong = ranges([x["f"] for x in ok if x["parts"][n][0] > 250 and x["parts"][n][1] > 0.35])
    hidden = ranges([x["f"] for x in ok if x["parts"][n][0] < 120])
    lines.append(f"- {n}: wrong faces {wrong or 'none'}; hidden (pose is a guess) {hidden or 'none'}")
open("report.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))

def sheet(ids, name, cols=4):
    T = []
    for i in ids:
        ref = cv2.imread(f"reference/frames/{i:04d}.png")[500:1100, 60:660]
        com = cv2.imread(f"render/{i:04d}.png")[500:1100, 60:660]
        t = np.hstack([cv2.resize(ref, (200, 200)), cv2.resize(com, (200, 200))])
        cv2.putText(t, str(i), (4, 20), 0, 0.65, (0, 255, 255), 2); cv2.line(t, (200, 0), (200, 200), (255, 255, 255), 2)
        cv2.rectangle(t, (0, 0), (399, 199), (255, 255, 255), 1)
        T.append(t)
    while len(T) % cols: T.append(np.zeros_like(T[0]))
    cv2.imwrite(name, np.vstack([np.hstack(T[r:r+cols]) for r in range(0, len(T), cols)]), [1, 93])

step = max(1, N // 56)
ids = list(range(0, N, step))
for n in range(0, len(ids), 28):
    sheet(ids[n:n+28], f"compare/sheet_{n//28+1}.jpg")
if ok:
    sheet([x["f"] for x in sorted(ok, key=lambda x: x["colour"])[:60:5]], "compare/worst.jpg")

raw = "compare/side_by_side_raw.mp4"
vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), jcfg.J["fps"], (1080, 960))
for i in range(N):
    a = cv2.resize(cv2.imread(f"reference/frames/{i:04d}.png"), (540, 960))
    b = cv2.resize(cv2.imread(f"render/{i:04d}.png"), (540, 960))
    t = np.hstack([a, b])
    cv2.putText(t, f"reference  #{i}", (12, 34), 0, 0.8, (0, 255, 255), 2)
    cv2.putText(t, "janim", (552, 34), 0, 0.8, (0, 255, 255), 2)
    cv2.line(t, (540, 0), (540, 960), (255, 255, 255), 2)
    vw.write(t)
vw.release()
import imageio_ffmpeg
subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", raw, "-i", jcfg.J["video"],
                "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p", "-c:a", "copy",
                "-shortest", "compare/side_by_side.mp4"], check=True)
os.remove(raw)
print("video: compare/side_by_side.mp4")
