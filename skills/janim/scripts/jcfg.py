"""Settings of the current job, read from job.json in the working folder (shared by every pipeline stage)."""
import json, os, numpy as np

DEFAULTS = {"video": "", "n": 0, "fps": 30.0, "quality": "full", "workers": min(24, max(1, (os.cpu_count() or 4) - 2)),
            # camera of the reference viewer, in pixels of a 720x1280 frame
            "camera": {"pos": [0.60, -19.5, 4.15], "f": 1918.0, "cx": 373.0, "cy": 628.0},
            "roi": [40, 470, 680, 1100],          # screen area the character moves in
            "cuts": None, "yaw": None,            # None = find automatically
            "face_letters": False}

J = dict(DEFAULTS)
if os.path.exists("job.json"):
    J.update(json.load(open("job.json")))

N = int(J["n"])
WORKERS = int(J["workers"])
FAST = J["quality"] == "fast"
CUTS = sorted(int(c) for c in (J["cuts"] or []) if 4 < int(c) < N - 4)     # first frame of each new shot
_edges = [0] + CUTS + [N]
SEGMENTS = [(a, b) for a, b in zip(_edges[:-1], _edges[1:])]

def rand(n):
    """number of random restarts for the chosen quality"""
    return n // 3 if FAST and n else n

def yaw_track():
    return np.array(J["yaw"], float) if J["yaw"] is not None else np.zeros(max(N, 1))

def turning():
    """frames where the character is turning round: the torso heading is held loosely there"""
    y = yaw_track()
    t = np.abs(np.gradient(y)) > 1.5 if len(y) > 1 else np.zeros(len(y), bool)
    return np.convolve(t.astype(float), np.ones(13), "same")[:len(y)] > 0

def save(**kw):
    J.update(kw)
    json.dump(J, open("job.json", "w"), indent=1)
