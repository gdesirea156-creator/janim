"""janim: reference video -> keyed R6 animation in Blender -> render -> comparison.

  python janim.py make    <video> [job folder] [--quality fast|full] [--cuts 177,300] [--letters] [--blender PATH]
  python janim.py setup                                  install what is missing and check Blender
  python janim.py sheets  <video> [job folder]           numbered frames for the pose sheet
  python janim.py fit     <video> <job folder> [...]      only the fitting
  python janim.py blender <job folder> [--letters]        build the scene, save janim.blend, render
  python janim.py compare <job folder>                    side by side video, sheets and report.md
"""
import os, sys, json, glob, shutil, argparse, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))

def find_blender(given):
    found = [given, os.environ.get("BLENDER"), shutil.which("blender")]
    found += sorted(glob.glob(r"C:\Program Files\Blender Foundation\Blender *\blender.exe"), reverse=True)
    found += ["/Applications/Blender.app/Contents/MacOS/Blender"]
    for p in found:
        if p and os.path.isfile(p):
            return p
    raise SystemExit("Blender not found: pass --blender PATH")

def setup():
    """install missing Python packages into the Python that runs janim"""
    import importlib.util
    need = {"numpy": "numpy", "cv2": "opencv-python", "scipy": "scipy", "numba": "numba", "imageio_ffmpeg": "imageio-ffmpeg"}
    missing = [pkg for mod, pkg in need.items() if importlib.util.find_spec(mod) is None]
    if missing:
        print("installing:", ", ".join(missing), flush=True)
        if subprocess.call([sys.executable, "-m", "pip", "install"] + missing):
            raise SystemExit("could not install " + ", ".join(missing) + " (janim is built with Python 3.11)")

def write_job(a, job):
    os.makedirs(job, exist_ok=True)
    cfg = {"video": os.path.abspath(a.video), "n": 0, "fps": 30.0, "quality": a.quality,
           "camera": {"pos": a.camera_pos, "f": a.focal, "cx": a.cx, "cy": a.cy},
           "roi": [40, 470, 680, 1100], "cuts": None, "yaw": None, "face_letters": a.letters}
    if a.cuts:
        cfg["cuts"] = [int(x) for x in a.cuts.replace(",", " ").split()]
    json.dump(cfg, open(os.path.join(job, "job.json"), "w"), indent=1)

def run(cmd, **kw):
    code = subprocess.call(cmd, **kw)
    if code:
        raise SystemExit(code)

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["make", "fit", "blender", "compare", "setup", "sheets"])
    p.add_argument("paths", nargs="*", help="<video> [job folder], or just <job folder>")
    p.add_argument("--quality", choices=["fast", "full"], default="full")
    p.add_argument("--cuts", help="first frame of each new shot; default: found from white flashes")
    p.add_argument("--letters", action="store_true", help="put the face letters on the rig (off: no words)")
    p.add_argument("--blender")
    p.add_argument("--camera-pos", type=float, nargs=3, default=[0.60, -19.5, 4.15])
    p.add_argument("--focal", type=float, default=1918.0)
    p.add_argument("--cx", type=float, default=373.0)
    p.add_argument("--cy", type=float, default=628.0)
    a = p.parse_args()
    setup()
    if a.command == "setup":
        print("packages ok\nBlender:", find_blender(a.blender))
        return
    if not a.paths:
        p.error("give the video or the job folder")
    if a.command in ("make", "fit", "sheets"):
        if not os.path.isfile(a.paths[0]):
            p.error("no such video: " + a.paths[0])
        name = os.path.splitext(os.path.basename(a.paths[0]))[0]
        job = os.path.abspath(a.paths[1] if len(a.paths) > 1 else "janim_" + name)
    else:
        job = os.path.abspath(a.paths[-1])
    if a.command == "sheets":
        run([sys.executable, os.path.join(HERE, "sheets.py"), a.paths[0], os.path.join(job, "watch")])
        return
    if a.command == "make":
        find_blender(a.blender)          # fail now, not after the long fit
    if a.command in ("make", "fit"):
        a.video = a.paths[0]
        write_job(a, job)
        print("fitting; progress is in status.json and janim.log in", job, flush=True)
        run([sys.executable, os.path.join(HERE, "run.py"), job])
    if a.command in ("make", "blender"):
        path = os.path.join(job, "job.json")
        cfg = json.load(open(path))
        if a.command == "blender":
            cfg["face_letters"] = a.letters
            json.dump(cfg, open(path, "w"), indent=1)
        shutil.rmtree(os.path.join(job, "render"), ignore_errors=True)
        with open(os.path.join(job, "blender.log"), "w") as log:
            run([find_blender(a.blender), "--background", "--factory-startup", "--python-exit-code", "1",
                 "--python", os.path.join(HERE, "blender_make.py"), "--", job], stdout=log, stderr=subprocess.STDOUT)
        print("saved", os.path.join(job, "janim.blend"), flush=True)
    if a.command in ("make", "compare"):
        run([sys.executable, os.path.join(HERE, "compare.py")], cwd=job, env=dict(os.environ, OMP_NUM_THREADS="1"))

if __name__ == "__main__":
    main()
