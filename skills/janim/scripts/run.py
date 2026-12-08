"""Run the whole pipeline for one job folder:  python run.py <job folder>   (job.json inside it)."""
import os, sys, json, time, shutil, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = [("Reading the video", "prep.py", []), ("Finding face colours", "seg.py", []), ("Finding outlines", "edges.py", []),
          ("Reading which way it faces", "heading.py", []), ("Fitting every frame", "fit.py", []),
          ("Tracking parts through time", "track.py", []), ("Retrying weak frames", "repair.py", []),
          ("Matching outlines (1/3)", "fit3.py", ["a"]), ("Matching outlines (2/3)", "fit3.py", ["b"]),
          ("Matching outlines (3/3)", "fit3.py", ["c"]), ("Untangling same-colour limbs", "pairs.py", []),
          ("Removing shake (1/2)", "steady.py", []), ("Removing shake (2/2)", "steady2.py", []),
          ("Fitting the head", "head.py", []), ("Matching the lighting", "light.py", [])]

def status(**kw):
    with open("status.tmp", "w") as f:
        json.dump(kw, f)
    try:
        os.replace("status.tmp", "status.json")
    except PermissionError:          # the add-on is reading it right now
        pass

if __name__ == "__main__":
    os.chdir(sys.argv[1])
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    log = open("janim.log", "w")
    t0 = time.time()
    for n, (label, script, args) in enumerate(STAGES):
        status(stage=label, i=n, total=len(STAGES))
        log.write(f"\n== {label} ({time.time()-t0:.0f}s)\n"); log.flush()
        code = subprocess.call([sys.executable, os.path.join(HERE, script)] + args, stdout=log, stderr=subprocess.STDOUT, env=env)
        if code:
            status(stage=label, i=n, total=len(STAGES), error=f"{script} failed, see janim.log")
            raise SystemExit(code)
        if script == "fit.py":
            shutil.copy("fit/poses.npz", "fit/poses_perframe.npz")
    status(stage="Finished", i=len(STAGES), total=len(STAGES), done=True)
    log.write(f"\ndone in {time.time()-t0:.0f}s\n")
