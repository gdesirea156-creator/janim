"""Video -> reference/frames/*.png (720x1280) and a clean background plate."""
import os, glob, numpy as np, cv2, jcfg

def fit_frame(f):
    """scale to 1280 high, then centre crop / pad to 720 wide"""
    h, w = f.shape[:2]
    if (w, h) == (720, 1280):
        return f
    f = cv2.resize(f, (int(round(w * 1280 / h)), 1280), interpolation=cv2.INTER_AREA)
    w = f.shape[1]
    if w >= 720:
        x = (w - 720) // 2
        return f[:, x:x+720]
    left = (720 - w) // 2
    return cv2.copyMakeBorder(f, 0, 0, left, 720 - w - left, cv2.BORDER_REPLICATE)

if __name__ == "__main__":
    os.makedirs("reference/frames", exist_ok=True); os.makedirs("fit", exist_ok=True)
    for old in glob.glob("reference/frames/*.png"):
        os.remove(old)
    cap = cv2.VideoCapture(jcfg.J["video"])
    if not cap.isOpened():
        raise SystemExit("cannot open the video: " + jcfg.J["video"])
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n, sample = 0, []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f = fit_frame(f)
        cv2.imwrite(f"reference/frames/{n:04d}.png", f)
        if n % 4 == 0:
            sample.append(f)
        n += 1
    if n < 8:
        raise SystemExit("the video is too short")
    # plate: per pixel median of what is not the character (bright colours) and not a white flash
    S = np.stack(sample[::max(1, len(sample) // 90)]).astype(np.float32)
    keep = np.ones(S.shape[:3], bool)
    for i, f in enumerate(S):
        hsv = cv2.cvtColor(f.astype(np.uint8), cv2.COLOR_BGR2HSV)
        keep[i] = ~((hsv[..., 1] > 120) & (hsv[..., 2] > 22))
        if f[20:200].mean() > 80:
            keep[i] = False
    S[~keep] = np.nan
    plate = np.empty(S.shape[1:], np.float32)
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")
        for y in range(0, 1280, 64):
            plate[y:y+64] = np.nanmedian(S[:, y:y+64], axis=0)
    bad = np.isnan(plate)
    row = np.nan_to_num(np.nanmedian(np.where(bad, np.nan, plate)[:, 20:90], axis=1), nan=60.0)
    plate = np.where(bad, row[:, None, :], plate)
    cv2.imwrite("reference/plate.png", plate.astype(np.uint8))
    jcfg.save(n=n, fps=float(fps))
    print(f"{n} frames at {fps:.2f} fps", flush=True)
