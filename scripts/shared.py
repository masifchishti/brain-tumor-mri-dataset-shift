"""Shared code, version 2 (version 1 plus stage1_roi; nothing else changed). Implements protocol v2: A10 + A13 image
preparation, A17 augmentation, A12 tumor-size cut points, partitions and data access. No model is trained here."""
import os, glob, json, time, functools
import numpy as np, pandas as pd, cv2, h5py

R = os.environ.get("SHARED_ROOT", "/kaggle/input/datasets/mohammadasifchishti")
SIZE, BG, LO, HI = 224, -3.0, -3.0, 6.0


class Clock:
    """Prints elapsed time and time left."""
    def __init__(self, n, label="", every=60):
        self.t0, self.n, self.label, self.every, self.last = time.time(), n, label, every, 0.0
    def tick(self, i):
        now = time.time()
        if now - self.last >= self.every or i + 1 == self.n:
            self.last = now
            el = now - self.t0
            left = el * (self.n - i - 1) / max(i + 1, 1)
            print(f"{self.label} {i+1}/{self.n} | elapsed {el/60:.1f} min | left {left/60:.1f} min", flush=True)


# ---------------------------------------------------------------- A10: crop, pad, resize
def stage1(img, tumor=None):
    """Crop to brain box (5% margin), pad to square, resize to 224. Returns dict or None (skip)."""
    img = np.asarray(img, dtype=np.float32)
    if not np.isfinite(img).all():
        raise ValueError("non-finite values in slice")
    p = float(np.percentile(img, 99.5))
    if p <= 0:
        return None
    brain = img > 0.05 * p
    if brain.sum() < 0.01 * img.size:
        return None
    ys, xs = np.nonzero(brain)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = int(round(0.05 * max(y1 - y0, x1 - x0)))
    y0, x0 = max(y0 - m, 0), max(x0 - m, 0)
    y1, x1 = min(y1 + m, img.shape[0]), min(x1 + m, img.shape[1])
    crop, bm = img[y0:y1, x0:x1], brain[y0:y1, x0:x1].astype(np.uint8)
    tm = None if tumor is None else (np.asarray(tumor)[y0:y1, x0:x1] > 0).astype(np.uint8)
    h, w = crop.shape
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2

    def pad(a):
        out = np.zeros((s, s), a.dtype)
        out[top:top + h, left:left + w] = a
        return out

    raw = cv2.resize(pad(crop), (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    bm = cv2.resize(pad(bm), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
    tm = None if tm is None else cv2.resize(pad(tm), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
    if bm.sum() == 0:
        return None
    return {"raw": raw, "brain": bm, "tumor": tm}


# ---------------------------------------------------------------- oracle-ROI crop (update 2, item a)
def stage1_roi(img, tumor, margin=0.20):
    """Oracle-ROI input: the tumor-mask bounding box, expanded by 20% of its own height and width on each side,
    padded to a square and resized to 224. The brain mask is the one of the whole slice (same rule as A10) and is
    cropped alike; scaling afterwards is A13. The tumor mask is used only to place this crop. Returns dict or None."""
    img = np.asarray(img, dtype=np.float32)
    if not np.isfinite(img).all():
        raise ValueError("non-finite values in slice")
    p = float(np.percentile(img, 99.5))
    if p <= 0:
        return None
    brain = img > 0.05 * p
    if brain.sum() < 0.01 * img.size:
        return None
    tm = np.asarray(tumor) > 0
    if not tm.any():
        return None
    ys, xs = np.nonzero(tm)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    my, mx = int(round(margin * (y1 - y0))), int(round(margin * (x1 - x0)))
    y0, x0 = max(y0 - my, 0), max(x0 - mx, 0)
    y1, x1 = min(y1 + my, img.shape[0]), min(x1 + mx, img.shape[1])
    crop, bm = img[y0:y1, x0:x1], brain[y0:y1, x0:x1].astype(np.uint8)
    tc = tm[y0:y1, x0:x1].astype(np.uint8)
    h, w = crop.shape
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2

    def pad(a):
        out = np.zeros((s, s), a.dtype)
        out[top:top + h, left:left + w] = a
        return out

    raw = cv2.resize(pad(crop), (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    bm = cv2.resize(pad(bm), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
    tc = cv2.resize(pad(tc), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
    if bm.sum() == 0:
        return None
    return {"raw": raw, "brain": bm, "tumor": tc}


# ---------------------------------------------------------------- A13: robust brightness
def scale(raw, brain, gamma=1.0):
    """Subtract median of brain pixels, divide by their IQR, clip to [-3, 6], set outside brain to -3.
    gamma != 1 is the training gamma augmentation, applied before this scaling."""
    b = brain.astype(bool)
    r = raw.astype(np.float32)
    if gamma != 1.0:
        hi = float(np.percentile(r[b], 99.5))
        if hi > 0:
            r = np.where(b, np.power(np.clip(r / hi, 0, None), gamma) * hi, r)
    v = r[b]
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    iqr = float(q3 - q1)
    if iqr < 1e-6:
        iqr = max(float(v.std()), 1e-6)
    x = np.clip((r - med) / iqr, LO, HI)
    x[~b] = BG
    return x.astype(np.float32)


# ---------------------------------------------------------------- A17 + A13: training augmentation
def augment(x, brain, rng):
    """Random turn by 0/90/180/270 and random flip (A17), rotation +-10 deg, translation +-5%,
    then brightness shift +-0.2 and scale +-10% (A13). Training only."""
    k, flip = int(rng.integers(4)), bool(rng.integers(2))
    x, b = np.rot90(x, k), np.rot90(brain, k)
    if flip:
        x, b = x[:, ::-1], b[:, ::-1]
    ang = rng.uniform(-10, 10)
    tx, ty = rng.uniform(-0.05, 0.05, 2) * SIZE
    M = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), ang, 1.0)
    M[:, 2] += [tx, ty]
    x = cv2.warpAffine(np.ascontiguousarray(x), M, (SIZE, SIZE), flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=BG)
    b = cv2.warpAffine(np.ascontiguousarray(b), M, (SIZE, SIZE), flags=cv2.INTER_NEAREST,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    s, sh = rng.uniform(0.9, 1.1), rng.uniform(-0.2, 0.2)
    x = np.where(b.astype(bool), x * s + sh, BG).astype(np.float32)
    return x, b


def train_item(raw, brain, rng):
    """One augmented training image, 2D float32."""
    g = float(rng.uniform(0.8, 1.25))
    x, _ = augment(scale(raw, brain, g), brain, rng)
    return x


def eval_item(raw, brain):
    """One evaluation image, 2D float32 (no augmentation)."""
    return scale(raw, brain)


def to_input(x):
    """Copy grayscale to three channels: (3, 224, 224)."""
    return np.repeat(x[None], 3, axis=0)


# ---------------------------------------------------------------- data access
@functools.lru_cache(maxsize=16)
def _npz(path):
    return np.load(path)


@functools.lru_cache(maxsize=1)
def _fig_paths():
    return {os.path.basename(p): p for p in glob.glob(f"{R}/figshare-cheng-raw/**/*.mat", recursive=True)}


def get_figshare(file):
    """Figshare slice exactly as stored (HDF5 read). Returns image float32 and tumor mask bool."""
    with h5py.File(_fig_paths()[file], "r") as f:
        g = f["cjdata"]
        return g["image"][()].astype(np.float32), g["tumorMask"][()] > 0


def get_raw(r, roi=False):
    """Raw slice and tumor mask for one external manifest row. roi=True gives the skull-stripped Gazi slice."""
    c = r["cohort"]
    if c == "Gazi":
        z = _npz(f"{R}/gazi-t1ce-prepared/gazi/{r['file']}")
        img, tum = z["t1"][int(r["j"])], np.isin(z["seg"][int(r["j"])], (8, 9, 11, 21))  # A1 tumor labels
        if roi:
            img = _npz(f"{R}/gazi-roi-slices/gazi_roi/{r['file']}")["t1"][int(r["j"])]
    elif c == "UCL":
        z = _npz(f"{R}/ucl-pituitary-slices/ucl/{r['file']}")
        img, tum = z["t1"][int(r["j"])], z["mask"][:, :, int(r["z"])] > 0
    elif c == "BraTS":
        d = "brats-setting2-fix" if str(r["file"]).startswith("b2fix") else (
            "brats-prepared" if int(r["setting"]) == 1 else "brats-setting2")
        z = _npz(f"{R}/{d}/{r['file']}")
        p = r["patient"]
        img, seg = z[f"{p}__t1"][int(r["j"])], z[f"{p}__seg"][int(r["j"])]
        tum = (seg == 1) | (seg == 3)
    else:
        raise ValueError(c)
    return img.astype(np.float32), tum


def external_rows():
    return pd.read_csv(f"{R}/external-manifest/external_manifest.csv")


# ---------------------------------------------------------------- partitions
def load_partitions():
    return (pd.read_csv(f"{R}/figshare-partitions/patient_partitions.csv"),
            pd.read_csv(f"{R}/figshare-partitions/slice_manifest.csv"))


def check_partitions(pp, sm):
    """Asserts that no patient is in two roles and slice roles agree with patient roles."""
    cols = [f"f{i}" for i in range(5)] + ["deploy"]
    assert pp.patient.is_unique
    for c in cols:
        assert pp.groupby("patient")[c].nunique().max() == 1
        m = sm.merge(pp[["patient", c]], on="patient", suffixes=("", "_p"))
        assert len(m) == len(sm) and (m[c] == m[c + "_p"]).all(), f"slice roles differ from patient roles in {c}"
    assert ((pp[[f"f{i}" for i in range(5)]] == "test").sum(axis=1) == 1).all(), "each patient must be test once"
    assert set(pp.deploy.unique()) <= {"fit", "val", "cal"}
    return True


def role_counts(pp):
    rows = []
    for c in [f"f{i}" for i in range(5)] + ["deploy"]:
        vc = pp[c].value_counts().to_dict()
        rows.append({"split": c, **{k: int(vc.get(k, 0)) for k in ["fit", "val", "cal", "test"]}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- A12 cut points
def tumor_share_cutpoints(sm_fit):
    """33rd and 67th percentiles of the tumor share of the processed frame, deployment-fit Figshare slices."""
    shares = []
    clk = Clock(len(sm_fit), "A12 cut points")
    for i, f in enumerate(sm_fit.file):
        img, tum = get_figshare(f)
        s = stage1(img, tum)
        if s is not None:
            shares.append(float(s["tumor"].mean()))
        clk.tick(i)
    shares = np.array(shares)
    return [float(np.percentile(shares, 33)), float(np.percentile(shares, 67))], len(shares)


# ---------------------------------------------------------------- self test
def selftest(expect=(233, 3064), n_check=30, out="/kaggle/working"):
    t0, fails = time.time(), []

    def ok(cond, msg):
        print(("PASS " if cond else "FAIL ") + msg, flush=True)
        if not cond:
            fails.append(msg)

    pp, sm = load_partitions()
    ok((len(pp), len(sm)) == tuple(expect), f"patients/slices {len(pp)}/{len(sm)} expected {expect}")
    try:
        ok(check_partitions(pp, sm), "partition assertions (no patient in two roles)")
    except AssertionError as e:
        ok(False, f"partition assertion: {e}")
    print(role_counts(pp).to_string(index=False))

    fit = sm[sm.deploy == "fit"]
    cuts, n = tumor_share_cutpoints(fit)
    ok(n == len(fit), f"A12: {n} of {len(fit)} deployment-fit slices processed (none skipped)")
    ok(cuts[0] < cuts[1], f"A12 cut points small/medium/large = {cuts}")

    ext = external_rows()
    for setting in (1, 2):
        for c in ("Gazi", "BraTS", "UCL"):
            g = ext[(ext.setting == setting) & (ext.cohort == c)]
            smp = g.sample(min(n_check, len(g)), random_state=0)
            bad_px = skipped = 0
            frac = []
            for _, r in smp.iterrows():
                img, tum = get_raw(r)
                if int(tum.sum()) != int(r.tumor_px):
                    bad_px += 1
                s = stage1(img, tum)
                if s is None:
                    skipped += 1
                    continue
                x = scale(s["raw"], s["brain"])
                if not (np.isfinite(x).all() and x.min() >= LO and x.max() <= HI):
                    bad_px += 1000
                frac.append(float(s["brain"].mean()))
            ok(bad_px == 0, f"setting {setting} {c}: tumor pixels match manifest and values in range "
                           f"(skipped by 1% rule: {skipped}; mean brain share {np.mean(frac):.2f})")
    g = ext[(ext.setting == 1) & (ext.cohort == "Gazi")].iloc[0]
    ok(get_raw(g, roi=True)[0].shape == get_raw(g)[0].shape, "Gazi skull-stripped slice has the same shape")

    r0 = ext[(ext.setting == 1) & (ext.cohort == "UCL")].iloc[0]
    img, tum = get_raw(r0)
    s = stage1(img, tum)
    rng1, rng2 = np.random.default_rng(1), np.random.default_rng(1)
    a, b = train_item(s["raw"], s["brain"], rng1), train_item(s["raw"], s["brain"], rng2)
    ok(np.array_equal(a, b), "augmentation is reproducible with the same seed")
    ok(a.shape == (SIZE, SIZE) and np.isfinite(a).all(), "augmented image shape and values")
    ok(to_input(a).shape == (3, SIZE, SIZE), "three-channel input")
    combos = set()
    for i in range(200):
        g = np.random.default_rng(i)
        combos.add((int(g.integers(4)), bool(g.integers(2))))
    ok(len(combos) == 8, f"A17: all 8 orientations occur in 200 random draws ({len(combos)})")

    res = {"A12_cutpoints_small_medium_large": cuts, "n_fit_slices": n, "failures": fails,
           "minutes": round((time.time() - t0) / 60, 1)}
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(f"{out}/shared_selftest.json", "w"), indent=1)
    print("\nSELFTEST", "PASSED" if not fails else f"FAILED ({len(fails)})", "| minutes", res["minutes"])
    return res
