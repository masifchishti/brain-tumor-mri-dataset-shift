"""Training library, version 9 (version 8 plus: oracle-ROI cache and batch B7, deployment batch B8, EfficientNet-B0 rerun B6r
with full-precision evaluation, a stop on any non-finite loss, numeric_check and selftest_v9). Training of existing
ConvNeXt-Tiny, ResNet-50 and Swin-Tiny runs is unchanged.
Original header: Training library (Step 12). One run = one model on one split. Resumable, never retrains a finished run.
Uses shared.py for all image preparation. No external data is read here."""
import os, sys, time, json, shutil, hashlib, platform
import numpy as np, pandas as pd
import torch, torch.nn.functional as F, timm
import shared
from shared import Clock, SIZE

DEV = "cuda" if torch.cuda.is_available() else "cpu"
ARCH = {"convnext_tiny": "convnext_tiny", "resnet50": "resnet50",
        "swin_tiny": "swin_tiny_patch4_window7_224", "efficientnet_b0": "efficientnet_b0",
        "convnext_tiny_roi": "convnext_tiny",          # oracle-ROI ablation: same network, tumor-box input (update 2, item a)
        "efficientnet_b0_fp32": "efficientnet_b0"}     # rerun of B6 with full-precision evaluation (technical-failure remedy)
FP32_EVAL = {"efficientnet_b0_fp32"}  # validation and training-accuracy passes in full precision
ROLE_ORDER = ["fit", "val"]
MONITOR = "R2"  # saved epoch rule. Set to R2 by decide() on the pilot (R1 failed the underfitting rule in fold f0). Fixed for all 35 runs.
KEYS = {"R1": lambda vl, va: (vl,),                 # validation loss
        "R2": lambda vl, va: (-va, vl)}             # validation patient accuracy first, ties by validation loss


class SimulatedCrash(Exception):
    pass


# ------------------------------------------------------------------ data
def build_cache(sm, path):
    """A10 images for every Figshare slice, in slice_manifest row order. Built once, then reused."""
    if os.path.exists(path):
        z = np.load(path)
        raw, br = z["raw"], z["brain"]
        assert len(raw) == len(sm), "cache does not match the manifest"
        return raw, br
    raw = np.zeros((len(sm), SIZE, SIZE), np.float32)
    br = np.zeros((len(sm), SIZE, SIZE), np.uint8)
    clk = Clock(len(sm), "cache")
    for i, f in enumerate(sm.file):
        img, tum = shared.get_figshare(f)
        s = shared.stage1(img, tum)
        assert s is not None, f"slice skipped by the 1% rule: {f}"
        raw[i], br[i] = s["raw"], s["brain"]
        clk.tick(i)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, raw=raw, brain=br)
    return raw, br


def build_cache_roi(sm, path):
    """Oracle-ROI images (shared.stage1_roi) for every Figshare slice, in slice_manifest row order."""
    if os.path.exists(path):
        z = np.load(path)
        raw, br = z["raw"], z["brain"]
        assert len(raw) == len(sm), "ROI cache does not match the manifest"
        return raw, br
    raw = np.zeros((len(sm), SIZE, SIZE), np.float32)
    br = np.zeros((len(sm), SIZE, SIZE), np.uint8)
    clk = Clock(len(sm), "ROI cache")
    for i, f in enumerate(sm.file):
        img, tum = shared.get_figshare(f)
        s = shared.stage1_roi(img, tum)
        assert s is not None, f"slice skipped in the ROI crop: {f}"
        raw[i], br[i] = s["raw"], s["brain"]
        clk.tick(i)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, raw=raw, brain=br)
    return raw, br


class SliceDS(torch.utils.data.Dataset):
    """Augmentation is seeded by (seed, epoch, slice), so a resumed run sees the same images."""
    def __init__(self, raw, br, y, w, rows, train, seed):
        self.raw, self.br, self.y, self.w = raw, br, y, w
        self.rows, self.train, self.seed, self.epoch = np.asarray(rows), train, seed, 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        i = int(self.rows[k])
        if self.train:
            x = shared.train_item(self.raw[i], self.br[i], np.random.default_rng([self.seed, self.epoch, i]))
        else:
            x = shared.eval_item(self.raw[i], self.br[i])
        return torch.from_numpy(shared.to_input(x)), int(self.y[i]), float(self.w[i])


def patient_weights(sm, rows):
    """Patient-balanced weights: each slice weighs 1 / (slices of its patient in this split),
    scaled so that the mean weight over the split is 1. Every patient counts equally."""
    s = sm.iloc[rows]
    n = s.groupby("patient").patient.transform("count").to_numpy(float)
    w = 1.0 / n
    return w * len(w) / w.sum()


def split_rows(pp, sm, split):
    pp = pp.set_index("patient")
    role = sm.patient.map(pp[split])
    out = {r: np.flatnonzero(role.to_numpy() == r) for r in ROLE_ORDER}
    pf, pv = set(sm.patient.iloc[out["fit"]]), set(sm.patient.iloc[out["val"]])
    assert not (pf & pv), "leakage: a patient is in both fit and val"
    return out


def make_sets(pp, sm, raw, br, split, seed, shuffle_seed=None):
    rows = split_rows(pp, sm, split)
    lab = sm.label
    if shuffle_seed is not None:  # control run: patient labels randomly reassigned among patients
        pt = sm.groupby("patient").label.first()
        lab = sm.patient.map(dict(zip(pt.index, pt.sample(frac=1, random_state=shuffle_seed).to_numpy())))
    y = (lab.to_numpy() - 1).astype(np.int64)  # 1,2,3 -> 0,1,2
    w = np.zeros(len(sm))
    for r in ROLE_ORDER:
        w[rows[r]] = patient_weights(sm, rows[r])
    return {
        "train": SliceDS(raw, br, y, w, rows["fit"], True, seed),
        "fit_eval": SliceDS(raw, br, y, w, rows["fit"], False, seed),
        "val": SliceDS(raw, br, y, w, rows["val"], False, seed),
    }, y, w, rows


# ------------------------------------------------------------------ model and metrics
def build_model(arch, pretrained=True):
    return timm.create_model(ARCH[arch], pretrained=pretrained, num_classes=3).to(DEV)


@torch.no_grad()
def predict_logits(model, ds, bs=64, workers=2, fp32=False):
    model.eval()
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers)
    out = []
    for x, _, _ in dl:
        with torch.autocast(DEV, enabled=DEV == "cuda" and not fp32):
            o = model(x.to(DEV, non_blocking=True))
        out.append(o.float().cpu())
    return torch.cat(out)


def metrics(logits, ds, sm):
    rows = ds.rows
    y = torch.from_numpy(ds.y[rows])
    w = torch.from_numpy(ds.w[rows]).float()
    loss = float((F.cross_entropy(logits, y, reduction="none") * w).sum() / w.sum())
    p = F.softmax(logits, 1).numpy()
    df = pd.DataFrame(p, columns=["a", "b", "c"])
    df["patient"], df["y"] = sm.patient.iloc[rows].to_numpy(), ds.y[rows]
    g = df.groupby("patient")[["a", "b", "c"]].mean()
    yy = df.groupby("patient").y.first()
    acc = float((g.to_numpy().argmax(1) == yy.loc[g.index].to_numpy()).mean())
    return loss, acc


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ------------------------------------------------------------------ one run
def train_run(arch, split, seed, out, pp, sm, raw, br, max_epochs=50, patience=10, workers=2,
              pretrained=True, stop_after_epochs=None, shuffle_seed=None, log_train_acc=False):
    """Trains one model. Safe to call again after a crash: it resumes. A finished run is never repeated."""
    os.makedirs(out, exist_ok=True)
    ev32 = arch in FP32_EVAL
    res_path, ck_path, best_path = f"{out}/result.json", f"{out}/resume.pt", f"{out}/best.pt"
    if os.path.exists(res_path):
        print(f"[{arch} {split} seed {seed}] already finished, not retrained")
        return json.load(open(res_path))

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(seed)
    sets, y, w, rows = make_sets(pp, sm, raw, br, split, seed, shuffle_seed)
    model = build_model(arch, pretrained)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    st = dict(epoch=0, best_loss=float("inf"), best_epoch=-1, bad=0, hist=[], secs=0.0,
              train_acc_best=None, val_acc_best=None, best_key=None, monitor=MONITOR)
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=DEV, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"]); st = ck["st"]
        print(f"[{arch} {split} seed {seed}] resumed at epoch {st['epoch'] + 1} of {max_epochs}", flush=True)

    while st["epoch"] < max_epochs and st["bad"] < patience:
        e, t0 = st["epoch"], time.time()
        ds = sets["train"]; ds.epoch = e
        g = torch.Generator(); g.manual_seed(seed * 1000 + e)
        dl = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=True, generator=g, num_workers=workers,
                                         drop_last=False, pin_memory=DEV == "cuda")
        model.train()
        clk, tot = Clock(len(dl), f"  epoch {e + 1}/{max_epochs} step", every=120), 0.0
        for b, (x, yb, wb) in enumerate(dl):
            x, yb, wb = x.to(DEV, non_blocking=True), yb.to(DEV), wb.to(DEV).float()
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                o = model(x)
            loss = (F.cross_entropy(o.float(), yb, reduction="none") * wb).sum() / wb.sum()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += float(loss.detach()) * len(yb); clk.tick(b)
        sched.step()
        vl, va = metrics(predict_logits(model, sets["val"], workers=workers, fp32=ev32), sets["val"], sm)
        if not (np.isfinite(vl) and np.isfinite(tot)):  # registered technical failure: the batch stops, the cause is fixed, the run is repeated
            raise FloatingPointError(f"non-finite loss in {arch} {split} seed {seed} epoch {e + 1}: train {tot / len(ds)}, validation {vl}")
        key = KEYS[st["monitor"]](vl, va)
        if st["best_key"] is None or key < st["best_key"]:
            st.update(best_loss=vl, best_epoch=e, bad=0, val_acc_best=va, best_key=key)
            _atomic_save(model.state_dict(), best_path)
            _, st["train_acc_best"] = metrics(predict_logits(model, sets["fit_eval"], workers=workers, fp32=ev32),
                                              sets["fit_eval"], sm)
        else:
            st["bad"] += 1
        h = dict(epoch=e + 1, train_loss=tot / len(ds), val_loss=vl, val_patient_acc=va)
        if log_train_acc:  # diagnostic only: training patient accuracy at every epoch (no augmentation)
            h["train_patient_acc"] = metrics(predict_logits(model, sets["fit_eval"], workers=workers, fp32=ev32), sets["fit_eval"], sm)[1]
        st["hist"].append(h)
        st["epoch"] = e + 1
        st["secs"] += time.time() - t0
        _atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                          scaler=scaler.state_dict(), st=st), ck_path)
        per = st["secs"] / st["epoch"]
        print(f"[{arch} {split} seed {seed}] epoch {st['epoch']}/{max_epochs} | train {tot / len(ds):.4f} "
              f"val {vl:.4f} val patient acc {va:.3f} | best epoch {st['best_epoch'] + 1} | "
              f"used {st['secs'] / 60:.1f} min | left at most {per * (max_epochs - st['epoch']) / 60:.1f} min "
              f"(early stop can shorten)", flush=True)
        if stop_after_epochs and st["epoch"] == stop_after_epochs and st["epoch"] < max_epochs:
            raise SimulatedCrash(f"simulated crash after epoch {st['epoch']}")

    _atomic_save(model.state_dict(), f"{out}/last.pt")
    ta, va = st["train_acc_best"], st["val_acc_best"]
    result = dict(arch=arch, split=split, seed=seed, epochs_run=st["epoch"], best_epoch=st["best_epoch"] + 1,
                  best_val_loss=st["best_loss"], train_patient_acc_at_best=ta, val_patient_acc_at_best=va,
                  flag_underfit=bool(ta < 0.95), flag_overfit=bool(ta - va > 0.10), minutes=st["secs"] / 60, monitor=st["monitor"],
                  pretrained=bool(pretrained), shuffle_seed=shuffle_seed, eval_precision="full" if ev32 else "half",
                  fit_patients=sorted(set(sm.patient.iloc[rows["fit"]].tolist())),
                  val_patients=sorted(set(sm.patient.iloc[rows["val"]].tolist())),
                  code_sha256=dict(shared=_sha(shared.__file__), trainlib=_sha(__file__)),
                  versions=dict(torch=torch.__version__, timm=timm.__version__, python=platform.python_version()),
                  history=st["hist"])
    json.dump(result, open(res_path, "w"), indent=1)
    os.remove(ck_path)
    return result


# ------------------------------------------------------------------ Step 12
def step12(work="/kaggle/working/step12", cache="/kaggle/working/figshare_cache.npz", fold=0, seed=42,
           test_epochs=3):
    """Checks: environment, pretrained weights, speed, storage, crash and resume. Trains nothing that is kept."""
    t0, fails = time.time(), []

    def ok(c, m):
        print(("PASS " if c else "FAIL ") + m, flush=True)
        if not c:
            fails.append(m)

    shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
    pp, sm = shared.load_partitions()
    shared.check_partitions(pp, sm)
    split = f"f{fold}"
    ok(True, f"torch {torch.__version__}, timm {timm.__version__}, device {DEV}"
             + (f" ({torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB)" if DEV == "cuda" else ""))
    print(f"CPU cores {os.cpu_count()}")

    # pretrained weights
    for a in ARCH:
        try:
            build_model(a, True); ok(True, f"pretrained weights load: {a}")
        except Exception as ex:
            ok(False, f"pretrained weights {a}: {type(ex).__name__} (turn Internet on in notebook settings)")

    raw, br = build_cache(sm, cache)
    ok(True, f"image cache ready: {len(raw)} slices, {os.path.getsize(cache) / 2**20:.0f} MB")
    sets, y, w, rows = make_sets(pp, sm, raw, br, split, seed)
    nfit, nval = len(rows["fit"]), len(rows["val"])
    ok(nfit > 0 and nval > 0, f"{split}: {nfit} fit slices, {nval} validation slices, no patient in both")

    # speed and memory on the real loader
    est_total = 0.0
    sizes = {}
    for a in ARCH:
        m = build_model(a, False)
        sizes[a] = sum(p.numel() for p in m.parameters()) * 4 / 2**20
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        dl = torch.utils.data.DataLoader(sets["train"], batch_size=16, shuffle=True, num_workers=2)
        m.train(); n = 0; ts = None; warm = min(3, max(len(dl) - 2, 0))
        if DEV == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for x, yb, _ in dl:
            if n == warm:
                if DEV == "cuda": torch.cuda.synchronize()
                ts = time.time()
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                o = m(x.to(DEV))
            loss = F.cross_entropy(o.float(), yb.to(DEV))
            opt.zero_grad(); loss.backward(); opt.step(); n += 1
            if n >= warm + 12:
                break
        if DEV == "cuda": torch.cuda.synchronize()
        sps = (time.time() - ts) / max(n - warm, 1)
        ep = sps * (nfit / 16) + 0.15 * sps * (nfit / 16)  # plus validation pass
        runs = {"convnext_tiny": 15 + 5 + 1, "resnet50": 5, "swin_tiny": 5, "efficientnet_b0": 5}[a]  # oracle-ROI and deployment counted with ConvNeXt
        est_total += runs * 50 * ep / 3600
        mem = f", peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if DEV == "cuda" else ""
        ok(True, f"speed {a}: {sps:.2f} s/step, about {ep / 60:.1f} min/epoch{mem}")
        del m, opt
    print(f"Upper bound for all runs at 50 epochs each: {est_total:.1f} hours (early stopping will shorten it)")

    # storage
    pc = {"convnext_tiny": 21, "resnet50": 5, "swin_tiny": 5, "efficientnet_b0": 5}
    need = sum(pc[a] * sizes[a] * 2 for a in ARCH) / 1024  # best + last weights per run, in GB
    free = shutil.disk_usage(os.path.dirname(work)).free / 2**30
    ok(free > need + 3, f"storage: need about {need:.1f} GB for best+last weights of all runs, {free:.1f} GB free")

    # crash and resume
    kw = dict(arch="convnext_tiny", split=split, seed=seed, pp=pp, sm=sm, raw=raw, br=br,
              max_epochs=test_epochs, patience=10, pretrained=False)
    A = train_run(out=f"{work}/A", **kw)
    try:
        train_run(out=f"{work}/B", stop_after_epochs=2, **kw)
        ok(False, "simulated crash did not fire")
    except SimulatedCrash as ex:
        ok(os.path.exists(f"{work}/B/resume.pt"), f"crash simulated ({ex}); resume file exists")
    B = train_run(out=f"{work}/B", **kw)
    la, lb = [h["val_loss"] for h in A["history"]], [h["val_loss"] for h in B["history"]]
    ok(len(lb) == test_epochs, f"resumed run finished all {test_epochs} epochs without repeating one")
    d = max(abs(a - b) for a, b in zip(la, lb))
    ok(d < 0.05, f"resumed run matches the uninterrupted run: largest validation-loss difference {d:.4f}")
    ok(not os.path.exists(f"{work}/B/resume.pt") and os.path.exists(f"{work}/B/best.pt")
       and os.path.exists(f"{work}/B/last.pt"), "after finishing: resume file removed, best and last weights kept")
    before = os.path.getmtime(f"{work}/B/result.json")
    train_run(out=f"{work}/B", **kw)
    ok(os.path.getmtime(f"{work}/B/result.json") == before, "calling a finished run again does not retrain it")

    shutil.rmtree(work, ignore_errors=True)  # test runs are discarded and never reused
    print(f"\nSTEP 12 {'PASSED' if not fails else 'FAILED (' + str(len(fails)) + ')'} | minutes {(time.time() - t0) / 60:.1f}")
    return fails


# ------------------------------------------------------------------ Step 13
def step13(work="/kaggle/working/step13", cache="/kaggle/working/figshare_cache.npz", fold=0, seed=42, epochs=10):
    """Shuffled-label control (a registered stop rule). Uses Figshare fit and validation patients only.
    Patient labels are randomly reassigned. A model that learns nothing real must stay at chance on validation patients."""
    from scipy.stats import binom
    t0 = time.time()
    shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
    pp, sm = shared.load_partitions(); shared.check_partitions(pp, sm)
    raw, br = build_cache(sm, cache)
    split = f"f{fold}"
    R = train_run("convnext_tiny", split, seed, f"{work}/shuffled", pp, sm, raw, br, max_epochs=epochs,
                  patience=epochs, pretrained=True, shuffle_seed=0)
    sets, y, w, rows = make_sets(pp, sm, raw, br, split, seed, shuffle_seed=0)
    vp = sm.iloc[rows["val"]].groupby("patient").label.first().index
    lab = pd.Series(y[rows["val"]], index=sm.patient.iloc[rows["val"]].to_numpy()).groupby(level=0).first()
    n, p0 = len(lab), float(lab.value_counts(normalize=True).max())
    bound = binom.ppf(0.975, n, p0) / n
    m = torch.load(f"{work}/shuffled/last.pt", map_location=DEV)
    model = build_model("convnext_tiny", False); model.load_state_dict(m)
    _, va = metrics(predict_logits(model, sets["val"]), sets["val"], sm)
    _, ta = metrics(predict_logits(model, sets["fit_eval"]), sets["fit_eval"], sm)
    print(f"validation patients {n}; always-guess-the-largest-class accuracy {p0:.3f}; 95% upper bound for chance {bound:.3f}")
    print(f"last epoch: train patient accuracy {ta:.3f} (the model may memorize), validation patient accuracy {va:.3f}")
    passed = va <= bound
    print(("PASS" if passed else "FAIL") + " shuffled-label control: validation accuracy " + ("is at chance" if passed else "is ABOVE chance, stop all training and tell me"))
    shutil.rmtree(work, ignore_errors=True)
    print(f"\nSTEP 13 {'PASSED' if passed else 'FAILED'} | minutes {(time.time() - t0) / 60:.1f}")
    return passed


# ------------------------------------------------------------------ Step 14: batches of real runs
class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, x):
        for f in self.streams:
            f.write(x)

    def flush(self):
        for f in self.streams:
            f.flush()


def summary(out_root="/kaggle/working/runs"):
    """One table of every finished run (restored ones included) and one file with every training curve."""
    rows, curves = [], []
    for d in sorted(os.listdir(out_root)):
        p = f"{out_root}/{d}/result.json"
        if not os.path.exists(p):
            continue
        r = json.load(open(p))
        rows.append({k: r[k] for k in ["arch", "split", "seed", "epochs_run", "best_epoch", "train_patient_acc_at_best",
                                       "val_patient_acc_at_best", "best_val_loss", "flag_underfit", "flag_overfit", "minutes"]})
        curves += [{"arch": r["arch"], "split": r["split"], "seed": r["seed"], **h} for h in r["history"]]
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\nALL FINISHED RUNS:", len(df))
    print(df.round(3).to_string(index=False))
    df.to_csv(f"{os.path.dirname(out_root)}/training_summary.csv", index=False)
    pd.DataFrame(curves).to_csv(f"{os.path.dirname(out_root)}/training_curves.csv", index=False)
    return df

BATCHES = {
    "B1": [("convnext_tiny", f"f{f}", 42) for f in range(5)],
    "B2": [("convnext_tiny", f"f{f}", 123) for f in range(5)],
    "B3": [("convnext_tiny", f"f{f}", 2026) for f in range(5)],
    "B4": [("resnet50", f"f{f}", 42) for f in range(5)],
    "B5": [("swin_tiny", f"f{f}", 42) for f in range(5)],
    "B6": [("efficientnet_b0", f"f{f}", 42) for f in range(5)],
    "B6r": [("efficientnet_b0_fp32", f"f{f}", 42) for f in range(5)],   # rerun of B6 after the non-finite validation loss
    "B7": [("convnext_tiny_roi", f"f{f}", 42) for f in range(5)],        # oracle-ROI ablation
    "B8": [("convnext_tiny", "deploy", 42)],                             # deployment model (163 fit, 35 validation, 35 calibration)
    "B9": [("resnet50", f"f{f}", 123) for f in range(5)],                # supplementary, added after the ResNet-50 fold 2 flag was seen (not one of the 35 registered core runs)
}


def _restore_from_previous(out_root, input_root="/kaggle/input"):
    """Copies finished and half-finished runs from earlier notebook outputs (added as inputs) into the working folder."""
    import glob
    n = 0
    for d in glob.glob(f"{input_root}/**/runs/*_s*", recursive=True):
        if not os.path.isdir(d):
            continue
        dst = f"{out_root}/{os.path.basename(d)}"
        if os.path.exists(f"{dst}/result.json"):
            continue
        if os.path.exists(f"{d}/result.json") or (os.path.exists(f"{d}/resume.pt") and not os.path.exists(f"{dst}/resume.pt")):
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(d, dst)
            n += 1
    for f in glob.glob(f"{input_root}/**/runs/train_log_*.txt", recursive=True):
        if not os.path.exists(f"{out_root}/{os.path.basename(f)}"):
            shutil.copy(f, out_root)
    print(f"restored {n} run folder(s) from earlier outputs", flush=True)


def run_batch(name, out_root="/kaggle/working/runs", cache="/kaggle/working/figshare_cache.npz", workers=2,
              input_root="/kaggle/input", cache_roi="/kaggle/working/figshare_cache_roi.npz"):
    """Runs one batch. Finished runs are skipped, a half-finished run resumes. ConvNeXt-Tiny stops on the underfitting flag; other architectures keep flagged runs and report them."""
    os.makedirs(out_root, exist_ok=True)
    _restore_from_previous(out_root, input_root)
    logf, old = open(f"{out_root}/train_log_{name}.txt", "a"), sys.stdout
    logf.write(f"\n##### new session {time.strftime('%Y-%m-%d %H:%M:%S')} #####\n")
    sys.stdout = _Tee(old, logf)
    try:
        return _run_batch(name, out_root, cache, workers, input_root, cache_roi)
    finally:
        sys.stdout = old
        logf.close()


def _run_batch(name, out_root, cache, workers, input_root, cache_roi="/kaggle/working/figshare_cache_roi.npz"):
    t0 = time.time()
    pp, sm = shared.load_partitions(); shared.check_partitions(pp, sm)
    runs = BATCHES[name]
    use_roi = any(a.endswith("_roi") for a, _, _ in runs)
    raw, br = build_cache_roi(sm, cache_roi) if use_roi else build_cache(sm, cache)
    for k, (arch, split, seed) in enumerate(runs):
        print(f"\n=== {name}: run {k + 1}/{len(runs)}: {arch} {split} seed {seed} | batch time so far {(time.time() - t0) / 60:.1f} min ===", flush=True)
        try:
            r = train_run(arch, split, seed, f"{out_root}/{arch}_{split}_s{seed}", pp, sm, raw, br, workers=workers)
        except FloatingPointError as ex:
            print(f"STOPPED by the technical-failure rule: {ex}. Do not continue. Send me this output.")
            return False
        print(f"  done: best epoch {r['best_epoch']}, train patient acc {r['train_patient_acc_at_best']:.3f}, "
              f"val patient acc {r['val_patient_acc_at_best']:.3f}"
              f"{'  FLAG UNDERFIT' if r['flag_underfit'] else ''}"
              f"{'  FLAG OVERFIT (report with curves)' if r['flag_overfit'] else ''}", flush=True)
        if r["flag_underfit"] and arch == "convnext_tiny":
            print("STOPPED by the underfitting rule (primary pipeline). Do not continue. Send me this output.")
            return False
        if r["flag_underfit"]:
            print("  NOTE: flagged, kept and reported (secondary architecture, not piloted). The batch continues.", flush=True)
    print(f"\nBATCH {name} FINISHED | minutes {(time.time() - t0) / 60:.1f}")
    summary(out_root)
    return True


# ------------------------------------------------------------------ Pilot diagnostic (Figshare fit and validation patients only)
def simulate_rule(hist, key, patience=10):
    """Where would early stopping (patience 10) stop, and which epoch would it keep, under a given selection key?"""
    best, best_k, bad = None, None, 0
    for h in hist:
        k = key(h)
        if best_k is None or k < best_k:
            best, best_k, bad = h, k, 0
        else:
            bad += 1
        if bad >= patience:
            return best, h["epoch"]
    return best, hist[-1]["epoch"]


RULES = {
    "R1 validation loss (used in the first pilot)": lambda h: (h["val_loss"],),
    "R2 validation patient accuracy, ties by loss": lambda h: (-h["val_patient_acc"], h["val_loss"]),
}


def diag(folds=("f0", "f1", "f2"), seed=42, out_root="/kaggle/working/diag", cache="/kaggle/working/figshare_cache.npz"):
    """Pilot on Figshare fit and validation patients only: full 50 epochs, no early stopping, training accuracy logged every epoch.
    Then shows what each selection rule would have chosen. No external data. Results are a pilot and are not reused."""
    t0 = time.time()
    pp, sm = shared.load_partitions(); shared.check_partitions(pp, sm)
    raw, br = build_cache(sm, cache)
    allc = []
    for f in folds:
        r = train_run("convnext_tiny", f, seed, f"{out_root}/convnext_tiny_{f}_s{seed}", pp, sm, raw, br,
                      patience=50, log_train_acc=True)
        for h in r["history"]:
            allc.append({"split": f, **h})
    df = pd.DataFrame(allc)
    pd.set_option("display.width", 200)
    df.to_csv(f"{os.path.dirname(out_root)}/diag_curves.csv", index=False)
    print("\nCURVES (every 5th epoch)")
    print(df[df.epoch % 5 == 0].round(3).to_string(index=False))
    rows = []
    for f in folds:
        hist = [h for h in allc if h["split"] == f]
        for name, key in RULES.items():
            b, stop = simulate_rule(hist, key)
            rows.append({"split": f, "rule": name, "stops_at_epoch": stop, "kept_epoch": b["epoch"],
                         "train_patient_acc": b["train_patient_acc"], "val_patient_acc": b["val_patient_acc"],
                         "val_loss": b["val_loss"], "train_minus_val": b["train_patient_acc"] - b["val_patient_acc"],
                         "underfit_rule_met": b["train_patient_acc"] >= 0.95, "overfit_rule_met": b["train_patient_acc"] - b["val_patient_acc"] <= 0.10})
    res = pd.DataFrame(rows)
    print("\nWHAT EACH RULE WOULD HAVE KEPT (patience 10)")
    print(res.round(3).to_string(index=False))
    res.to_csv(f"{os.path.dirname(out_root)}/diag_rules.csv", index=False)
    print(f"\nDIAGNOSTIC FINISHED | minutes {(time.time() - t0) / 60:.1f}")
    return res


def decide(rules_csv="/kaggle/working/diag_rules.csv"):
    """Applies the decision rule that was fixed before the pilot output was read:
    keep R1 if it meets both registered rules (train accuracy >= 0.95, train minus validation <= 0.10) in every pilot fold;
    otherwise take R2 if it does; otherwise stop and report. Prints the verdict. Nothing else is used."""
    df = pd.read_csv(rules_csv)
    ok = {}
    for name, g in df.groupby("rule"):
        ok[name[:2]] = bool(g.underfit_rule_met.all() and g.overfit_rule_met.all())
    print("both registered rules met in every pilot fold:", ok)
    choice = "R1" if ok.get("R1") else ("R2" if ok.get("R2") else None)
    print("DECISION:", f"use {choice} for all 35 runs (set MONITOR = '{choice}')" if choice else "neither rule works, stop and report to the supervisor of the analysis (Claude), do not train")
    return choice


# ------------------------------------------------------------------ version 9: checks that train nothing
def selftest_v9():
    """Fast checks of everything new in version 9, before any training. Returns True if all pass."""
    t0, fails = time.time(), []

    def ok(c, m):
        print(("PASS " if c else "FAIL ") + m, flush=True)
        if not c:
            fails.append(m)

    pp, sm = shared.load_partitions(); shared.check_partitions(pp, sm)
    vc = pp.deploy.value_counts().to_dict()
    ok((vc.get("fit"), vc.get("val"), vc.get("cal")) == (163, 35, 35), f"deployment split fit/val/cal = {vc} (expected 163/35/35)")
    smp = sm.sample(40, random_state=0)
    shares, brain_share, bad = [], [], 0
    for f in smp.file:
        img, tum = shared.get_figshare(f)
        s = shared.stage1_roi(img, tum)
        if s is None or s["tumor"].sum() == 0:
            bad += 1
            continue
        x = shared.scale(s["raw"], s["brain"])
        if not (np.isfinite(x).all() and x.min() >= shared.LO and x.max() <= shared.HI):
            bad += 1000
        shares.append(float(s["tumor"].mean())); brain_share.append(float(s["brain"].mean()))
    ok(bad == 0, f"oracle-ROI crop on 40 slices: none skipped, tumor present, values in range")
    ok(0.02 < np.mean(shares) < 0.6, f"oracle-ROI crop: mean tumor share of the frame {np.mean(shares):.2f} (range {min(shares):.2f} to {max(shares):.2f}), mean brain share {np.mean(brain_share):.2f}")
    # the same slice through the standard path and the ROI path must give different frames
    img, tum = shared.get_figshare(smp.file.iloc[0])
    a, b = shared.stage1(img, tum), shared.stage1_roi(img, tum)
    ok(a["tumor"].mean() < b["tumor"].mean(), "oracle-ROI frame shows the tumor larger than the standard frame")
    for a_ in ARCH:
        m = build_model(a_, pretrained=False).eval()
        with torch.no_grad():
            o = m(torch.randn(2, 3, 224, 224, device=DEV))
        ok(tuple(o.shape) == (2, 3) and bool(torch.isfinite(o).all()), f"model builds and gives finite full-precision outputs: {a_}")
        del m
    ok(set(FP32_EVAL) == {"efficientnet_b0_fp32"}, "full-precision evaluation is on for the EfficientNet-B0 rerun only")
    ok(all(k in BATCHES for k in ("B6r", "B7", "B8")), "batches B6r, B7, B8 defined")
    print(f"\nSELFTEST V9 {'PASSED' if not fails else 'FAILED (' + str(len(fails)) + ')'} | minutes {(time.time() - t0) / 60:.1f}")
    return not fails


def numeric_check(runs_root="/kaggle/input", cache="/kaggle/working/figshare_cache.npz", out="/kaggle/working/numeric_check.csv", expect=30):
    """Evidence step, trains nothing: the 30 saved models are scored twice, in half precision (as in training) and in full
    precision, on their own validation and fit patients (Figshare only). Also the fit accuracy of the last-epoch weights.
    Returns False if a ConvNeXt-Tiny, ResNet-50 or Swin-Tiny model has non-finite weights or full-precision outputs."""
    import glob
    t0 = time.time()
    pp, sm = shared.load_partitions(); shared.check_partitions(pp, sm)
    raw, br = build_cache(sm, cache)
    runs = {}
    for d in glob.glob(f"{runs_root}/**/runs/*_s*", recursive=True):
        if os.path.exists(f"{d}/result.json") and os.path.exists(f"{d}/best.pt"):
            runs[os.path.basename(d)] = d
    print("runs found:", len(runs), f"(expected {expect})", flush=True)
    assert len(runs) == expect, "some runs are missing: add the output of 18_B4_B5_B6_secondary as an input"

    def pat_pred(lg, ds):
        df = pd.DataFrame(F.softmax(lg, 1).numpy(), columns=["a", "b", "c"])
        df["patient"] = sm.patient.iloc[ds.rows].to_numpy()
        return df.groupby("patient")[["a", "b", "c"]].mean().to_numpy().argmax(1)

    def both(model, ds):
        model.eval(); a, b = [], []
        dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=2)
        with torch.no_grad():
            for x, _, _ in dl:
                x = x.to(DEV)
                with torch.autocast(DEV, enabled=DEV == "cuda"):
                    a.append(model(x).float().cpu())
                b.append(model(x).float().cpu())
        return torch.cat(a), torch.cat(b)

    rows, t1 = [], time.time()
    for k, nm in enumerate(sorted(runs)):
        arch, split, s = nm.rsplit("_", 2); seed = int(s[1:])
        res = json.load(open(f"{runs[nm]}/result.json"))
        model = build_model(arch, pretrained=False)
        sd = torch.load(f"{runs[nm]}/best.pt", map_location=DEV)
        model.load_state_dict(sd)
        r = dict(arch=arch, split=split, seed=seed,
                 weights_finite=all(bool(torch.isfinite(v).all()) for v in sd.values() if v.is_floating_point()))
        sets, *_ = make_sets(pp, sm, raw, br, split, seed)
        for tag, key, logged in (("val", "val", res["val_patient_acc_at_best"]), ("fit", "fit_eval", res["train_patient_acc_at_best"])):
            ds = sets[key]; l16, l32 = both(model, ds)
            loss16, acc16 = metrics(l16, ds, sm); loss32, acc32 = metrics(l32, ds, sm)
            r.update({f"logged_acc_{tag}": logged, f"acc16_{tag}": acc16, f"acc32_{tag}": acc32,
                      f"loss16_{tag}": loss16, f"loss32_{tag}": loss32,
                      f"nonfinite16_{tag}": int((~torch.isfinite(l16)).any(1).sum()),
                      f"nonfinite32_{tag}": int((~torch.isfinite(l32)).any(1).sum()),
                      f"changed_{tag}": int((pat_pred(l16, ds) != pat_pred(l32, ds)).sum()),
                      f"maxlogit32_{tag}": float(l32.abs().max())})
        if os.path.exists(f"{runs[nm]}/last.pt"):  # last-epoch weights, fit patients, full precision (descriptive only)
            model.load_state_dict(torch.load(f"{runs[nm]}/last.pt", map_location=DEV))
            r["acc32_fit_last_epoch"] = metrics(both(model, sets["fit_eval"])[1], sets["fit_eval"], sm)[1]
        rows.append(r)
        el = (time.time() - t1) / 60
        print(f"numeric check {k + 1}/{len(runs)} {nm} | elapsed {el:.1f} min | left about {el / (k + 1) * (len(runs) - k - 1):.1f} min", flush=True)
    df = pd.DataFrame(rows); df.to_csv(out, index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    show = ["arch", "split", "seed", "weights_finite", "nonfinite16_val", "nonfinite32_val", "loss16_val", "loss32_val",
            "logged_acc_val", "acc16_val", "acc32_val", "changed_val", "logged_acc_fit", "acc16_fit", "acc32_fit",
            "acc32_fit_last_epoch", "nonfinite16_fit", "nonfinite32_fit", "changed_fit"]
    print("\n" + df[show].round(3).to_string(index=False))

    print("\nDECISION (rule fixed before this output was read)")
    core = df[df.arch.isin(["convnext_tiny", "resnet50", "swin_tiny"])]
    bad = core[(~core.weights_finite) | (core.nonfinite32_val > 0) | (core.nonfinite32_fit > 0)]
    if len(bad):
        print("STOP: non-finite weights or full-precision outputs in", sorted(set(bad.arch + "_" + bad.split)), "| send me this output.")
        return False
    eff = df[df.arch == "efficientnet_b0"]
    print("ConvNeXt-Tiny, ResNet-50 and Swin-Tiny: weights and full-precision outputs finite in all 25 runs.")
    print("EfficientNet-B0 (original B6): weights finite", int(eff.weights_finite.sum()), "of 5 | runs with non-finite half-precision outputs",
          int(((eff.nonfinite16_val > 0) | (eff.nonfinite16_fit > 0)).sum()), "| runs with non-finite full-precision outputs",
          int(((eff.nonfinite32_val > 0) | (eff.nonfinite32_fit > 0)).sum()))
    print("EfficientNet-B0 is rerun in full precision (B6r), the registered remedy for a non-finite loss. The original B6 stays in the tables as a documented failed attempt.")
    rep_ = ((df.acc16_val - df.logged_acc_val).abs() > 1e-6) | ((df.acc16_fit - df.logged_acc_fit).abs() > 1e-6)
    print("runs where the saved weights do not reproduce the logged accuracies:", int(rep_.sum()))
    fl = (df.logged_acc_fit < 0.95) != (df.acc32_fit < 0.95)
    print("runs where the underfitting flag changes in full precision:", int(fl.sum()), list(df[fl].arch + "_" + df[fl].split))
    print("patients whose predicted class differs, half vs full precision (validation, fit):", int(df.changed_val.sum()), int(df.changed_fit.sum()))
    print(f"numeric check minutes {(time.time() - t0) / 60:.1f}")
    return True


def selftest_v10():
    """Version 10 only adds batch B9 (ResNet-50, seed 123, five folds). Runs the version 9 checks and then checks B9."""
    ok9 = selftest_v9()
    b = BATCHES.get("B9", [])
    ok = b == [("resnet50", f"f{f}", 123) for f in range(5)] and "resnet50" not in FP32_EVAL
    print(("PASS " if ok else "FAIL ") + "batch B9 = ResNet-50, seed 123, folds f0 to f4, half-precision evaluation as in B4", flush=True)
    print(f"SELFTEST V10 {'PASSED' if (ok9 and ok) else 'FAILED'}")
    return bool(ok9 and ok)
