"""lock.py version 1. The lock step: it freezes every model, script and threshold BEFORE any external image is scored.
Uses Figshare validation and calibration patients only. No external data is opened here. Writes /kaggle/working/lock/."""
import os, sys, glob, json, math, time, hashlib, platform
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
import shared, trainlib as TL

WGRID = [0.0, 0.25, 0.5, 0.75, 1.0]            # registered (A8)
ALPHAS = [0.10, 0.05]                           # registered (A9)
ACCEPT = [0.70, 0.80, 0.90, 0.95]               # 0.80 registered primary, 0.90 read as the r = 0.90 operating point, others for sensitivity
SEEDS = [42, 123, 2026]
CORE = ([("convnext_tiny", f"f{f}", s) for f in range(5) for s in SEEDS]
        + [(a, f"f{f}", 42) for a in ("resnet50", "swin_tiny", "efficientnet_b0_fp32", "convnext_tiny_roi") for f in range(5)])
SUPP = [("resnet50", f"f{f}", 123) for f in range(5)] + [("efficientnet_b0", f"f{f}", 42) for f in range(5)]  # added after a flag; original failed attempt
DEPLOY = ("convnext_tiny", "deploy", 42)
LOG3 = math.log(3)

INTERPRETATIONS = [
    "Patient-weighted NLL: slice cross-entropy with patient-balanced weights (each patient counts equally), as in training.",
    "Temperature: one scalar per model, searched over log T in [-3, 5] (T from 0.05 to 148), fitted on that model's validation patients.",
    "The uncertainty score U uses temperature-scaled slice probabilities averaged per patient (p-bar), D as registered.",
    "AUGRC: discrete form, patients sorted by U (stable order), sum over k of (errors among the k most confident) divided by N squared. Mean over the 15 ConvNeXt-Tiny runs; ties go to the smaller w.",
    "Rejection: a patient is accepted when U <= tau, tau = the ceil(r * n)-th smallest calibration U. r = 0.80 is primary; r = 0.90 is read as the second operating point; 0.70 and 0.95 are frozen for sensitivity.",
    "Conformal: class-conditional, k = ceil((n_c + 1)(1 - alpha)) over the n_c calibration units of class c; if k > n_c the class returns the full set. Patient-level (units = patients) and slice-level (units = slices) are both frozen.",
    "Ensemble-entropy baseline: per fold, entropy of the mean of the three seeds' temperature-scaled patient probabilities; its thresholds come from that fold's validation patients (accept 0.70 to 0.95).",
]


def sha_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def find_runs(runs_root):
    runs = {}
    for d in sorted(glob.glob(f"{runs_root}/**/runs/*_s*", recursive=True)):
        if os.path.isdir(d) and os.path.exists(f"{d}/result.json") and os.path.exists(f"{d}/best.pt"):
            nm = os.path.basename(d)
            if nm in runs:
                assert sha_file(f"{d}/best.pt") == sha_file(f"{runs[nm]}/best.pt"), f"two different copies of run {nm}"
                continue
            runs[nm] = d
    return runs


def fit_T(logits, y, w):
    """One scalar T minimizing the patient-weighted NLL. Returns T, nll before, nll after, at_bound."""
    l = logits.double().numpy(); yy = np.asarray(y); ww = np.asarray(w, float)
    def nll(s):
        z = l / math.exp(s)
        lse = np.log(np.exp(z - z.max(1, keepdims=True)).sum(1)) + z.max(1)
        return float((ww * (lse - z[np.arange(len(yy)), yy])).sum() / ww.sum())
    r = minimize_scalar(nll, bounds=(-3.0, 5.0), method="bounded", options={"xatol": 1e-6})
    return math.exp(r.x), nll(0.0), nll(r.x), bool(min(abs(r.x + 3.0), abs(r.x - 5.0)) < 1e-3)


def patient_table(logits, T_, sm, ds):
    p = F.softmax(logits.double() / T_, 1).numpy()
    df = pd.DataFrame(p, columns=["p0", "p1", "p2"])
    df["patient"], df["y"] = sm.patient.iloc[ds.rows].to_numpy(), ds.y[ds.rows]
    df["h"] = -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)
    g = df.groupby("patient")
    out = g[["p0", "p1", "p2"]].mean()
    out["y"] = g.y.first()
    pb = out[["p0", "p1", "p2"]].to_numpy()
    out["D"] = (-(pb * np.log(np.clip(pb, 1e-12, 1))).sum(1) - g.h.mean().loc[out.index].to_numpy()) / LOG3
    out["maxp"] = pb.max(1)
    out["wrong"] = (pb.argmax(1) != out.y.to_numpy()).astype(int)
    return out


def U_score(pt, w):
    return (1 - w) * (1 - pt.maxp.to_numpy()) + w * pt.D.to_numpy()


def augrc(U, wrong):
    o = np.argsort(U, kind="stable")
    return float(np.cumsum(np.asarray(wrong)[o]).sum() / len(U) ** 2)


def accept_tau(U, r):
    s = np.sort(U)
    return float(s[math.ceil(r * len(s)) - 1])


def conformal(scores, labels, alpha):
    """Class-conditional thresholds. Returns {class: {n, k, qhat (None = full set)}}."""
    out = {}
    for c in range(3):
        sc = np.sort(np.asarray(scores)[np.asarray(labels) == c]); n = len(sc)
        k = math.ceil((n + 1) * (1 - alpha))
        out[str(c)] = {"n": int(n), "k": int(k), "qhat": (float(sc[k - 1]) if (n > 0 and k <= n) else None)}
    return out


def _sets(sm, raw, br, pp, split, seed):
    sets, y, w, rows = TL.make_sets(pp, sm, raw, br, split, seed)
    return sets


def _load(arch, d):
    m = TL.build_model(arch, pretrained=False)
    m.load_state_dict(torch.load(f"{d}/best.pt", map_location=TL.DEV)); m.eval()
    return m


def lock(runs_root="/kaggle/input", work="/kaggle/working", cache="/kaggle/working/figshare_cache.npz",
         cache_roi="/kaggle/working/figshare_cache_roi.npz", strict=True):
    t0 = time.time(); out = f"{work}/lock"; os.makedirs(out, exist_ok=True)
    pp, sm = shared.load_partitions(); shared.check_partitions(pp, sm)
    runs = find_runs(runs_root)
    need = [f"{a}_{s}_s{d}" for a, s, d in CORE + SUPP + [DEPLOY]]
    miss = [n for n in need if n not in runs]
    print(f"runs found: {len(runs)} | needed {len(need)} | missing {len(miss)}", flush=True)
    if strict:
        assert not miss, f"missing runs: {miss}. Add the outputs of notebooks 20 and 21 as inputs."
    raw, br = TL.build_cache(sm, cache)
    raw_r, br_r = TL.build_cache_roi(sm, cache_roi)

    inv, temps, pts, ml = [], [], {}, []
    names = [n for n in need if n in runs]
    for k, nm in enumerate(names):
        arch, split, s = nm.rsplit("_", 2); seed = int(s[1:])
        d = runs[nm]
        inv.append({"run": nm, "best_sha256": sha_file(f"{d}/best.pt"), "result_sha256": sha_file(f"{d}/result.json"),
                    "kind": "core" if (arch, split, seed) in CORE else ("deployment" if split == "deploy" else "supplementary")})
        m = _load(arch, d)
        r_, b_ = (raw_r, br_r) if arch.endswith("_roi") else (raw, br)
        sets = _sets(sm, r_, b_, pp, split, seed)
        ds = sets["val"]
        lg = TL.predict_logits(m, ds, fp32=True)
        assert bool(torch.isfinite(lg).all()), f"non-finite full-precision output in {nm}"
        y = ds.y[ds.rows]; w = ds.w[ds.rows]
        Tm, n0, n1, bound = fit_T(lg, y, w)
        pts[nm] = patient_table(lg, Tm, sm, ds)
        ce = F.cross_entropy(lg, torch.from_numpy(y), reduction="none").numpy()
        temps.append({"run": nm, "T": Tm, "nll_before": n0, "nll_after": n1, "T_at_search_bound": bound,
                      "val_patients": len(pts[nm]), "val_patient_acc": 1 - pts[nm].wrong.mean()})
        ml.append({"run": nm, "val_slices": len(y), "max_abs_logit": float(lg.abs().max()),
                   "slices_ce_gt_5": int((ce > 5).sum()), "max_slice_ce": float(ce.max())})
        if nm == "convnext_tiny_deploy_s42":
            dep = (m, sets, Tm)
        else:
            del m
        print(f"lock scoring {k + 1}/{len(names)} {nm} | T {Tm:.3f} | elapsed {(time.time() - t0) / 60:.1f} min", flush=True)
    pd.DataFrame(temps).to_csv(f"{out}/temperatures.csv", index=False)
    pd.DataFrame(ml).to_csv(f"{out}/validation_logit_check.csv", index=False)
    pd.DataFrame(inv).to_csv(f"{out}/run_inventory.csv", index=False)

    # w selection: ConvNeXt-Tiny, 15 runs, validation patients only
    cn = [f"convnext_tiny_f{f}_s{s}" for f in range(5) for s in SEEDS]
    rows_w = [{"w": w, **{n: augrc(U_score(pts[n], w), pts[n].wrong.to_numpy()) for n in cn if n in pts}} for w in WGRID]
    wt = pd.DataFrame(rows_w); wt["mean_AUGRC"] = wt[[c for c in wt.columns if c.startswith("convnext")]].mean(1)
    wt.to_csv(f"{out}/w_selection.csv", index=False)
    best = float(wt.mean_AUGRC.min()); w_star = float(wt[wt.mean_AUGRC <= best + 1e-12].w.min())
    print("\nmean validation patient-level AUGRC over the ConvNeXt-Tiny runs, by w (smaller is better):")
    print(wt[["w", "mean_AUGRC"]].round(5).to_string(index=False)); print("chosen w =", w_star, flush=True)

    # deployment model: temperature (validation), conformal and rejection thresholds (calibration)
    m, sets, Td = dep
    role = sm.patient.map(pp.set_index("patient")["deploy"])
    rows_cal = np.flatnonzero(role.to_numpy() == "cal")
    yall = (sm.label.to_numpy() - 1).astype(np.int64)
    wcal = np.zeros(len(sm)); wcal[rows_cal] = TL.patient_weights(sm, rows_cal)
    cal = TL.SliceDS(raw, br, yall, wcal, rows_cal, False, 42)
    assert not (set(sm.patient.iloc[rows_cal]) & set(sm.patient.iloc[sets["val"].rows])), "calibration and validation patients overlap"
    lg = TL.predict_logits(m, cal, fp32=True); assert bool(torch.isfinite(lg).all())
    ptc = patient_table(lg, Td, sm, cal)
    U = U_score(ptc, w_star)
    score_p = 1 - ptc[["p0", "p1", "p2"]].to_numpy()[np.arange(len(ptc)), ptc.y.to_numpy()]
    pcal = F.softmax(lg.double() / Td, 1).numpy(); ys = yall[rows_cal]
    score_s = 1 - pcal[np.arange(len(ys)), ys]
    thr = {"T_deploy": Td, "w": w_star, "n_cal_patients": int(len(ptc)), "n_cal_slices": int(len(ys)),
           "cal_patients_per_class": {str(c): int((ptc.y == c).sum()) for c in range(3)},
           "accept_tau": {str(r): accept_tau(U, r) for r in ACCEPT},
           "conformal_patient": {str(a): conformal(score_p, ptc.y.to_numpy(), a) for a in ALPHAS},
           "conformal_slice": {str(a): conformal(score_s, ys, a) for a in ALPHAS},
           "cal_val_patient_acc": float(1 - ptc.wrong.mean())}
    ptc.assign(U=U).to_csv(f"{out}/deployment_calibration_patients.csv")
    json.dump(thr, open(f"{out}/deployment_thresholds.json", "w"), indent=1, sort_keys=True)
    full = {a: [c for c, v in thr["conformal_patient"][a].items() if v["qhat"] is None] for a in thr["conformal_patient"]}
    print("\ndeployment thresholds:", json.dumps({k: thr[k] for k in ("T_deploy", "w", "n_cal_patients", "cal_patients_per_class", "accept_tau")}))
    print("classes that return the full set at patient level (alpha -> classes):", full, flush=True)

    # ensemble-entropy baseline thresholds, per fold, from validation patients
    ens = {}
    for f in range(5):
        ms = [pts[f"convnext_tiny_f{f}_s{s}"] for s in SEEDS if f"convnext_tiny_f{f}_s{s}" in pts]
        if len(ms) != 3:
            continue
        pm = sum(p[["p0", "p1", "p2"]].to_numpy() for p in ms) / 3
        h = -(pm * np.log(np.clip(pm, 1e-12, 1))).sum(1) / LOG3
        ens[f"f{f}"] = {str(r): accept_tau(h, r) for r in ACCEPT}
    overlap = {f"f{f}": int(len(set(sm.patient[role == "cal"]) & set(pp.patient[pp[f"f{f}"] == "val"]))) for f in range(5)}

    # manifest
    here = os.path.dirname(os.path.abspath(__file__))
    files = {"trainlib.py": TL.__file__, "shared.py": shared.__file__, "lock.py": os.path.join(here, "lock.py")}
    data = {os.path.relpath(p, shared.R): sha_file(p) for p in sorted(glob.glob(f"{shared.R}/figshare-partitions/*") + glob.glob(f"{shared.R}/external-manifest/*")) if os.path.isfile(p)}
    if strict:
        assert any("patient_partitions" in k for k in data), "partition file not hashed"
    man = {"version": 1, "created_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
           "scripts_sha256": {k: sha_file(v) for k, v in files.items() if os.path.exists(v)},
           "data_files_sha256": data,
           "software": {"python": platform.python_version(), "torch": torch.__version__, "timm": __import__("timm").__version__},
           "runs": {r["run"]: {k: r[k] for k in ("kind", "best_sha256", "result_sha256")} for r in inv},
           "temperatures": {t["run"]: t["T"] for t in temps},
           "w_selection": {"grid": WGRID, "mean_AUGRC": {str(a): float(b) for a, b in zip(wt.w, wt.mean_AUGRC)}, "chosen_w": w_star},
           "deployment": thr, "ensemble_entropy_thresholds": ens,
           "deployment_calibration_patients_also_in_fold_validation": overlap,
           "interpretations": INTERPRETATIONS, "external_data_used": False}
    mp = f"{out}/lock_manifest.json"
    json.dump(man, open(mp, "w"), indent=1, sort_keys=True)
    print("\nT at search bound:", [t["run"] for t in temps if t["T_at_search_bound"]])
    print("deployment calibration patients also validation patients in a fold model:", overlap)
    print("\nLOCK MANIFEST SHA-256:", sha_file(mp))
    print(f"lock minutes {(time.time() - t0) / 60:.1f} | external data used: no")
    return True
