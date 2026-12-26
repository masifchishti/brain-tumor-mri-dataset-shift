"""rq7.py version 1. Registered question RQ7: how much does splitting by image, instead of by patient, inflate the results?
Leakage demonstration on Figshare, the only source that has patient identifiers (the Kaggle composite named in the registration has none, so a patient-level
reference cannot be made there; this is recorded in the deviations table).
Design. Same ConvNeXt-Tiny recipe, seed 42, five folds. Image-level split: every slice is treated as its own unit. Slices are shuffled and split by class into five test folds
(seed 20260); within each fold the remaining slices are split 70% fit, 15% validation, 15% calibration. Training, early stopping (validation accuracy, ties by validation loss)
and all other settings are those of trainlib. Because each slice is its own unit, the patient-balanced weights become equal weights (this is how slice-pooled pipelines run).
The patient-level reference is the locked seed 42 model of each fold, scored once in notebook 25.
Comparison, on the same 3,064 slices and the same 233 patients (each slice is a test slice exactly once in both designs):
 slice accuracy, patient accuracy (mean slice probability of the patient over all its slices, each slice scored by the model that did not train on it),
 the share of image-level test slices whose patient also has slices in the fit set (the leak), and per class. Paired patient bootstrap, 2,000 resamples, descriptive intervals.
No external data are read. Nothing is tuned. Writes /kaggle/working/rq7/*.csv and rq7_record.json."""
import os, json, time, traceback
import numpy as np, pandas as pd, torch
import shared, trainlib as TL, lock as LK, analysis as AN

BOOT = 2000
SPLIT_SEED = 20260
INTERPRETATIONS = [
    "Image-level split on Figshare: slices stratified by class are shuffled (seed 20260) into five test folds of equal size; in each fold the other slices are split 70% fit, 15% validation, 15% calibration by class. The calibration role is not used here.",
    "Training: ConvNeXt-Tiny, seed 42, the same recipe as the registered runs (AdamW 1e-4, batch 16, at most 50 epochs, patience 10, saved epoch by validation accuracy then loss). Each slice is its own unit, so the weights are equal for all slices and 'patient accuracy' during training is slice accuracy.",
    "Reference: the locked seed 42 ConvNeXt-Tiny model of each patient-level fold, scored once on its held-out patients in notebook 25. Both designs test every slice exactly once.",
    "Patient accuracy for the image-level design: the mean probability of all slices of the patient (each scored by the fold model that did not train on that slice) and the highest mean probability. Patient identifiers are used only for this aggregation and for the bootstrap.",
    "Leak: the share of image-level test slices whose patient has at least one slice in the fit set of the same fold. In the patient-level design it is zero by construction (asserted).",
    "The Kaggle composite named in the registration has no patient identifiers, so the demonstration uses Figshare. External cohorts are not scored by the image-level models.",
]


def make_image_partitions(sm, seed=SPLIT_SEED):
    """Returns pp2 (one row per slice, columns patient, f0..f4, deploy) and sm2 (slice manifest where every slice is its own patient)."""
    rng = np.random.default_rng(seed)
    n = len(sm)
    fold = np.zeros(n, int)
    for lab in sorted(sm.label.unique()):
        idx = np.flatnonzero(sm.label.to_numpy() == lab); rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % 5
    roles = {}
    for f in range(5):
        role = np.array(["test"] * n, dtype=object)
        for lab in sorted(sm.label.unique()):
            rest = np.flatnonzero((sm.label.to_numpy() == lab) & (fold != f)); rng.shuffle(rest)
            nf, nv = int(round(0.70 * len(rest))), int(round(0.15 * len(rest)))
            role[rest[:nf]] = "fit"; role[rest[nf:nf + nv]] = "val"; role[rest[nf + nv:]] = "cal"
        roles[f"f{f}"] = role
    sid = np.array([f"s{i:05d}" for i in range(n)])
    pp2 = pd.DataFrame({"patient": sid, **roles, "deploy": "fit"})
    sm2 = sm.copy(); sm2["true_patient"] = sm["patient"].to_numpy(); sm2["patient"] = sid
    return pp2, sm2


def _boot_stats(per, rng):
    """per: DataFrame indexed by patient with n, c_img, c_pat (correct slices), p_img, p_pat (patient correct 0/1). Returns estimates and bootstrap draws."""
    n, ci, cp, pi, pp_ = (per[c].to_numpy(float) for c in ("n", "c_img", "c_pat", "p_img", "p_pat"))
    m = len(per)
    pick = rng.integers(0, m, (BOOT, m))
    sl_i = ci[pick].sum(1) / n[pick].sum(1); sl_p = cp[pick].sum(1) / n[pick].sum(1)
    pa_i = pi[pick].mean(1); pa_p = pp_[pick].mean(1)
    est = {"slice_img": ci.sum() / n.sum(), "slice_pat": cp.sum() / n.sum(), "patient_img": pi.mean(), "patient_pat": pp_.mean()}
    dr = {"slice_img": sl_i, "slice_pat": sl_p, "patient_img": pa_i, "patient_pat": pa_p}
    return est, dr


def run_rq7(root="/kaggle/input", work="/kaggle/working", cache="/kaggle/working/figshare_cache.npz", max_epochs=50, patience=10, workers=2, seed=42, folds=range(5)):
    t0 = time.time(); out = f"{work}/rq7"; os.makedirs(out, exist_ok=True)
    pp, sm = shared.load_partitions(); shared.check_partitions(pp, sm)
    itl = AN.Internal(root)
    print("internal record", itl.sha_record[:12], flush=True)
    raw, br = TL.build_cache(sm, cache)
    pp2, sm2 = make_image_partitions(sm)
    assert all(((pp2[[f"f{f}" for f in range(5)]] == "test").sum(axis=1) == 1).tolist()), "each slice must be a test slice exactly once"
    pp2.to_csv(f"{out}/image_level_partitions.csv", index=False)
    y = (sm.label.to_numpy() - 1).astype(np.int64)
    res, logits = {}, {}
    for f in folds:
        name = f"convnext_tiny_imgsplit_f{f}_s{seed}"
        print(f"\n=== {name} | elapsed {(time.time() - t0) / 60:.1f} min ===", flush=True)
        try:
            r = TL.train_run("convnext_tiny", f"f{f}", seed, f"{work}/rq7_runs/{name}", pp2, sm2, raw, br, max_epochs=max_epochs, patience=patience, workers=workers)
        except FloatingPointError as ex:
            print(f"STOPPED by the technical-failure rule: {ex}. Send me this output."); return False
        res[name] = {k: v for k, v in r.items() if k not in ("history", "fit_patients", "val_patients")}
        print(f"  done: best epoch {r['best_epoch']}, train acc {r['train_patient_acc_at_best']:.3f}, val acc {r['val_patient_acc_at_best']:.3f}", flush=True)
        m = TL.build_model("convnext_tiny", pretrained=False)
        m.load_state_dict(torch.load(f"{work}/rq7_runs/{name}/best.pt", map_location="cpu")); m.to(TL.DEV).eval()
        rt = np.flatnonzero(pp2[f"f{f}"].to_numpy() == "test"); rf = np.flatnonzero(pp2[f"f{f}"].to_numpy() == "fit")
        ds = TL.SliceDS(raw, br, y, np.ones(len(sm)), rt, False, seed)
        lg = TL.predict_logits(m, ds, fp32=True).numpy().astype(np.float64)
        assert np.isfinite(lg).all()
        np.save(f"{out}/{name}_test_logits.npy", lg.astype(np.float32)); np.save(f"{out}/{name}_test_rows.npy", rt)
        logits[f] = (rt, lg, rf)
        del m
        if TL.DEV == "cuda":
            torch.cuda.empty_cache()
    ok = True
    if len(logits) == 5:
        try:
            sm_true = sm2.assign(patient=sm2["true_patient"])
            lg_map = {f: (v[0], v[1]) for f, v in logits.items()}
            summarize(sm_true, lg_map, itl, out, np.random.default_rng(2026))
            leak = []
            for f in range(5):
                rt, rf = logits[f][0], logits[f][2]
                pf = set(sm_true.patient.iloc[rf]); share = float(np.mean([p in pf for p in sm_true.patient.iloc[rt]]))
                leak.append({"fold": f, "image_level_test_slices": len(rt), "share_with_patient_in_fit": share,
                             "patient_level_test_slices": len(itl.fold[f]["rows"]), "patient_level_share_with_patient_in_fit": 0.0})
            tl = pd.DataFrame(leak); tl.to_csv(f"{out}/rq7_b_leak.csv", index=False)
            print("\n===== rq7_b_leak ====="); print(tl.round(4).to_string(index=False))
        except Exception:
            ok = False
            print("\nSUMMARY FAILED. Models and logits are saved. Send this log.\n" + traceback.format_exc(), flush=True)
    rec = {"lock_manifest_sha256_reference": "see notebook 22", "internal_record_sha256": itl.sha_record, "runs": res, "summary_ok": ok,
           "settings": {"seed": seed, "split_seed": SPLIT_SEED, "max_epochs": max_epochs, "patience": patience, "boot": BOOT},
           "code_sha256": {"shared": LK.sha_file(shared.__file__), "trainlib": LK.sha_file(TL.__file__), "rq7": LK.sha_file(__file__)},
           "interpretations": INTERPRETATIONS,
           "files_sha256": {f: LK.sha_file(f"{out}/{f}") for f in sorted(os.listdir(out)) if f.endswith((".csv", ".npy"))},
           "finished_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    rp = f"{out}/rq7_record.json"; json.dump(rec, open(rp, "w"), indent=1, sort_keys=True)
    print("\nRQ7 RECORD SHA-256:", LK.sha_file(rp)); print(f"rq7 minutes {(time.time() - t0) / 60:.1f}")
    return ok


def summarize(sm, logits_img, itl, out, rng):
    """sm: slice manifest with the true patient identifiers. logits_img: fold -> (test rows, logits). Writes the inflation table and the per-patient table."""
    n = len(sm)
    y = (sm.label.to_numpy() - 1).astype(int)
    P_img = np.full((n, 3), np.nan); P_pat = np.full((n, 3), np.nan)
    for f in range(5):
        rows, lg = logits_img[f]; assert np.isnan(P_img[rows]).all(); P_img[rows] = AN.softmax(lg, 1.0)
        rows_p = itl.fold[f]["rows"]; assert np.isnan(P_pat[rows_p]).all(); P_pat[rows_p] = AN.softmax(itl.logits(f"convnext_tiny_f{f}_s42"), 1.0)
    assert not np.isnan(P_img).any() and not np.isnan(P_pat).any(), "every slice must be scored once in each design"
    d = pd.DataFrame({"patient": sm.patient.to_numpy(), "y": y, "c_img": P_img.argmax(1) == y, "c_pat": P_pat.argmax(1) == y})
    for j in range(3):
        d[f"i{j}"] = P_img[:, j]; d[f"p{j}"] = P_pat[:, j]
    per = d.groupby("patient").agg(n=("y", "size"), y=("y", "first"), c_img=("c_img", "sum"), c_pat=("c_pat", "sum"), **{f"i{j}": (f"i{j}", "mean") for j in range(3)}, **{f"p{j}": (f"p{j}", "mean") for j in range(3)})
    per["p_img"] = (per[[f"i{j}" for j in range(3)]].to_numpy().argmax(1) == per.y.to_numpy()).astype(float)
    per["p_pat"] = (per[[f"p{j}" for j in range(3)]].to_numpy().argmax(1) == per.y.to_numpy()).astype(float)
    rows = []
    for lab, sub in (("all classes", per), ("meningioma", per[per.y == 0]), ("glioma", per[per.y == 1]), ("pituitary", per[per.y == 2])):
        est, dr = _boot_stats(sub, rng)
        r = {"group": lab, "patients": len(sub), "slices": int(sub.n.sum())}
        for k in ("slice_img", "slice_pat", "patient_img", "patient_pat"):
            r[k] = est[k]; r[k + "_lo"] = np.percentile(dr[k], 2.5); r[k + "_hi"] = np.percentile(dr[k], 97.5)
        for a, b, nm in (("slice_img", "slice_pat", "slice_gap"), ("patient_img", "patient_pat", "patient_gap")):
            dd = dr[a] - dr[b]; r[nm] = est[a] - est[b]; r[nm + "_lo"] = np.percentile(dd, 2.5); r[nm + "_hi"] = np.percentile(dd, 97.5)
        rows.append(r)
    t1 = pd.DataFrame(rows)
    t1.to_csv(f"{out}/rq7_a_inflation.csv", index=False)
    per[["n", "y", "c_img", "c_pat", "p_img", "p_pat"]].to_csv(f"{out}/rq7_c_per_patient.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("\n===== rq7_a_inflation ====="); print(t1.round(4).to_string(index=False))
    return t1
