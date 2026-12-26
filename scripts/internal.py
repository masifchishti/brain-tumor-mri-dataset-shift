"""internal.py version 1. Scores the held-out Figshare TEST patients of each fold with the LOCKED models, in full precision.
These patients were never used for fitting, early stopping, temperature, thresholds or any choice. Nothing is tuned here.
It first verifies the lock manifest, the three script hashes, the data hashes and every model file hash (same check as external.py).
Writes /kaggle/working/internal/<run>.npy (logits of the fold's test slices, in slice-manifest order), test_rows_<fold>.npy
and internal_scoring_record.json."""
import os, glob, json, time
import numpy as np, pandas as pd, torch
import shared, trainlib as TL, lock as LK, external as EX


def run_name(a, s, d):
    return f"{a}_{s}_s{d}"


def score_internal(expected_lock_sha256, runs_root="/kaggle/input", work="/kaggle/working", lock_path=None,
                   cache="/kaggle/working/figshare_cache.npz", cache_roi="/kaggle/working/figshare_cache_roi.npz", strict=True):
    t0 = time.time(); out = f"{work}/internal"; os.makedirs(out, exist_ok=True)
    pp, sm = shared.load_partitions(); shared.check_partitions(pp, sm)
    allr = LK.CORE + LK.SUPP          # the deployment model has no held-out test patients
    names = [(a, s, d) for a, s, d in allr if a != "efficientnet_b0"]       # the failed first EfficientNet-B0 attempt is not scored
    need = sorted({run_name(*t) for t in names})
    if not strict:
        avail = LK.find_runs(runs_root); names = [t for t in names if run_name(*t) in avail]; need = []
    man, runs = EX.verify_lock(expected_lock_sha256, runs_root, lock_path, need=need)
    raw, br = TL.build_cache(sm, cache)
    raw_r, br_r = TL.build_cache_roi(sm, cache_roi)
    pr = pp.set_index("patient")
    y = (sm.label.to_numpy() - 1).astype(np.int64)
    record = {"lock_manifest_sha256": expected_lock_sha256, "started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
              "note": "held-out test patients scored once with locked models, full precision, no tuning", "models": {}, "test_patients": {}}
    for f in range(5):
        role = sm.patient.map(pr[f"f{f}"]).to_numpy()
        rows = np.flatnonzero(role == "test")
        assert not (set(sm.patient.iloc[rows]) & set(sm.patient[role != "test"])), f"fold {f}: a test patient is also in another role"
        np.save(f"{out}/test_rows_f{f}.npy", rows)
        record["test_patients"][f"f{f}"] = int(sm.patient.iloc[rows].nunique())
    for k, (a, s, d) in enumerate(names):
        nm = run_name(a, s, d); fo = s
        rows = np.load(f"{out}/test_rows_{fo}.npy"); fpath = f"{out}/{nm}.npy"
        if os.path.exists(fpath):
            print(f"  {nm}: already scored, kept", flush=True); continue
        r_, b_ = (raw_r, br_r) if a.endswith("_roi") else (raw, br)
        ds = TL.SliceDS(r_, b_, y, np.ones(len(sm)), rows, False, d)
        m = LK._load(a, runs[nm])
        lg = TL.predict_logits(m, ds, fp32=True)
        assert bool(torch.isfinite(lg).all()), f"non-finite full-precision output in {nm}. STOP and send this output."
        np.save(fpath, lg.numpy().astype(np.float32)); del m
        record["models"][nm] = {"logits_sha256": LK.sha_file(fpath), "n": int(len(lg))}
        el = (time.time() - t0) / 60
        print(f"  scored internal {k + 1}/{len(names)} {nm} | elapsed {el:.1f} min | left about {el / (k + 1) * (len(names) - k - 1):.1f} min", flush=True)
    record["finished_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    rp = f"{out}/internal_scoring_record.json"
    json.dump(record, open(rp, "w"), indent=1, sort_keys=True)
    print("\nINTERNAL SCORING RECORD SHA-256:", LK.sha_file(rp))
    print("test patients per fold:", record["test_patients"])
    print(f"internal scoring minutes {(time.time() - t0) / 60:.1f}")
    return True
