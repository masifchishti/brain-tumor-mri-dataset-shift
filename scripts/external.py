"""external.py version 1. The one-shot external scoring step. It runs the LOCKED models on the external slices once, in full
precision, and saves the raw logits. Nothing is tuned, selected or recalibrated here. All later analyses read the saved logits.
Before it scores anything it checks the lock manifest fingerprint, every script hash and every model-file hash."""
import os, sys, glob, json, time, hashlib
import numpy as np, pandas as pd, torch
from concurrent.futures import ProcessPoolExecutor
import shared, trainlib as TL, lock as LK

CLASS_OF_COHORT = {"BraTS": 0, "Gazi": 1, "UCL": 2}   # Figshare labels 1, 2, 3 = meningioma, glioma, pituitary
CLASS_NAME = {0: "meningioma", 1: "glioma", 2: "pituitary"}


def _prep(job):
    """Prepares one chunk of slices. mode: main (A10 frame), roi (oracle-ROI frame), gaziroi (skull-stripped Gazi, A10 frame)."""
    mode, recs = job
    out = []
    for pos, r in recs:
        try:
            img, tum = shared.get_raw(pd.Series(r), roi=(mode == "gaziroi"))
            s = shared.stage1_roi(img, tum) if mode == "roi" else shared.stage1(img, tum)
        except ValueError:
            s = None
        out.append((pos, None if s is None else (s["raw"], s["brain"])))
    return out


def build_group(rows, mode, workers=4, chunk=48):
    """rows: manifest slice of the group. Returns raw, brain, valid manifest positions."""
    recs = [(int(p), r) for p, r in zip(rows.index, rows.to_dict("records"))]
    jobs = [(mode, recs[i:i + chunk]) for i in range(0, len(recs), chunk)]
    raw = np.zeros((len(recs), shared.SIZE, shared.SIZE), np.float32)
    br = np.zeros((len(recs), shared.SIZE, shared.SIZE), np.uint8)
    valid, k, t0 = [], 0, time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for n, res in enumerate(ex.map(_prep, jobs)):
            for pos, v in res:
                if v is not None:
                    raw[k], br[k] = v; valid.append(pos); k += 1
            if n % 20 == 0 or n == len(jobs) - 1:
                done = min((n + 1) * chunk, len(recs)); el = (time.time() - t0) / 60
                print(f"  prepare {mode}: {done}/{len(recs)} slices | elapsed {el:.1f} min | left about {el / done * (len(recs) - done):.1f} min", flush=True)
    return raw[:k], br[:k], np.array(valid)


class ExtDS(torch.utils.data.Dataset):
    def __init__(self, raw, br):
        self.raw, self.br = raw, br

    def __len__(self):
        return len(self.raw)

    def __getitem__(self, i):
        return torch.from_numpy(shared.to_input(shared.eval_item(self.raw[i], self.br[i]))), 0, 1.0


def verify_lock(expected_sha, runs_root, lock_path=None, need=()):
    """Stops unless the lock manifest, the scripts and every model file are exactly the locked ones."""
    mp = lock_path or next(iter(glob.glob(f"{runs_root}/**/lock/lock_manifest.json", recursive=True)), None)
    assert mp, "lock_manifest.json not found: add the output of notebook 22_lock_before_external as an input"
    got = LK.sha_file(mp)
    assert got == expected_sha, f"LOCK MISMATCH: manifest sha256 {got} is not {expected_sha}. Nothing was scored."
    man = json.load(open(mp))
    here = os.path.dirname(os.path.abspath(LK.__file__))
    for nm, path in (("trainlib.py", TL.__file__), ("shared.py", shared.__file__), ("lock.py", LK.__file__)):
        assert LK.sha_file(path) == man["scripts_sha256"][nm], f"script {nm} differs from the locked version. Nothing was scored."
    for rel, h in man["data_files_sha256"].items():
        p = os.path.join(shared.R, rel)
        assert os.path.exists(p) and LK.sha_file(p) == h, f"data file {rel} differs from the locked version. Nothing was scored."
    runs = LK.find_runs(runs_root)
    for nm in need:
        assert nm in runs, f"model folder {nm} not found"
        assert LK.sha_file(f"{runs[nm]}/best.pt") == man["runs"][nm]["best_sha256"], f"model file {nm} differs from the locked version"
    print(f"lock verified: manifest {got[:12]}..., {len(need)} model files, 3 scripts and {len(man['data_files_sha256'])} data files match", flush=True)
    return man, runs


def score_external(expected_lock_sha256, runs_root="/kaggle/input", work="/kaggle/working", workers=4, lock_path=None, strict=True):
    t0 = time.time(); out = f"{work}/external"; os.makedirs(out, exist_ok=True)
    if strict:
        pp, sm = shared.load_partitions(); shared.check_partitions(pp, sm)
        cnt = sm.groupby("label").patient.nunique().to_dict()
        assert cnt == {1: 82, 2: 89, 3: 62}, f"Figshare label counts {cnt} do not match meningioma/glioma/pituitary = 82/89/62"
    ext = shared.external_rows().reset_index(drop=True)
    ext["class"] = ext.cohort.map(CLASS_OF_COHORT); ext.loc[ext.group == "tumor-free subject", "class"] = -1
    print("external manifest:", ext.shape, ext.groupby(["cohort", "setting"]).size().to_dict(), flush=True)

    # models: (group, run name)
    allr = [(a, s, d) for a, s, d in LK.CORE + LK.SUPP + [LK.DEPLOY]]
    nm = lambda a, s, d: f"{a}_{s}_s{d}"
    main_models = [nm(*t) for t in allr if t[0] != "efficientnet_b0" and not t[0].endswith("_roi")]   # the failed first EfficientNet-B0 attempt is not scored
    roi_models = [nm(*t) for t in allr if t[0].endswith("_roi")]
    gz_models = [nm(*t) for t in allr if t[0] == "convnext_tiny"]
    if not strict:
        avail = LK.find_runs(runs_root)
        main_models, roi_models, gz_models = [[r for r in L if r in avail] for L in (main_models, roi_models, gz_models)]
    man, runs = verify_lock(expected_lock_sha256, runs_root, lock_path, need=sorted(set(main_models + roi_models + gz_models)) if strict else ())
    record = {"lock_manifest_sha256": expected_lock_sha256, "started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
              "class_map": CLASS_NAME, "groups": {}, "models": {}, "note": "each external cohort scored once, full precision, no tuning"}
    flags = pd.DataFrame({"valid_main": False, "valid_roi": False, "valid_gaziroi": False}, index=ext.index)

    def run_group(gname, rows, mode, models):
        gd = f"{out}/{gname}"; os.makedirs(gd, exist_ok=True)
        print(f"\n=== group {gname}: {len(rows)} slices, {len(models)} models ===", flush=True)
        raw, br, valid = build_group(rows, mode, workers)
        np.save(f"{gd}/valid_rows.npy", valid); flags.loc[valid, f"valid_{gname}"] = True
        sk = rows.drop(index=valid)
        record["groups"][gname] = {"rows": int(len(rows)), "scored_rows": int(len(valid)), "skipped_by_1pct_rule": int(len(sk)),
                                   "skipped_by_cohort": {str(k): int(v) for k, v in sk.groupby(["cohort", "setting"]).size().items()}}
        print(f"group {gname}: {len(valid)} scored, {len(sk)} skipped by the 1% brain rule", flush=True)
        ds, t1 = ExtDS(raw, br), time.time()
        for k, r in enumerate(models):
            f = f"{gd}/{r}.npy"
            if os.path.exists(f):
                print(f"  {r}: already scored, kept", flush=True); continue
            arch = r.rsplit("_", 2)[0]
            m = LK._load(arch, runs[r])
            lg = TL.predict_logits(m, ds, bs=64, workers=2, fp32=True)
            assert bool(torch.isfinite(lg).all()), f"non-finite full-precision output in {r}. STOP and send this output."
            np.save(f, lg.numpy().astype(np.float32)); del m
            record["models"][f"{gname}/{r}"] = {"logits_sha256": LK.sha_file(f), "n": int(len(lg))}
            el = (time.time() - t1) / 60
            print(f"  scored {gname} {k + 1}/{len(models)} {r} | elapsed {el:.1f} min | left about {el / (k + 1) * (len(models) - k - 1):.1f} min", flush=True)
        del raw, br, ds

    run_group("main", ext, "main", main_models)
    run_group("roi", ext[ext.has_tumor].copy(), "roi", roi_models)
    run_group("gaziroi", ext[ext.cohort == "Gazi"].copy(), "gaziroi", gz_models)
    ext.join(flags).to_csv(f"{out}/external_rows_scored.csv", index=False)
    record["finished_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    rp = f"{out}/external_scoring_record.json"
    json.dump(record, open(rp, "w"), indent=1, sort_keys=True)
    print("\nEXTERNAL SCORING RECORD SHA-256:", LK.sha_file(rp))
    print(json.dumps(record["groups"], indent=1))
    print(f"external scoring minutes {(time.time() - t0) / 60:.1f}")
    return True
