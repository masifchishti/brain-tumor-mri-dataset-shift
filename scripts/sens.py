"""sens.py version 1. Registered sensitivity analyses at test time only (A3, A2 and the uncropped variant of A10). No model is trained and nothing is tuned.
Primary models: the 15 ConvNeXt-Tiny runs (five folds x seeds 42, 123, 2026). Primary setting: Setting 1. Every variant is compared with the same internal Figshare values.
A  Slice spacing 12 mm: from the saved Setting 1 scores, every second slice of each patient, in slice order. Offset 0 (slices 1, 3, 5, ...) and offset 1 (slices 2, 4, ...; patients with
   at least two slices) are both reported. The 6 mm reference is reproduced from the saved scores.
B  BraTS-MEN with edema counted as tumor: on the BraTS Setting 2 slices (brain range, same grid for every patient) a slice counts as a tumor slice if its mask has any pixel of the
   tumor labels (1 and 3, A2 default) or any pixel of labels 1, 2 and 3 (edema included). The saved Setting 2 scores are used. Scores are the saved ones; only the choice of slices changes.
C  Uncropped variant: the same slices are scored without the brain-box crop (the whole slice is padded to a square, resized to 224 x 224 and scaled as before), for the 15 runs,
   on the Setting 1 slices of every cohort and on the Figshare held-out slices of each run's fold. Needs a GPU.
The 3 mm spacing and the other UCL phase need data that are not stored in the prepared datasets; they are not part of this script.
Writes /kaggle/working/sens/*.csv and sens_record.json."""
import os, json, time, traceback
import numpy as np, pandas as pd, torch
from concurrent.futures import ProcessPoolExecutor
import cv2
import shared, trainlib as TL, lock as LK, external as EX, analysis as AN

CN, COHORT_CLASS, CLS = AN.CN, AN.COHORT_CLASS, AN.CLS
INTERPRETATIONS = [
    "A: 12 mm spacing is made from the saved 6 mm Setting 1 slices by keeping every second slice of each patient in slice order (column z). Offset 0 keeps slices 1, 3, 5, ...; offset 1 keeps slices 2, 4, 6, ... (patients with at least two slices). The scores are the saved ones.",
    "B: edema variant on BraTS Setting 2 slices (brain range): tumor slice = any pixel of labels 1 and 3 (reference) or of labels 1, 2 and 3 (edema included). Scores are the saved ones. The grid is the same for both choices, so the difference is due to the mask rule only.",
    "C: uncropped = no brain-box crop; the whole slice is padded to a square and resized to 224 x 224, then scaled as before (A13). Internal Figshare held-out patients are scored the same way, so the comparison with the external cohorts stays class-matched. Full precision.",
    "Patient accuracy and delta d follow the main analysis: mean slice probability per patient, class-matched, patients resampled independently in the internal and the external group (2,000 resamples). Holm correction over the three cohorts inside each variant (the edema variant has one cohort).",
    "3 mm spacing and the other UCL phase are not run: the prepared datasets keep only the 6 mm grid. If they are run later from the original volumes, that will be reported as a separate step.",
]


# ---------------------------------------------------------------- helpers
def _patient_values(ext, runs, rows_idx, g="main"):
    """Per-patient correct share over the runs for the given positions in ext.sub(g). Returns dict cohort -> (values, n_slices)."""
    s = ext.sub(g)
    out = {}
    for coh, c in COHORT_CLASS.items():
        idx = np.array([i for i in rows_idx if s.cohort.iat[i] == coh], dtype=int)
        if idx.size == 0:
            continue
        codes, uniq = pd.factorize(s.pkey.iloc[idx])
        vals = []
        for r in runs:
            P = AN.softmax(ext.logits(g, r)[idx], 1.0)
            pb, _ = AN.agg(P, codes, len(uniq))
            vals.append(pb.argmax(1) == c)
        out[coh] = (np.mean(vals, 0), int(idx.size))
    return out


def _compare(label, ext_vals, itl, rng, extra=None):
    """ext_vals: dict cohort -> (patient values, n slices). Returns a table with delta d against the internal values."""
    rows = []
    for coh, (ev, ns) in ext_vals.items():
        c = COHORT_CLASS[coh]
        iv = itl.values(CN, c)
        d, lo, hi, p = AN.boot_delta(iv, ev, rng)
        em, elo, ehi = AN.ci_mean(ev, rng); im, ilo, ihi = AN.ci_mean(iv, rng)
        rows.append({"variant": label, "cohort": coh, "class": CLS[c], "n_ext_patients": len(ev), "n_ext_slices": ns, "n_int_patients": len(iv), "d_int": im,
                     "d_ext": em, "d_ext_lo": elo, "d_ext_hi": ehi, "delta_d": d, "delta_lo": lo, "delta_hi": hi, "p": p, **(extra or {})})
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = AN.holm(df.p.to_numpy())
    return df


def part_a(ext, itl, rng):
    s = ext.sub("main")
    base = np.flatnonzero(((s.setting == 1) & (s["class"] >= 0)).to_numpy())
    res = [_compare("6 mm (reference, Setting 1)", _patient_values(ext, CN, base), itl, rng)]
    order = s.iloc[base].assign(pos=base).sort_values(["pkey", "z", "j"])
    rank = order.groupby("pkey").cumcount()
    for off in (0, 1):
        keep = order.pos.to_numpy()[((rank % 2) == off).to_numpy()]
        res.append(_compare(f"12 mm, offset {off}", _patient_values(ext, CN, keep), itl, rng))
    return pd.concat(res, ignore_index=True)


def seg_counts(ext, root, rows):
    """Number of tumor-label pixels (1 and 3) and of edema pixels (2) for BraTS rows (positions in ext.sub('main')), read from the prepared files."""
    s = ext.sub("main")
    out = {}
    d = s.iloc[rows][["file", "patient", "j", "setting"]].copy(); d["pos"] = rows
    for (f, p, st), g in d.groupby(["file", "patient", "setting"]):
        dd = "brats-setting2-fix" if str(f).startswith("b2fix") else ("brats-prepared" if int(st) == 1 else "brats-setting2")
        z = shared._npz(f"{shared.R}/{dd}/{f}")
        seg = z[f"{p}__seg"]
        for pos, j in zip(g.pos, g.j):
            sl = seg[int(j)]
            out[int(pos)] = (int(((sl == 1) | (sl == 3)).sum()), int((sl == 2).sum()))
    a = np.array([out[int(p)] for p in rows])
    return a[:, 0], a[:, 1]


def part_b(ext, itl, rng, root, counter=seg_counts):
    s = ext.sub("main")
    rows = np.flatnonzero(((s.cohort == "BraTS") & (s.setting == 2) & (s["class"] >= 0)).to_numpy())
    t13, e2 = counter(ext, root, rows)
    sel_t = rows[t13 > 0]; sel_te = rows[(t13 + e2) > 0]
    info = {"slices_tumor_labels": int((t13 > 0).sum()), "slices_with_edema_only": int(((t13 == 0) & (e2 > 0)).sum()), "slices_brain_range": int(len(rows))}
    res = []
    for lab, sel in (("BraTS Setting 2, tumor labels 1 and 3", sel_t), ("BraTS Setting 2, edema included (labels 1, 2, 3)", sel_te)):
        v = _patient_values(ext, CN, sel); v = {k: x for k, x in v.items() if k == "BraTS"}
        res.append(_compare(lab, v, itl, rng, extra=info))
    df = pd.concat(res, ignore_index=True); df["p_holm"] = df.p
    return df


# ---------------------------------------------------------------- C: uncropped
def stage1_uncropped(img, tumor=None):
    img = np.asarray(img, dtype=np.float32)
    if not np.isfinite(img).all():
        raise ValueError("non-finite values in slice")
    p = float(np.percentile(img, 99.5))
    if p <= 0:
        return None
    brain = img > 0.05 * p
    if brain.sum() < 0.01 * img.size:
        return None
    h, w = img.shape
    s = max(h, w); top, left = (s - h) // 2, (s - w) // 2

    def pad(a):
        o = np.zeros((s, s), a.dtype); o[top:top + h, left:left + w] = a; return o

    raw = cv2.resize(pad(img), (shared.SIZE, shared.SIZE), interpolation=cv2.INTER_LINEAR)
    bm = cv2.resize(pad(brain.astype(np.uint8)), (shared.SIZE, shared.SIZE), interpolation=cv2.INTER_NEAREST)
    if bm.sum() == 0:
        return None
    return {"raw": raw, "brain": bm}


def _prep_u(job):
    out = []
    for pos, kind, r in job:
        try:
            img, tum = shared.get_figshare(r) if kind == "fig" else shared.get_raw(pd.Series(r))
            s = stage1_uncropped(img, tum)
        except ValueError:
            s = None
        out.append((pos, None if s is None else (s["raw"], s["brain"])))
    return out


def prepare_u(items, workers=4, chunk=48, label=""):
    jobs = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    n = len(items)
    raw = np.zeros((n, shared.SIZE, shared.SIZE), np.float32); br = np.zeros((n, shared.SIZE, shared.SIZE), np.uint8)
    keys, k, t0 = [], 0, time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j, res in enumerate(pool.map(_prep_u, jobs)):
            for pos, v in res:
                if v is not None:
                    raw[k], br[k] = v; keys.append(pos); k += 1
            if j % 25 == 0 or j == len(jobs) - 1:
                d = min((j + 1) * chunk, n); el = (time.time() - t0) / 60
                print(f"  prepare uncropped {label}: {d}/{n} slices | elapsed {el:.1f} min | left about {el / d * (n - d):.1f} min", flush=True)
    return raw[:k], br[:k], np.array(keys)


def part_c(ext, itl, rng, runs_paths, workers, work, check=True):
    pp, sm = shared.load_partitions()
    s_all = ext.rows
    r1 = s_all[(s_all.setting == 1) & (s_all["class"] >= 0)]
    rawE, brE, kE = prepare_u([(int(i), "ext", r) for i, r in zip(r1.index, r1.to_dict("records"))], workers, label="external Setting 1")
    rawF, brF, kF = prepare_u([(int(i), "fig", f) for i, f in zip(sm.index, sm.file)], workers, label="Figshare")
    fpos = {int(k): j for j, k in enumerate(kF)}
    print(f"prepared uncropped: external {len(kE)}, Figshare {len(kF)}", flush=True)
    dsE = EX.ExtDS(rawE, brE)
    er = s_all.loc[kE]; codesE = {}
    for coh in COHORT_CLASS:
        m = (er.cohort == coh).to_numpy(); codesE[coh] = (np.flatnonzero(m),) + pd.factorize(er.pkey[m])
    ext_vals = {coh: [] for coh in COHORT_CLASS}
    int_vals = {c: {f: [] for f in range(5)} for c in COHORT_CLASS.values()}
    t0 = time.time()
    for n_, r in enumerate(CN):
        arch, fold = r.rsplit("_", 2)[0], int(r.rsplit("_", 2)[1][1:])
        m = LK._load(arch, runs_paths[r]); m.eval()
        lg = TL.predict_logits(m, dsE, bs=64, workers=2, fp32=True).numpy().astype(np.float64)
        rows_f = np.array([int(x) for x in itl.fold[fold]["rows"]])
        keep = np.array([i for i, x in enumerate(rows_f) if int(x) in fpos])
        dsF = EX.ExtDS(rawF[[fpos[int(rows_f[i])] for i in keep]], brF[[fpos[int(rows_f[i])] for i in keep]])
        lf = TL.predict_logits(m, dsF, bs=64, workers=2, fp32=True).numpy().astype(np.float64)
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        P = AN.softmax(lf, 1.0)
        F_ = itl.fold[fold]
        codes_k = F_["codes"][keep]
        # patients whose every slice was kept keep their code; recode to be safe
        cd, un = pd.factorize(codes_k)
        pb, _ = AN.agg(P, cd, len(un))
        cls_p = pd.Series(F_["slice_cls"][keep]).groupby(cd).first().to_numpy()
        for c in COHORT_CLASS.values():
            int_vals[c][fold].append((pb.argmax(1) == cls_p)[cls_p == c])
        for coh, c in COHORT_CLASS.items():
            idx, cd2, un2 = codesE[coh]
            Pe = AN.softmax(lg[idx], 1.0)
            pbe, _ = AN.agg(Pe, cd2, len(un2))
            ext_vals[coh].append(pbe.argmax(1) == c)
        print(f"  uncropped {n_ + 1}/{len(CN)} {r} | elapsed {(time.time() - t0) / 60:.1f} min", flush=True)
    ev = {coh: (np.mean(v, 0), int(len(codesE[coh][0]))) for coh, v in ext_vals.items()}
    rows = []
    for coh, c in COHORT_CLASS.items():
        iv = np.concatenate([np.mean(int_vals[c][f], 0) for f in range(5) if int_vals[c][f]])
        e_, ns = ev[coh]
        d, lo, hi, p = AN.boot_delta(iv, e_, rng)
        em, elo, ehi = AN.ci_mean(e_, rng); im, ilo, ihi = AN.ci_mean(iv, rng)
        rows.append({"variant": "uncropped (no brain-box crop)", "cohort": coh, "class": CLS[c], "n_ext_patients": len(e_), "n_ext_slices": ns, "n_int_patients": len(iv),
                     "d_int": im, "d_int_lo": ilo, "d_int_hi": ihi, "d_ext": em, "d_ext_lo": elo, "d_ext_hi": ehi, "delta_d": d, "delta_lo": lo, "delta_hi": hi, "p": p})
    df = pd.DataFrame(rows); df["p_holm"] = AN.holm(df.p.to_numpy())
    return df


# ---------------------------------------------------------------- run
def run_sensitivity(expected_lock_sha256, root="/kaggle/input", work="/kaggle/working", workers=4, seed=2026, parts="ABC", strict=True):
    t0 = time.time(); out = f"{work}/sens"; os.makedirs(out, exist_ok=True)
    names = CN
    mp = AN.find_one(root, "lock_manifest.json")
    man, runs = EX.verify_lock(expected_lock_sha256, root, mp, need=names if (strict and "C" in parts) else ())
    ext = AN.External(root); itl = AN.Internal(root)
    assert ext.rec["lock_manifest_sha256"] == expected_lock_sha256 and itl.rec["lock_manifest_sha256"] == expected_lock_sha256
    print("lock", expected_lock_sha256[:12], "| external record", ext.sha_record[:12], "| internal record", itl.sha_record[:12], flush=True)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    rng = np.random.default_rng(seed)
    done = {}
    for tag, fn, fname in (("A", lambda: part_a(ext, itl, rng), "s1_spacing_12mm.csv"),
                           ("B", lambda: part_b(ext, itl, rng, root), "s2_brats_edema.csv"),
                           ("C", lambda: part_c(ext, itl, rng, runs, workers, work), "s3_uncropped.csv")):
        if tag not in parts:
            continue
        try:
            df = fn(); df.to_csv(f"{out}/{fname}", index=False); done[tag] = True
            print(f"\n===== {fname} ====="); print(df.round(4).to_string(index=False), flush=True)
        except Exception:
            done[tag] = False
            print(f"\nPART {tag} FAILED. Send this log.\n" + traceback.format_exc(), flush=True)
    rec = {"lock_manifest_sha256": expected_lock_sha256, "external_record_sha256": ext.sha_record, "internal_record_sha256": itl.sha_record, "parts_ok": done,
           "settings": {"seed": seed, "runs": CN}, "interpretations": INTERPRETATIONS,
           "files_sha256": {f: LK.sha_file(f"{out}/{f}") for f in sorted(os.listdir(out)) if f.endswith(".csv")},
           "finished_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    rp = f"{out}/sens_record.json"; json.dump(rec, open(rp, "w"), indent=1, sort_keys=True)
    print("\nSENS RECORD SHA-256:", LK.sha_file(rp)); print(f"sensitivity minutes {(time.time() - t0) / 60:.1f}")
    return all(done.values())
