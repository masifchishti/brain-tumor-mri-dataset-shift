"""explain3.py version 1. EXPLORATORY analysis x6 (not registered), added after the registered A18 result and the exploratory x5 result were seen.
Question: do the models read the tumor itself or the tissue around it? For every tumor slice the same models score four versions of the slice:
  full          the slice as scored before
  tumor_removed the tumor pixels inside the brain set to the background value (-3): context only
  tumor_only    everything except the tumor pixels set to the background value: tumor only
  control_only  everything except one control region set to the background value. The control region is the tumor shape moved to another place in the brain
                (same rules as x5: at least 90% of the shape inside the brain, at most 10% overlapping the tumor, fixed seed per slice). It tells how much
                a region of this size and shape can carry by itself, so tumor_only is judged against control_only and not against nothing.
Reported per cohort and per class-matched Figshare group: slice-level accuracy and mean probability of the true class for each version, and patient-level accuracy
(mean probability over the slices and the models of the architecture), with patient bootstrap intervals (2,000 resamples, descriptive).
Scope: all Figshare held-out slices (each scored by the model of its own fold) and all Setting 1 external slices with a tumor mask inside the brain.
Models: seed 42 of each fold of ConvNeXt-Tiny and ResNet-50 (as in A18). Forward passes only. Nothing is trained or tuned.
Writes /kaggle/working/explain3/*.csv. Per-model tables are written first, so a failure in the summary never loses the scoring work."""
import os, json, time, glob, shutil, traceback
import numpy as np, pandas as pd, torch
import shared, trainlib as TL, lock as LK, external as EX, analysis as AN
import explain as E
import explain2 as E2

ARCHS = E.ARCHS
VARS = ("full", "tumor_removed", "tumor_only", "control_only")
INTERPRETATIONS = [
    "x6 is exploratory and was added after the registered A18 result and the exploratory x5 result were seen. A18 and x5 are reported unchanged beside it.",
    "Versions: full; tumor_removed (tumor pixels inside the brain set to -3); tumor_only (all pixels except the tumor set to -3); control_only (all pixels except one control region set to -3). The control region is the tumor shape moved to another place in the brain by the x5 rules, seed from the slice number. A slice with no control region has no control_only value.",
    "Only slices whose tumor mask has pixels inside the brain are used, and every version is compared on exactly those slices.",
    "Slice-level accuracy: share of slices of a group predicted as the true class, averaged over the models of the architecture. Patient-level accuracy: per patient the mean probability over its slices and over the models of the architecture; the patient is correct when the highest mean probability is the true class.",
    "Uncertainty: patient bootstrap of 2,000 resamples. Intervals are descriptive. External cohorts hold one class each, so accuracy is the share predicted as that class.",
    "Models explained: seed 42 of each fold for ConvNeXt-Tiny and ResNet-50 (10 runs). Each Figshare held-out slice is scored by the model of its own fold, each external slice by the five fold models of the architecture.",
]
PCOLS = [f"p_{v}_{k}" for v in VARS for k in range(3)]


def _variants(x, br, tb, ctrl):
    """x: (224,224) float32 input slice (background -3), br brain bool, tb tumor-in-brain bool, ctrl bool or None. Returns the four versions."""
    bg = np.float32(shared.BG)
    full = x
    rem = np.where(tb, bg, x).astype(np.float32)
    only = np.where(tb, x, bg).astype(np.float32)
    con = None if ctrl is None else np.where(ctrl, x, bg).astype(np.float32)
    return full, rem, only, con


def score_slices3(model, X, B, T, idx, sid, dev, tag, bs=16):
    """Returns a DataFrame (probabilities of the four versions, NaN where a version does not exist) and the logits of the full version."""
    rows, logits_full = [], []
    for s0 in range(0, len(idx), bs):
        ii = idx[s0:s0 + bs]
        imgs, owner = [], []
        for q, i in enumerate(ii):
            br = B[i] > 0; tb = (T[i] > 0) & br
            rng = np.random.default_rng(int(sid[s0 + q]) + 17)
            cm = E2._ctrl_masks(tb, br, rng, k=1) if tb.any() else []
            vs = _variants(X[i], br, tb, cm[0] if cm else None)
            for v, a in zip(VARS, vs):
                if a is not None and (v == "full" or tb.any()):
                    imgs.append(shared.to_input(a)); owner.append((q, v))
        x = torch.from_numpy(np.stack(imgs)).to(dev)
        with torch.no_grad():
            lg = model(x).float()
        pr = torch.softmax(lg, 1).cpu().numpy().astype(np.float64); lgn = lg.cpu().numpy()
        recs = [dict() for _ in ii]
        for (q, v), p, l in zip(owner, pr, lgn):
            for k in range(3):
                recs[q][f"p_{v}_{k}"] = float(p[k])
            if v == "full":
                recs[q]["_lg"] = l
        for q, i in enumerate(ii):
            r = recs[q]; logits_full.append(r.pop("_lg"))
            r["slice"] = int(sid[s0 + q]); r["tumor_px"] = int(((T[i] > 0) & (B[i] > 0)).sum())
            for c in PCOLS:
                r.setdefault(c, np.nan)
            rows.append(r)
        if (s0 // bs) % 60 == 0:
            print(f"    {tag}: {min(s0 + bs, len(idx))}/{len(idx)} slices", flush=True)
    return pd.DataFrame(rows), np.stack(logits_full)


def clean3(D):
    D = D.copy()
    for c in PCOLS + ["tumor_px", "slice", "fold", "true_class"]:
        D[c] = pd.to_numeric(D[c], errors="coerce").astype(float)
    return D


def _boot_mean(vals, rng, B=E.BOOT):
    n = len(vals)
    if n == 0:
        return np.nan, np.nan, np.nan
    pick = rng.integers(0, n, (B, n))
    m = vals[pick].mean(1)
    return float(vals.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def make_tables3(D, out, rng):
    D = clean3(D)
    D = D[(D.tumor_px > 0)].copy()
    r1, r2 = [], []
    for arch in ARCHS:
        Da = D[D.arch == arch]
        for src in sorted(Da.source.unique()):
            d = Da[Da.source == src]
            d = d[d[[f"p_{v}_0" for v in VARS]].notna().all(axis=1)].copy()   # every version must exist; compared on exactly the same slices
            if d.empty:
                continue
            tc = d.true_class.astype(int).to_numpy()
            rowv = {"arch": arch, "source": src}
            P = {v: d[[f"p_{v}_{k}" for k in range(3)]].to_numpy() for v in VARS}
            d = d.assign(**{f"corr_{v}": (P[v].argmax(1) == tc).astype(float) for v in VARS}, **{f"ptrue_{v}": P[v][np.arange(len(d)), tc] for v in VARS})
            g = d.groupby(["patient", "slice"]).agg(**{f"corr_{v}": (f"corr_{v}", "mean") for v in VARS}, **{f"ptrue_{v}": (f"ptrue_{v}", "mean") for v in VARS}).reset_index()
            codes, uniq = pd.factorize(g.patient); one = np.ones(len(g))
            row = {"arch": arch, "source": src, "slices": len(g), "patients": len(uniq)}
            for v in VARS:
                a, lo, hi, _ = E.boot_ratio(g[f"corr_{v}"].to_numpy(float), one, codes, len(uniq), rng)
                p, lp, hp, _ = E.boot_ratio(g[f"ptrue_{v}"].to_numpy(float), one, codes, len(uniq), rng)
                row.update({f"slice_acc_{v}": a, f"lo_{v}": lo, f"hi_{v}": hi, f"mean_p_true_{v}": p})
            r1.append(row)
            # patient level: mean probability over slices and models
            pm = d.assign(**{f"q_{v}_{k}": P[v][:, k] for v in VARS for k in range(3)}).groupby("patient")[[f"q_{v}_{k}" for v in VARS for k in range(3)]].mean()
            ptc = d.groupby("patient").true_class.first().astype(int).reindex(pm.index).to_numpy()
            prow = {"arch": arch, "source": src, "patients": len(pm)}
            for v in VARS:
                pred = pm[[f"q_{v}_{k}" for k in range(3)]].to_numpy().argmax(1)
                m, lo, hi = _boot_mean((pred == ptc).astype(float), rng)
                prow.update({f"patient_acc_{v}": m, f"plo_{v}": lo, f"phi_{v}": hi})
            r2.append(prow)
    t1, t2 = pd.DataFrame(r1), pd.DataFrame(r2)
    t1.to_csv(f"{out}/x6a_slice_level.csv", index=False); t2.to_csv(f"{out}/x6b_patient_level.csv", index=False)
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 60)
    for nm_, t in (("x6a_slice_level", t1), ("x6b_patient_level", t2)):
        print(f"\n===== {nm_} ====="); print(t.round(3).to_string(index=False))
    return t1, t2


def finish3(D, out, expected, ext, itl, names, seed, t0):
    D = clean3(D)
    D.to_csv(f"{out}/x6_slice_scores.csv", index=False)
    ok = True
    try:
        make_tables3(D, out, np.random.default_rng(seed))
    except Exception:
        ok = False
        print("\nSUMMARY FAILED. The per-model tables are saved. Send this log.\n" + traceback.format_exc(), flush=True)
    rec = {"lock_manifest_sha256": expected, "external_record_sha256": ext.sha_record, "internal_record_sha256": itl.sha_record, "models": names,
           "settings": {"boot": E.BOOT, "n_control_shapes": 1, "seed": seed}, "summary_ok": ok, "interpretations": INTERPRETATIONS,
           "part_files_sha256": {f"part_{n}.csv": LK.sha_file(f"{out}/part_{n}.csv") for n in names},
           "files_sha256": {f: LK.sha_file(f"{out}/{f}") for f in sorted(os.listdir(out)) if f.endswith(".csv") and not f.startswith("part_")},
           "finished_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    rp = f"{out}/explain3_record.json"; json.dump(rec, open(rp, "w"), indent=1, sort_keys=True)
    print("\nEXPLAIN3 RECORD SHA-256:", LK.sha_file(rp)); print(f"explain3 minutes {(time.time() - t0) / 60:.1f}")
    return ok


def run_x6(expected_lock_sha256, root="/kaggle/input", work="/kaggle/working", workers=4, seed=18, bs=16, check=True, strict=True):
    t0 = time.time(); out = f"{work}/explain3"; os.makedirs(out, exist_ok=True)
    dev = TL.DEV
    names = [f"{a}_f{f}_s42" for a in ARCHS for f in range(5)]
    mp = AN.find_one(root, "lock_manifest.json")
    man, runs = EX.verify_lock(expected_lock_sha256, root, mp, need=names if strict else ())
    names = [n for n in names if n in runs]
    assert names, "no model found"
    ext = AN.External(root); itl = AN.Internal(root)
    assert ext.rec["lock_manifest_sha256"] == expected_lock_sha256 and itl.rec["lock_manifest_sha256"] == expected_lock_sha256
    pp, sm = shared.load_partitions()
    print("lock", expected_lock_sha256[:12], "| external record", ext.sha_record[:12], "| internal record", itl.sha_record[:12], "| models", len(names), "| device", dev, flush=True)
    Xf, Bf, Tf, kf = E.prepare([(int(i), "fig", f) for i, f in zip(sm.index, sm.file)], workers, label="Figshare")
    fpos = {int(k): j for j, k in enumerate(kf)}
    r1 = ext.rows[(ext.rows.setting == 1) & (ext.rows["class"] >= 0)]
    Xe, Be, Te, ke = E.prepare([(int(i), "ext", r) for i, r in zip(r1.index, r1.to_dict("records"))], workers, label="external Setting 1")
    mainpos = {int(p): j for j, p in enumerate(ext.pos["main"])}
    print(f"prepared: Figshare {len(kf)}, external {len(ke)} slices", flush=True)
    allp = []
    for nm in names:
        arch, fold = nm.rsplit("_", 2)[0], int(nm.rsplit("_", 2)[1][1:])
        part = f"{out}/part_{nm}.csv"
        if os.path.exists(part):
            allp.append(pd.read_csv(part)); print(f"  {nm}: kept", flush=True); continue
        model = LK._load(arch, runs[nm]); model.eval()
        rows_f = [int(r) for r in itl.fold[fold]["rows"]]
        idx_f = np.array([fpos[r] for r in rows_f]); sid_f = np.array(rows_f)
        df_f, lg_f = score_slices3(model, Xf, Bf, Tf, idx_f, sid_f, dev, f"{nm} Figshare", bs)
        if check:
            d = np.abs(lg_f - itl.logits(nm)[:len(lg_f)]).max()
            assert d < 2e-3, f"{nm}: Figshare logits differ from the saved scoring by {d}. STOP and send this output."
        lab = sm.label.to_numpy()[sid_f] - 1
        df_f["source"] = [E.GROUPS_FIG[int(c)] for c in lab]; df_f["patient"] = "Figshare|" + sm.patient.to_numpy()[sid_f]; df_f["true_class"] = lab
        pos_e = np.array([int(k) for k in ke])
        df_e, lg_e = score_slices3(model, Xe, Be, Te, np.arange(len(ke)), pos_e, dev, f"{nm} external", bs)
        if check:
            saved = ext.logits("main", nm)[[mainpos[int(p)] for p in pos_e]]
            d = np.abs(lg_e - saved).max()
            assert d < 2e-3, f"{nm}: external logits differ from the saved scoring by {d}. STOP and send this output."
        er = ext.rows.loc[pos_e]
        df_e["source"] = er.cohort.to_numpy(); df_e["patient"] = er.pkey.to_numpy(); df_e["true_class"] = er["class"].to_numpy()
        d_ = pd.concat([df_f, df_e], ignore_index=True)
        d_["run"], d_["arch"], d_["fold"] = nm, arch, fold
        d_ = clean3(d_)
        d_.to_csv(part, index=False); allp.append(d_)
        print(f"  scored {nm} | elapsed {(time.time() - t0) / 60:.1f} min", flush=True)
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()
    D = pd.concat(allp, ignore_index=True)
    return finish3(D, out, expected_lock_sha256, ext, itl, names, seed, t0)
