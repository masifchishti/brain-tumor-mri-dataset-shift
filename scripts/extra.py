"""extra.py version 1. Three exploratory checks that read the saved model outputs (no model is trained or scored here) and one
data check that prepares a small random sample of slices (no model). All are labeled exploratory; none changes a model, a threshold
or a registered result. Requires analysis.py (same folder).
x1: what the locked models predict on TUMOR-FREE slices of each source (a source-only signal: there is no tumor to classify).
x2: how much the patient accuracy varies between runs (between folds and between seeds), external and internal.
x3: a pipeline check: geometry and brightness statistics of processed slices, class-matched (Figshare vs the external cohort),
    plus a private picture of processed slices. The picture must not be shared or posted (licences)."""
import os, json, time
import numpy as np, pandas as pd
import shared, lock as LK, analysis as AN

CLS, COH, CN, DEPLOY = AN.CLS, AN.COHORT_CLASS, AN.CN, AN.DEPLOY


def x1_tumor_free(ext):
    s = ext.sub("main")
    t2 = s[(s.setting == 2) & (s["class"] >= 0)].sort_values(["pkey", "z"])
    dz = t2.groupby("pkey").z.diff().dropna(); need = 2 * float(dz[dz > 0].median())
    tz = s[(s.setting == 2) & s.has_tumor].groupby("pkey").z.apply(np.array).to_dict()
    cand = s[(s.setting == 2) & (~s.has_tumor) & (s["class"] >= 0)]
    far = np.array([(len(tz.get(k, [])) == 0) or (np.abs(np.asarray(tz[k]) - z).min() >= need - 1e-9) for k, z in zip(cand.pkey, cand.z)], bool)
    free = cand.index[far].to_numpy()
    groups = []
    for coh in COH:
        groups.append((coh, "tumor-free slices, at least two grid steps from tumor", free[(s.cohort.iloc[free] == coh).to_numpy()]))
        groups.append((coh, "tumor slices, Setting 1 (for comparison)", np.flatnonzero(((s.setting == 1) & (s.cohort == coh) & (s["class"] >= 0)).to_numpy())))
    groups.append(("Gazi", "tumor-free subjects (12), all slices", np.flatnonzero((s.group == "tumor-free subject").to_numpy())))
    rows = []
    for coh, name, ii in groups:
        if len(ii) == 0:
            continue
        sh, mc = [], []
        for r in CN:
            if not ext.has("main", r):
                continue
            L = ext.logits("main", r)[ii]; P = AN.softmax(L)
            sh.append(np.bincount(L.argmax(1), minlength=3) / len(ii)); mc.append(P.max(1).mean())
        sh = np.array(sh)
        row = {"cohort": coh, "group": name, "slices": int(len(ii)), "runs": len(sh), "mean_max_softmax": float(np.mean(mc))}
        for k in range(3):
            row[f"predicted_{CLS[k]}_mean"] = float(sh[:, k].mean()); row[f"predicted_{CLS[k]}_SD_over_runs"] = float(sh[:, k].std(ddof=1)) if len(sh) > 1 else np.nan
        rows.append(row)
    df = pd.DataFrame(rows); df.attrs["grid_step"] = need / 2
    return df


def x2_spread(ext, itl):
    rows = []
    for coh, c in COH.items():
        idx, codes, pat, _ = ext.sel("main", 1, coh)
        ea = np.array([(ext.patmean("main", 1, r, 1.0, coh)[0].argmax(1) == c).mean() for r in CN])
        ia = []
        for r in CN:
            F_ = itl.fold[itl.fold_of(r)]; m = F_["cls"] == c
            ia.append((itl.patmean(r).argmax(1) == F_["cls"])[m].mean())
        ia = np.array(ia)
        for side, a in (("external (Setting 1)", ea), ("internal (held-out Figshare)", ia)):
            M = a.reshape(5, 3)
            rows.append({"cohort": coh, "class": CLS[c], "side": side, "runs": len(a), "mean": a.mean(), "SD_all_runs": a.std(ddof=1), "min": a.min(), "max": a.max(),
                         "SD_between_fold_means": M.mean(1).std(ddof=1), "mean_SD_between_seeds_within_fold": M.std(1, ddof=1).mean()})
        dep = (ext.patmean("main", 1, DEPLOY, 1.0, coh)[0].argmax(1) == c).mean()
        rows.append({"cohort": coh, "class": CLS[c], "side": "deployment model alone (one run)", "runs": 1, "mean": float(dep)})
    return pd.DataFrame(rows)


def _stats(img, tum):
    s = shared.stage1(img, tum)
    if s is None or s["tumor"] is None or s["tumor"].sum() == 0:
        return None
    ys, xs = np.nonzero(s["tumor"])
    return s, {"brain_share_of_frame": float(s["brain"].mean()), "tumor_share_of_frame": float(s["tumor"].mean()),
               "tumor_centroid_x": float(xs.mean() / shared.SIZE), "tumor_centroid_y": float(ys.mean() / shared.SIZE),
               "tumor_bbox_width_over_height": float((xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1))}


def x3_geometry(ext, work, n=200, seed=11, shown=6):
    rng = np.random.default_rng(seed); sm = shared.load_partitions()[1]
    samples = {}
    for lab, name in ((1, "meningioma"), (2, "glioma"), (3, "pituitary")):
        files = sm[sm.label == lab].file.to_numpy()
        take = rng.choice(files, size=min(n, len(files)), replace=False)
        samples[f"Figshare {name}"] = [("fig", f) for f in take]
    r1 = ext.rows[(ext.rows.setting == 1) & (ext.rows["class"] >= 0)]
    for coh in COH:
        sub = r1[r1.cohort == coh]; pick = rng.choice(sub.index.to_numpy(), size=min(n, len(sub)), replace=False)
        samples[f"{coh} {CLS[COH[coh]]}"] = [("ext", ext.rows.loc[i].to_dict()) for i in pick]
    out, keep = [], {}
    for g, items in samples.items():
        recs = []
        for kind, it in items:
            img, tum = shared.get_figshare(it) if kind == "fig" else shared.get_raw(pd.Series(it))
            res = _stats(img, tum)
            if res is not None:
                recs.append(res[1])
                if len(keep.setdefault(g, [])) < shown:
                    keep[g].append(res[0])
        d = pd.DataFrame(recs)
        row = {"group": g, "slices": len(d)}
        for c in d.columns:
            row[c + "_mean"] = float(d[c].mean()); row[c + "_SD"] = float(d[c].std(ddof=1))
        out.append(row)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        order = ["Figshare meningioma", "BraTS meningioma", "Figshare glioma", "Gazi glioma", "Figshare pituitary", "UCL pituitary"]
        fig, ax = plt.subplots(len(order), shown, figsize=(shown * 1.6, len(order) * 1.7))
        for i, g in enumerate(order):
            for j in range(shown):
                a = ax[i, j]; a.axis("off")
                if j < len(keep.get(g, [])):
                    s = keep[g][j]; a.imshow(shared.eval_item(s["raw"], s["brain"]), cmap="gray", vmin=-3, vmax=6)
                    a.contour(s["tumor"], levels=[0.5], colors="r", linewidths=0.6)
                if j == 0:
                    a.set_title(g, fontsize=7, loc="left")
        fig.suptitle("Processed slices (red = tumor mask). PRIVATE: do not share or post (data licences).", fontsize=8)
        fig.tight_layout(); fig.savefig(f"{work}/x4_processed_slices_PRIVATE.png", dpi=110); plt.close(fig)
    except Exception as e:
        print("picture not made:", type(e).__name__, e)
    return pd.DataFrame(out)


def run_extra(expected_lock_sha256, root="/kaggle/input", work="/kaggle/working", strict=True):
    t0 = time.time(); out = f"{work}/extra"; os.makedirs(out, exist_ok=True)
    mp = AN.find_one(root, "lock_manifest.json"); got = LK.sha_file(mp)
    assert got == expected_lock_sha256, f"LOCK MISMATCH: {got}"
    ext = AN.External(root); itl = AN.Internal(root)
    assert ext.rec["lock_manifest_sha256"] == expected_lock_sha256 and itl.rec["lock_manifest_sha256"] == expected_lock_sha256
    print("lock", got[:12], "| external record", ext.sha_record[:12], "| internal record", itl.sha_record[:12], flush=True)
    tabs = {}

    def keep(name, df, note=""):
        df.to_csv(f"{out}/{name}.csv", index=False); tabs[name] = df
        print(f"\n===== {name} {note}=====", flush=True); print(df.round(4).to_string(index=False), flush=True)

    d1 = x1_tumor_free(ext); keep("x1_predictions_on_tumor_free_slices", d1, f"(exploratory, grid step {d1.attrs['grid_step']}) ")
    keep("x2_run_to_run_spread", x2_spread(ext, itl), "(15 ConvNeXt-Tiny runs: 5 folds x 3 seeds) ")
    keep("x3_pipeline_check_geometry", x3_geometry(ext, out), "(random sample, class-matched, no model) ")
    rec = {"lock_manifest_sha256": got, "external_record_sha256": ext.sha_record, "internal_record_sha256": itl.sha_record,
           "extra_py_sha256": LK.sha_file(os.path.abspath(__file__)), "status": "exploratory, not registered",
           "outputs": {f: LK.sha_file(f"{out}/{f}") for f in sorted(os.listdir(out)) if f.endswith((".csv", ".png"))}, "minutes": round((time.time() - t0) / 60, 2)}
    json.dump(rec, open(f"{out}/extra_record.json", "w"), indent=1, sort_keys=True)
    print("\nEXTRA RECORD SHA-256:", LK.sha_file(f"{out}/extra_record.json")); print(f"extra minutes {(time.time() - t0) / 60:.1f}")
    return tabs
