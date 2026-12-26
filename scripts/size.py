"""size.py version 1. Registered analysis A12: is the external drop explained by tumor size?
No model is trained or scored here. It prepares the Setting 1 external slices and all Figshare slices with the registered image
preparation (A10) only to measure the tumor share of the processed frame, then reads the saved model outputs.
Size bins use the 33rd and 67th percentiles of the tumor share among deployment-fit Figshare slices (A12).
Each external cohort is compared with Figshare held-out patients of the SAME class in a logistic model of slice correctness on
log tumor size and source (Figshare = 0, external = 1), patient bootstrap (2,000 resamples). Correctness of a slice is the share of the
15 ConvNeXt-Tiny runs that classify it correctly (for Figshare, the 3 runs of its fold). Writes /kaggle/working/size/*.csv."""
import os, json, time
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import shared, lock as LK, analysis as AN

CLS, COH, CN = AN.CLS, AN.COHORT_CLASS, AN.CN
BOOT = 2000


def _share(job):
    out = []
    for pos, kind, r in job:
        try:
            img, tum = shared.get_figshare(r) if kind == "fig" else shared.get_raw(pd.Series(r))
            s = shared.stage1(img, tum)
            v = np.nan if (s is None or s["tumor"] is None) else float(s["tumor"].mean())
        except ValueError:
            v = np.nan
        out.append((pos, v))
    return out


def tumor_shares(ext, sm, workers=4, chunk=48):
    jobs_src = [(int(i), "fig", f) for i, f in zip(sm.index, sm.file)]
    r1 = ext.rows[(ext.rows.setting == 1) & (ext.rows["class"] >= 0)]
    jobs_src += [(int(i), "ext", r) for i, r in zip(r1.index, r1.to_dict("records"))]
    jobs = [jobs_src[i:i + chunk] for i in range(0, len(jobs_src), chunk)]
    fig, ex_ = np.full(len(sm), np.nan), np.full(len(ext.rows), np.nan)
    t0 = time.time(); n_ = len(jobs_src)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, res in enumerate(pool.map(_share, jobs)):
            for (pos, kind, _), (p2, v) in zip(jobs[k], res):
                (fig if kind == "fig" else ex_)[pos] = v
            if k % 25 == 0 or k == len(jobs) - 1:
                d = min((k + 1) * chunk, n_); el = (time.time() - t0) / 60
                print(f"  tumor size {d}/{n_} slices | elapsed {el:.1f} min | left about {el / d * (n_ - d):.1f} min", flush=True)
    return fig, ex_


def irls(X, y, iters=30):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = np.clip(X @ b, -30, 30); p = 1 / (1 + np.exp(-eta)); w = np.clip(p * (1 - p), 1e-8, None)
        z = eta + (y - p) / w
        A = X.T @ (X * w[:, None]) + 1e-8 * np.eye(X.shape[1])
        nb = np.linalg.solve(A, X.T @ (w * z))
        if np.max(np.abs(nb - b)) < 1e-9:
            b = nb; break
        b = nb
    return b


def _boot_groups(codes, rng):
    """Resample patients with replacement; returns the concatenated slice indices."""
    order = np.argsort(codes, kind="stable"); sc = codes[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sc)) + 1]; ends = np.r_[starts[1:], len(sc)]
    pick = rng.integers(0, len(starts), len(starts))
    return np.concatenate([order[starts[i]:ends[i]] for i in pick])


def run_size(expected_lock_sha256, root="/kaggle/input", work="/kaggle/working", strict=True, seed=12, workers=4):
    t0 = time.time(); out = f"{work}/size"; os.makedirs(out, exist_ok=True); rng = np.random.default_rng(seed)
    mp = AN.find_one(root, "lock_manifest.json"); got = LK.sha_file(mp); assert got == expected_lock_sha256, f"LOCK MISMATCH {got}"
    ext = AN.External(root); itl = AN.Internal(root)
    assert ext.rec["lock_manifest_sha256"] == expected_lock_sha256 and itl.rec["lock_manifest_sha256"] == expected_lock_sha256
    sm = shared.load_partitions()[1]
    print("lock", got[:12], "| external record", ext.sha_record[:12], "| internal record", itl.sha_record[:12], flush=True)
    fig_sz, ext_sz = tumor_shares(ext, sm, workers)
    pd.DataFrame({"figshare_slice_row": sm.index, "tumor_share": fig_sz}).to_csv(f"{out}/figshare_tumor_share.csv", index=False)
    pd.DataFrame({"external_row": np.flatnonzero(~np.isnan(ext_sz)), "tumor_share": ext_sz[~np.isnan(ext_sz)]}).to_csv(f"{out}/external_setting1_tumor_share.csv", index=False)
    fit = (sm.deploy == "fit").to_numpy() & ~np.isnan(fig_sz)
    cuts = [float(np.percentile(fig_sz[fit], 33)), float(np.percentile(fig_sz[fit], 67))]
    print("A12 cut points (tumor share of the processed frame, deployment-fit Figshare slices):", [round(c, 6) for c in cuts], "slices:", int(fit.sum()), flush=True)
    binof = lambda v: np.where(v < cuts[0], "small", np.where(v < cuts[1], "medium", "large"))

    # slice correctness
    fig_ok = np.full(len(sm), np.nan)  # mean over the 3 runs of the slice's fold
    for f in range(5):
        F_ = itl.fold[f]; rr = [r for r in CN if itl.fold_of(r) == f and itl.has(r)]
        if rr:
            cor = np.mean([(itl.logits(r).argmax(1) == F_["slice_cls"]) for r in rr], 0); fig_ok[F_["rows"]] = cor
    fig_pat = sm.patient.to_numpy(); fig_cls = sm.label.to_numpy() - 1
    rows_b, rows_g, rows_s = [], [], []
    for coh, c in COH.items():
        idx, codes, pat, sub = ext.sel("main", 1, coh)
        rowpos = ext.pos["main"][idx]          # manifest positions of the selected slices
        e_ok = np.mean([(ext.logits("main", r)[idx].argmax(1) == c) for r in CN if ext.has("main", r)], 0)
        e_sz = ext_sz[rowpos]; e_pat = sub.pkey.to_numpy()
        m_f = (fig_cls == c) & ~np.isnan(fig_ok) & ~np.isnan(fig_sz); m_e = ~np.isnan(e_sz)
        fy, fs, fp = fig_ok[m_f], fig_sz[m_f], fig_pat[m_f]; ey, es, ep = e_ok[m_e], e_sz[m_e], e_pat[m_e]
        zf, ze = int((fs == 0).sum()), int((es == 0).sum())      # tumor too small to survive the resize to 224: share is exactly 0
        rows_s += [{"cohort": coh, "source": "Figshare held-out", "slices": int(m_f.sum()), "median_tumor_share": float(np.median(fs)), "q25": float(np.percentile(fs, 25)), "q75": float(np.percentile(fs, 75)), "slices_with_zero_share": zf},
                   {"cohort": coh, "source": "external Setting 1", "slices": int(m_e.sum()), "median_tumor_share": float(np.median(es)), "q25": float(np.percentile(es, 25)), "q75": float(np.percentile(es, 75)), "slices_with_zero_share": ze, "slices_without_measurable_tumor": int((~m_e).sum())}]
        for b in ("small", "medium", "large", "all"):
            sel_f = np.ones(len(fs), bool) if b == "all" else (binof(fs) == b); sel_e = np.ones(len(es), bool) if b == "all" else (binof(es) == b)
            rows_b.append({"cohort": coh, "class": CLS[c], "size_bin": b, "figshare_slices": int(sel_f.sum()), "figshare_slice_accuracy": float(fy[sel_f].mean()) if sel_f.any() else np.nan,
                           "external_slices": int(sel_e.sum()), "external_slice_accuracy": float(ey[sel_e].mean()) if sel_e.any() else np.nan})
        # logistic: correctness ~ log size + source (slices with a share of exactly 0 have no log size: kept in the bins above, left out of the model and counted)
        kf, ke = fs > 0, es > 0
        fy, fs, fp, ey, es, ep = fy[kf], fs[kf], fp[kf], ey[ke], es[ke], ep[ke]
        X = np.r_[np.c_[np.ones(len(fs)), np.log(fs), np.zeros(len(fs))], np.c_[np.ones(len(es)), np.log(es), np.ones(len(es))]]; y = np.r_[fy, ey]
        b = irls(X, y); ref = np.log(np.median(fs))
        adj = lambda bb: (1 / (1 + np.exp(-(bb[0] + bb[1] * ref))), 1 / (1 + np.exp(-(bb[0] + bb[1] * ref + bb[2]))))
        cf, ce = pd.factorize(fp)[0], pd.factorize(ep)[0]
        bs, ad = [], []
        for _ in range(BOOT):
            i1 = _boot_groups(cf, rng); i2 = _boot_groups(ce, rng)
            Xb = np.r_[np.c_[np.ones(len(i1)), np.log(fs[i1]), np.zeros(len(i1))], np.c_[np.ones(len(i2)), np.log(es[i2]), np.ones(len(i2))]]
            bb = irls(Xb, np.r_[fy[i1], ey[i2]]); bs.append(bb); ad.append(adj(bb)[1] - adj(bb)[0])
        bs, ad = np.array(bs), np.array(ad); a0, a1 = adj(b)
        p = min(1.0, 2 * (1 + min((bs[:, 2] <= 0).sum(), (bs[:, 2] >= 0).sum())) / (BOOT + 1))
        rows_g.append({"cohort": coh, "class": CLS[c], "slices_figshare_in_model": len(fs), "slices_external_in_model": len(es), "zero_share_left_out_figshare": zf, "zero_share_left_out_external": ze, "coef_log_size": b[1], "coef_log_size_lo": np.percentile(bs[:, 1], 2.5), "coef_log_size_hi": np.percentile(bs[:, 1], 97.5),
                       "coef_source_external": b[2], "coef_source_lo": np.percentile(bs[:, 2], 2.5), "coef_source_hi": np.percentile(bs[:, 2], 97.5), "odds_ratio_external": float(np.exp(b[2])),
                       "p_descriptive": p, "adjusted_accuracy_figshare_at_median_size": float(a0), "adjusted_accuracy_external_at_median_size": float(a1),
                       "adjusted_difference_external_minus_figshare": float(a1 - a0), "adj_diff_lo": np.percentile(ad, 2.5), "adj_diff_hi": np.percentile(ad, 97.5),
                       "unadjusted_difference": float(ey.mean() - fy.mean())})
    tabs = {"s1_slice_accuracy_by_tumor_size_bin": pd.DataFrame(rows_b), "s2_source_effect_adjusted_for_size": pd.DataFrame(rows_g), "s3_tumor_size_summary": pd.DataFrame(rows_s)}
    for k, df in tabs.items():
        df.to_csv(f"{out}/{k}.csv", index=False); print(f"\n===== {k} =====", flush=True); print(df.round(4).to_string(index=False), flush=True)
    rec = {"lock_manifest_sha256": got, "external_record_sha256": ext.sha_record, "internal_record_sha256": itl.sha_record, "size_py_sha256": LK.sha_file(os.path.abspath(__file__)),
           "A12_cut_points": cuts, "bootstrap": BOOT, "seed": seed, "outputs": {f: LK.sha_file(f"{out}/{f}") for f in sorted(os.listdir(out)) if f.endswith(".csv")}, "minutes": round((time.time() - t0) / 60, 2)}
    json.dump(rec, open(f"{out}/size_record.json", "w"), indent=1, sort_keys=True)
    print("\nSIZE RECORD SHA-256:", LK.sha_file(f"{out}/size_record.json")); print(f"size minutes {(time.time() - t0) / 60:.1f}")
    return tabs
