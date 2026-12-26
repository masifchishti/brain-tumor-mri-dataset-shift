"""explain2.py version 1. EXPLORATORY analysis x5 (not registered). Added after the registered A18 result (notebook 29 and 29b) was seen.
Why: the registered deletion test compares Grad-CAM order with a random PIXEL order. Scattered random pixels may be an unusually harsh reference, so x5 asks the same
question with fairer references, and asks directly whether the models rely on the tumor region. A18 stays the registered result and is never replaced by x5.

x5a  Patch deletion test. Grad-CAM is coarse, so deletion follows 16 x 16 pixel patches (14 x 14 grid) instead of single pixels. Guided order: patches ranked by their mean
     Grad-CAM value. Reference: two random patch orders (fixed seeds), averaged. Same 21 points, same background value, same area-under-curve rule as A18.
x5b  Tumor-removal test. The tumor pixels inside the brain are set to the background value and the drop of the probability of the originally predicted class is measured.
     Control: the same tumor shape moved to up to three other places inside the brain (at least 90% of the moved shape inside the brain, at most 10% overlapping the tumor),
     fixed seeds per slice. Paired difference = drop for the tumor minus drop for the control. A positive difference means the model depends on the tumor region
     more than on an equal area of other brain tissue.
Subsets by a fixed rule written before running: Figshare held-out slices with an even slice number, external Setting 1 slices whose manifest position is divisible by 4.
Models: seed 42 of each fold of ConvNeXt-Tiny and ResNet-50, as in A18. Nothing is trained or tuned. Uncertainty: patient bootstrap, 2,000 resamples, descriptive intervals.
Writes /kaggle/working/explain2/*.csv. The per-model tables are written first, so a failure in the summary never loses the explaining work."""
import os, json, time, glob, shutil, traceback
import numpy as np, pandas as pd, torch, torch.nn.functional as F
import shared, trainlib as TL, lock as LK, external as EX, analysis as AN
import explain as E

PATCH, NCTRL, TRIES = 16, 3, 80
FIG_EVERY, EXT_EVERY = 2, 4
ARCHS, STEPS = E.ARCHS, E.STEPS
NUM = ["auc_patch_guided", "auc_patch_random", "tumor_px", "p_orig", "drop_tumor", "drop_ctrl", "n_ctrl", "ctrl_area_ratio", "slice", "fold", "pred", "true_class"]
INTERPRETATIONS = [
    "x5 is exploratory and was added after the registered A18 result was seen. A18 is reported unchanged beside it.",
    "Patch deletion: patch score = mean Grad-CAM value of the 16 x 16 patch (maps upsampled to 224 x 224 as in A18); patches are removed in order of score, in steps of 5% of the brain pixels (a step may end inside a patch, ties inside a patch follow raster order). Reference: mean of two random patch orders, seeds from the slice number.",
    "Tumor removal: tumor pixels inside the brain are set to the background value (-3). Probability drop = probability of the originally predicted class before minus after. Control = the same tumor shape shifted to other places (up to 3, at least 90% of the shape inside the brain, at most 10% overlapping the tumor); the drop for the control is the mean over the accepted shifts; a slice with no accepted shift has no control and is left out of the paired difference.",
    "Subsets: Figshare slices with even slice number; external Setting 1 slices with manifest position divisible by 4. Each Figshare slice is explained by the model of its own fold, each external slice by all fold models of the architecture.",
    "Uncertainty: patient bootstrap of 2,000 resamples after averaging slice values over the models of an architecture. Intervals are descriptive. No claim is made that x5 replaces A18.",
]


def _ctrl_masks(tb, brain, rng, k=NCTRL, tries=TRIES):
    """tb, brain: bool arrays (H,W). Returns a list of up to k boolean masks: the tumor shape moved elsewhere (rules in the module text)."""
    ys, xs = np.nonzero(tb)
    n = len(ys)
    H, W = tb.shape
    out = []
    if n == 0:
        return out
    for _ in range(tries):
        dy = int(rng.integers(-ys.min(), H - ys.max())); dx = int(rng.integers(-xs.min(), W - xs.max()))
        if dy == 0 and dx == 0:
            continue
        y2, x2 = ys + dy, xs + dx
        if brain[y2, x2].mean() < 0.9 or tb[y2, x2].mean() > 0.1:
            continue
        m = np.zeros_like(tb); m[y2, x2] = True; m &= brain
        out.append(m)
        if len(out) == k:
            break
    return out


def _patch_map(score_patch):
    """(14,14) tensor -> (224,224) tensor, every pixel carries its patch value."""
    return score_patch.repeat_interleave(PATCH, 0).repeat_interleave(PATCH, 1)


def explain_slices2(model, arch, X, B, T, idx, sid, dev, tag, bs=8):
    """idx: positions in X; sid: slice numbers used for seeds. Returns a DataFrame with numeric columns and the logits of the Grad-CAM forward pass."""
    rows, logits = [], []
    S = shared.SIZE
    g = S // PATCH
    for s0 in range(0, len(idx), bs):
        ii = idx[s0:s0 + bs]
        x = torch.from_numpy(np.stack([shared.to_input(X[i]) for i in ii])).to(dev)
        lg, pred, cam = E.gradcam(model, arch, x)
        logits.append(lg.cpu().numpy())
        for q, i in enumerate(ii):
            b = torch.from_numpy(B[i]).to(dev); br = B[i] > 0
            x2 = torch.from_numpy(X[i]).to(dev); pq = int(pred[q])
            # x5a patch deletion
            ps = F.avg_pool2d(cam[q][None, None], PATCH)[0, 0]
            guided = E.deletion_auc(model, x2, b, _patch_map(ps), pq, dev)
            rnd = []
            for k in range(2):
                gen = torch.Generator(device="cpu").manual_seed(int(sid[s0 + q]) * 7 + k + 1)
                rs = _patch_map(torch.rand(g, g, generator=gen).to(dev))
                rnd.append(E.deletion_auc(model, x2, b, rs, pq, dev))
            # x5b tumor removal
            tb = (T[i] > 0) & br
            ntb = int(tb.sum()); p0 = np.nan; dt = np.nan; dc = np.nan; nc = 0; ar = np.nan
            if ntb > 0:
                rng = np.random.default_rng(int(sid[s0 + q]) + 17)
                ctrl = _ctrl_masks(tb, br, rng)
                variants = [torch.zeros(S, S, dtype=torch.bool, device=dev), torch.from_numpy(tb).to(dev)] + [torch.from_numpy(m).to(dev) for m in ctrl]
                xs = torch.stack([torch.where(m, torch.full_like(x2, shared.BG), x2) for m in variants])[:, None].expand(-1, 3, -1, -1).contiguous()
                with torch.no_grad():
                    p = torch.softmax(model(xs).float(), 1)[:, pq].cpu().numpy().astype(np.float64)
                p0 = float(p[0]); dt = float(p0 - p[1]); nc = len(ctrl)
                if nc:
                    dc = float(np.mean(p0 - p[2:])); ar = float(np.mean([m.sum() for m in ctrl]) / ntb)
            rows.append({"slice": int(sid[s0 + q]), "pred": pq, "auc_patch_guided": guided, "auc_patch_random": float(np.mean(rnd)), "tumor_px": ntb,
                         "p_orig": p0, "drop_tumor": dt, "drop_ctrl": dc, "n_ctrl": nc, "ctrl_area_ratio": ar})
        if (s0 // bs) % 40 == 0:
            print(f"    {tag}: {min(s0 + bs, len(idx))}/{len(idx)} slices", flush=True)
    return pd.DataFrame(rows), np.concatenate(logits)


def clean(D):
    D = D.copy()
    for c in NUM:
        D[c] = pd.to_numeric(D[c], errors="coerce").astype(float)
    D["correct"] = D["pred"] == D["true_class"]
    return D


def _grp(Da, src, cols):
    d = Da[Da.source == src]
    return d.groupby(["patient", "slice"]).agg(**{c: (c, "mean") for c in cols}).reset_index()


def make_tables2(D, out, rng):
    D = clean(D)
    r1, r2, r3 = [], [], []
    for arch in ARCHS:
        Da = D[D.arch == arch]
        if Da.empty:
            continue
        for src in sorted(Da.source.unique()):
            g = _grp(Da, src, ["auc_patch_guided", "auc_patch_random"]).dropna()
            c, u = pd.factorize(g.patient); one = np.ones(len(g))
            eg, lg_, hg, _ = E.boot_ratio(g.auc_patch_guided.to_numpy(float), one, c, len(u), rng)
            er, lr, hr, _ = E.boot_ratio(g.auc_patch_random.to_numpy(float), one, c, len(u), rng)
            ed, ld, hd, _ = E.boot_ratio((g.auc_patch_guided - g.auc_patch_random).to_numpy(float), one, c, len(u), rng)
            r1.append({"arch": arch, "source": src, "slices": len(g), "patients": len(u), "patch_deletion_auc_gradcam": eg, "lo_g": lg_, "hi_g": hg,
                       "patch_deletion_auc_random": er, "lo_r": lr, "hi_r": hr, "paired_difference_gradcam_minus_random": ed, "lo_d": ld, "hi_d": hd})
            t = _grp(Da, src, ["drop_tumor", "drop_ctrl", "p_orig"]).dropna()
            if len(t):
                c, u = pd.factorize(t.patient); one = np.ones(len(t))
                a, la, ha, _ = E.boot_ratio(t.drop_tumor.to_numpy(float), one, c, len(u), rng)
                b, lb, hb, _ = E.boot_ratio(t.drop_ctrl.to_numpy(float), one, c, len(u), rng)
                d, ld2, hd2, _ = E.boot_ratio((t.drop_tumor - t.drop_ctrl).to_numpy(float), one, c, len(u), rng)
                r2.append({"arch": arch, "source": src, "slices": len(t), "patients": len(u), "mean_p_original": float(t.p_orig.mean()), "drop_tumor_removed": a, "lo_t": la, "hi_t": ha,
                           "drop_control_region": b, "lo_c": lb, "hi_c": hb, "paired_difference_tumor_minus_control": d, "lo_d": ld2, "hi_d": hd2})
        for coh, fs in (("BraTS", "Figshare meningioma"), ("Gazi", "Figshare glioma"), ("UCL", "Figshare pituitary")):
            res = {}
            for key, s in (("e", coh), ("f", fs)):
                t = _grp(Da, s, ["drop_tumor", "drop_ctrl"]).dropna()
                if t.empty:
                    break
                c, u = pd.factorize(t.patient)
                res[key] = E.boot_ratio((t.drop_tumor - t.drop_ctrl).to_numpy(float), np.ones(len(t)), c, len(u), rng)
            if len(res) == 2:
                dif = res["e"][3] - res["f"][3]
                r3.append({"arch": arch, "cohort": coh, "paired_difference_external": res["e"][0], "paired_difference_figshare_same_class": res["f"][0],
                           "difference": res["e"][0] - res["f"][0], "lo": np.percentile(dif, 2.5), "hi": np.percentile(dif, 97.5)})
    t1, t2, t3 = pd.DataFrame(r1), pd.DataFrame(r2), pd.DataFrame(r3)
    t1.to_csv(f"{out}/x5a_patch_deletion.csv", index=False); t2.to_csv(f"{out}/x5b_tumor_removal.csv", index=False); t3.to_csv(f"{out}/x5c_tumor_dependence_external_vs_figshare.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    for nm_, t in (("x5a_patch_deletion", t1), ("x5b_tumor_removal", t2), ("x5c_tumor_dependence_external_vs_figshare", t3)):
        print(f"\n===== {nm_} ====="); print(t.round(4).to_string(index=False))
    return t1, t2, t3


def finish(D, out, expected, ext, itl, names, seed, t0):
    D = clean(D)
    D.to_csv(f"{out}/x5_slice_scores.csv", index=False)
    ok = True
    try:
        make_tables2(D, out, np.random.default_rng(seed))
    except Exception:
        ok = False
        print("\nSUMMARY FAILED. The per-model tables are saved. Send this log.\n" + traceback.format_exc(), flush=True)
    rec = {"lock_manifest_sha256": expected, "external_record_sha256": ext.sha_record, "internal_record_sha256": itl.sha_record, "models": names,
           "settings": {"boot": E.BOOT, "steps": STEPS, "patch": PATCH, "n_control_shapes": NCTRL, "figshare_every": FIG_EVERY, "external_every": EXT_EVERY, "seed": seed},
           "summary_ok": ok, "interpretations": INTERPRETATIONS,
           "part_files_sha256": {f"part_{n}.csv": LK.sha_file(f"{out}/part_{n}.csv") for n in names},
           "files_sha256": {f: LK.sha_file(f"{out}/{f}") for f in sorted(os.listdir(out)) if f.endswith(".csv") and not f.startswith("part_")},
           "finished_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    rp = f"{out}/explain2_record.json"; json.dump(rec, open(rp, "w"), indent=1, sort_keys=True)
    print("\nEXPLAIN2 RECORD SHA-256:", LK.sha_file(rp)); print(f"explain2 minutes {(time.time() - t0) / 60:.1f}")
    return ok


def run_x5(expected_lock_sha256, root="/kaggle/input", work="/kaggle/working", workers=4, seed=18, bs=8, check=True, strict=True):
    t0 = time.time(); out = f"{work}/explain2"; os.makedirs(out, exist_ok=True)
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
    Xf, Bf, Tf, kf = E.prepare([(int(i), "fig", f) for i, f in zip(sm.index, sm.file) if int(i) % FIG_EVERY == 0], workers, label="Figshare subset")
    fpos = {int(k): j for j, k in enumerate(kf)}
    r1 = ext.rows[(ext.rows.setting == 1) & (ext.rows["class"] >= 0)]
    sel = [(int(i), "ext", r) for i, r in zip(r1.index, r1.to_dict("records")) if int(i) % EXT_EVERY == 0]
    Xe, Be, Te, ke = E.prepare(sel, workers, label="external subset")
    mainpos = {int(p): j for j, p in enumerate(ext.pos["main"])}
    print(f"prepared: Figshare {len(kf)}, external {len(ke)} slices", flush=True)
    allp = []
    for nm in names:
        arch, fold = nm.rsplit("_", 2)[0], int(nm.rsplit("_", 2)[1][1:])
        part = f"{out}/part_{nm}.csv"
        if os.path.exists(part):
            allp.append(pd.read_csv(part)); print(f"  {nm}: kept", flush=True); continue
        model = LK._load(arch, runs[nm]); model.eval()
        for p in model.parameters():
            p.requires_grad_(True)
        rows_f = [int(r) for r in itl.fold[fold]["rows"]]
        keep = [j for j, r in enumerate(rows_f) if r in fpos]
        idx_f = np.array([fpos[rows_f[j]] for j in keep]); sid_f = np.array([rows_f[j] for j in keep])
        df_f, lg_f = explain_slices2(model, arch, Xf, Bf, Tf, idx_f, sid_f, dev, f"{nm} Figshare", bs)
        if check:
            d = np.abs(lg_f - itl.logits(nm)[np.array(keep)]).max()
            assert d < 2e-3, f"{nm}: Figshare logits differ from the saved scoring by {d}. STOP and send this output."
        lab = sm.label.to_numpy()[sid_f] - 1
        df_f["source"] = [E.GROUPS_FIG[int(c)] for c in lab]; df_f["patient"] = "Figshare|" + sm.patient.to_numpy()[sid_f]; df_f["true_class"] = lab
        pos_e = np.array([int(k) for k in ke])
        df_e, lg_e = explain_slices2(model, arch, Xe, Be, Te, np.arange(len(ke)), pos_e, dev, f"{nm} external", bs)
        if check:
            saved = ext.logits("main", nm)[[mainpos[int(p)] for p in pos_e]]
            d = np.abs(lg_e - saved).max()
            assert d < 2e-3, f"{nm}: external logits differ from the saved scoring by {d}. STOP and send this output."
        er = ext.rows.loc[pos_e]
        df_e["source"] = er.cohort.to_numpy(); df_e["patient"] = er.pkey.to_numpy(); df_e["true_class"] = er["class"].to_numpy()
        d_ = pd.concat([df_f, df_e], ignore_index=True)
        d_["run"], d_["arch"], d_["fold"] = nm, arch, fold
        d_ = clean(d_)
        d_.to_csv(part, index=False); allp.append(d_)
        print(f"  explained {nm} | elapsed {(time.time() - t0) / 60:.1f} min", flush=True)
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()
    D = pd.concat(allp, ignore_index=True)
    return finish(D, out, expected_lock_sha256, ext, itl, names, seed, t0)


def summarize_x5(expected_lock_sha256, root="/kaggle/input", work="/kaggle/working", seed=18):
    """Rebuilds the tables from saved per-model tables (found anywhere under root) without explaining again."""
    t0 = time.time(); out = f"{work}/explain2"; os.makedirs(out, exist_ok=True)
    names = [f"{a}_f{f}_s42" for a in ARCHS for f in range(5)]
    found = {os.path.basename(p): p for p in sorted(glob.glob(f"{root}/**/explain2/part_*_s42.csv", recursive=True))}
    missing = [n for n in names if f"part_{n}.csv" not in found]
    assert not missing, f"part files not found for {missing}"
    mp = AN.find_one(root, "lock_manifest.json")
    EX.verify_lock(expected_lock_sha256, root, mp, need=())
    ext = AN.External(root); itl = AN.Internal(root)
    for n in names:
        shutil.copy(found[f"part_{n}.csv"], f"{out}/part_{n}.csv")
    D = pd.concat([pd.read_csv(f"{out}/part_{n}.csv") for n in names], ignore_index=True)
    return finish(D, out, expected_lock_sha256, ext, itl, names, seed, t0)
