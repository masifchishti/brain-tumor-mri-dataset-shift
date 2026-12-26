"""explain.py version 2 (version 1 plus clean, make_tables and reuse_parts; the explanation code is unchanged). Registered analysis A18: explanation scores from Grad-CAM on the last convolutional stage.
Localization: pointing game (the strongest Grad-CAM point of the predicted class lies inside the tumor mask).
Faithfulness: deletion test (brain pixels set to the background value -3 in order of Grad-CAM value, in steps of 5% of the brain pixels;
area under the curve of the predicted-class probability against the share removed; a lower area means a more faithful map).
Scope (A18): all Setting 1 tumor slices of every external cohort, and the Figshare held-out test patients. Nothing is tuned and no model is trained.
Models: the ConvNeXt-Tiny and ResNet-50 runs with seed 42 of the five folds (the pre-set seed), each fold model explaining the slices it was scored on.
It first verifies the lock manifest, the scripts, the data and every model file, then the scoring records. Writes /kaggle/working/explain/*.csv."""
import os, json, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from concurrent.futures import ProcessPoolExecutor
import shared, trainlib as TL, lock as LK, external as EX, analysis as AN

BOOT, STEPS, RND_EVERY = 2000, 21, 4          # 21 points = 0%, 5%, ..., 100% of the brain pixels removed; random-order reference on every 4th slice
ARCHS = ("convnext_tiny", "resnet50")
GROUPS_FIG = {0: "Figshare meningioma", 1: "Figshare glioma", 2: "Figshare pituitary"}
INTERPRETATIONS = [
    "Models explained: seed 42 of each fold for ConvNeXt-Tiny and ResNet-50 (10 runs). Each Figshare held-out slice is explained by the model of its own fold, each external slice by all five fold models of the architecture.",
    "Grad-CAM target: the class the model predicts for the slice (the deletion test also follows the predicted class). Layer: last stage of ConvNeXt-Tiny, layer4 of ResNet-50.",
    "Pointing game: the maximum of the Grad-CAM map upsampled bilinearly to 224 x 224, over the whole frame. A map that is zero everywhere counts as a miss and is reported. Slices whose tumor mask is empty after resizing are left out and counted.",
    "Chance reference: the mean share of brain pixels that lie inside the tumor mask (a random brain point hits the tumor with this probability). It is computed from masks only.",
    "Deletion: 21 points, trapezoid area over the removed share 0 to 1, full precision. The random-order reference removes the same pixels in a random order (fixed seeds) on every 4th slice of each group, and the paired difference guided minus random is reported.",
    "Uncertainty: patient bootstrap, 2,000 resamples. Slice values are averaged over the models of an architecture before the bootstrap. No test of significance is registered for A18; intervals are descriptive.",
]


def _prep(job):
    out = []
    for pos, kind, r in job:
        try:
            img, tum = shared.get_figshare(r) if kind == "fig" else shared.get_raw(pd.Series(r))
            s = shared.stage1(img, tum)
        except ValueError:
            s = None
        if s is None or s["tumor"] is None:
            out.append((pos, None)); continue
        out.append((pos, (shared.eval_item(s["raw"], s["brain"]), s["brain"], s["tumor"])))
    return out


def prepare(items, workers=4, chunk=48, label=""):
    """items: list of (key, kind, record). Returns x (n,224,224) float32, brain, tumor (uint8) and the keys of valid slices."""
    jobs = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    n = len(items)
    X = np.zeros((n, shared.SIZE, shared.SIZE), np.float32); B = np.zeros((n, shared.SIZE, shared.SIZE), np.uint8); T = np.zeros_like(B)
    keys, k, t0 = [], 0, time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j, res in enumerate(pool.map(_prep, jobs)):
            for pos, v in res:
                if v is not None:
                    X[k], B[k], T[k] = v; keys.append(pos); k += 1
            if j % 25 == 0 or j == len(jobs) - 1:
                d = min((j + 1) * chunk, n); el = (time.time() - t0) / 60
                print(f"  prepare {label}: {d}/{n} slices | elapsed {el:.1f} min | left about {el / d * (n - d):.1f} min", flush=True)
    return X[:k], B[:k], T[:k], np.array(keys)


def target_layer(model, arch):
    return model.stages[-1] if arch == "convnext_tiny" else model.layer4


def gradcam(model, arch, x):
    """x: (b,3,224,224) on the device. Returns logits (b,3), predicted class (b), Grad-CAM maps (b,224,224) for the predicted class."""
    acts = {}
    h = target_layer(model, arch).register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    try:
        with torch.enable_grad():
            lg = model(x)
            pred = lg.argmax(1)
            score = lg.gather(1, pred[:, None]).sum()
            g = torch.autograd.grad(score, acts["a"])[0]
    finally:
        h.remove()
    a = acts["a"].detach()
    cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(shared.SIZE, shared.SIZE), mode="bilinear", align_corners=False)[:, 0]
    return lg.detach(), pred.detach(), cam.detach()


def deletion_auc(model, x2d, brain, order_score, pred, dev):
    """x2d, brain, order_score: tensors (224,224) on the device. Returns the area under the predicted-class probability curve."""
    b = brain.bool()
    n = int(b.sum())
    rank = torch.full((shared.SIZE, shared.SIZE), float("inf"), device=dev)
    sc = order_score[b]
    order = torch.argsort(-sc, stable=True)
    r = torch.empty(n, device=dev); r[order] = torch.arange(n, device=dev, dtype=torch.float32)
    rank[b] = r
    thr = torch.round(torch.linspace(0, 1, STEPS, device=dev) * n)
    mask = rank[None] < thr[:, None, None]
    xs = torch.where(mask, torch.full_like(x2d, shared.BG)[None], x2d[None])
    xs = xs[:, None].expand(-1, 3, -1, -1)
    with torch.no_grad():
        p = torch.softmax(model(xs.contiguous()).float(), 1)[:, pred]
    p = p.cpu().numpy().astype(np.float64)
    return float(np.sum((p[1:] + p[:-1]) / 2 * np.diff(np.linspace(0, 1, STEPS))))


def explain_slices(model, arch, X, B, T, idx, dev, tag, bs=8):
    """Runs Grad-CAM, pointing game and deletion tests on the slices idx. Returns a DataFrame and the logits."""
    rows, logits = [], []
    for s0 in range(0, len(idx), bs):
        ii = idx[s0:s0 + bs]
        x = torch.from_numpy(np.stack([shared.to_input(X[i]) for i in ii])).to(dev)
        lg, pred, cam = gradcam(model, arch, x)
        logits.append(lg.cpu().numpy())
        for q, i in enumerate(ii):
            b = torch.from_numpy(B[i]).to(dev); t = T[i] > 0; br = B[i] > 0
            c = cam[q]; zero = bool(c.max() <= 0)
            y, xx = np.unravel_index(int(torch.argmax(c).item()), c.shape)
            tum_n = int(t.sum())
            hit = bool(t[y, xx]) if tum_n and not zero else False
            x2 = torch.from_numpy(X[i]).to(dev)
            auc_g = deletion_auc(model, x2, b, c, int(pred[q]), dev)
            auc_r = np.nan
            if int(i) % RND_EVERY == 0:
                g = torch.Generator(device="cpu").manual_seed(int(i) + 1)
                rs = torch.rand(shared.SIZE * shared.SIZE, generator=g).reshape(shared.SIZE, shared.SIZE).to(dev)
                auc_r = deletion_auc(model, x2, b, rs, int(pred[q]), dev)
            rows.append({"slice": int(i), "pred": int(pred[q]), "cam_zero": zero, "tumor_px": tum_n, "hit": hit if tum_n else np.nan,
                         "tumor_share_of_brain": float((t & br).sum() / max(br.sum(), 1)), "auc_guided": auc_g, "auc_random": auc_r})
        if (s0 // bs) % 40 == 0:
            print(f"    {tag}: {min(s0 + bs, len(idx))}/{len(idx)} slices", flush=True)
    return pd.DataFrame(rows), np.concatenate(logits)


def boot_ratio(num, den, codes, ncodes, rng, B=BOOT):
    """Patient bootstrap of sum(num)/sum(den) over slices, resampling patients."""
    sn = np.bincount(codes, weights=num, minlength=ncodes); sd = np.bincount(codes, weights=den, minlength=ncodes)
    est = sn.sum() / max(sd.sum(), 1e-12)
    pick = rng.integers(0, ncodes, (B, ncodes))
    bs = sn[pick].sum(1) / np.clip(sd[pick].sum(1), 1e-12, None)
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5), bs


def clean(D):
    """Makes the slice table numeric. hit is True, False or empty (no tumor mask after resizing); an object column broke the first summary."""
    D = D.copy()
    D["hit"] = D["hit"].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}).astype(float)
    for c in ("cam_zero", "correct"):
        D[c] = D[c].map({True: True, False: False, "True": True, "False": False}).astype(bool)
    for c in ("tumor_px", "pred", "true_class", "slice", "fold"):
        D[c] = D[c].astype(int)
    for c in ("tumor_share_of_brain", "auc_guided", "auc_random"):
        D[c] = D[c].astype(float)
    return D


def make_tables(D, out, rng):
    D = clean(D)
    # tables: slice values averaged over the models of an architecture, then a patient bootstrap
    rows1, rows2, rows3 = [], [], []
    for arch in ARCHS:
        Da = D[D.arch == arch]
        if Da.empty:
            continue
        for src in ["BraTS", "Gazi", "UCL"] + list(GROUPS_FIG.values()):
            d = Da[Da.source == src]
            if d.empty:
                continue
            g = d.groupby(["patient", "slice"]).agg(hit=("hit", "mean"), cz=("cam_zero", "mean"), corr=("correct", "mean"), tsb=("tumor_share_of_brain", "first"),
                                                    ag=("auc_guided", "mean"), ar=("auc_random", "mean"), n_models=("run", "nunique"), has_t=("tumor_px", lambda s: (s > 0).all())).reset_index()
            gm = g[g.has_t]
            codes, uniq = pd.factorize(gm.patient)
            e, lo, hi, _ = boot_ratio(gm.hit.to_numpy(), np.ones(len(gm)), codes, len(uniq), rng)
            ch, _, _, _ = boot_ratio(gm.tsb.to_numpy(), np.ones(len(gm)), codes, len(uniq), rng)
            e1, l1, h1, _ = boot_ratio((gm.hit * gm["corr"]).to_numpy(), gm["corr"].to_numpy(), codes, len(uniq), rng)           # weighted by the share of models correct
            e0, l0, h0, _ = boot_ratio((gm.hit * (1 - gm["corr"])).to_numpy(), (1 - gm["corr"]).to_numpy(), codes, len(uniq), rng)
            rows1.append({"arch": arch, "source": src, "slices": len(gm), "patients": len(uniq), "slices_without_tumor_mask": int((~g.has_t).sum()), "pointing_game": e, "lo": lo, "hi": hi,
                          "chance_reference": ch, "pointing_when_correct": e1, "lo_correct": l1, "hi_correct": h1, "pointing_when_wrong": e0, "lo_wrong": l0, "hi_wrong": h0,
                          "share_zero_maps": float(g.cz.mean()), "share_correct": float(g["corr"].mean())})
            gd = g.dropna(subset=["ar"]); c2, u2 = pd.factorize(gd.patient)
            if len(gd):
                eg, lg_, hg, _ = boot_ratio(gd.ag.to_numpy(), np.ones(len(gd)), c2, len(u2), rng)
                er_, lr, hr, _ = boot_ratio(gd.ar.to_numpy(), np.ones(len(gd)), c2, len(u2), rng)
                ed, ld, hd, _ = boot_ratio((gd.ag - gd.ar).to_numpy(), np.ones(len(gd)), c2, len(u2), rng)
                rows2.append({"arch": arch, "source": src, "slices_in_reference": len(gd), "deletion_auc_gradcam": eg, "lo_g": lg_, "hi_g": hg, "deletion_auc_random": er_, "lo_r": lr, "hi_r": hr,
                              "paired_difference_gradcam_minus_random": ed, "lo_d": ld, "hi_d": hd})
        # external minus Figshare held-out of the same class (independent patient bootstraps)
        for coh, fs in (("BraTS", "Figshare meningioma"), ("Gazi", "Figshare glioma"), ("UCL", "Figshare pituitary")):
            a_, b_ = [r for r in rows1 if r["arch"] == arch and r["source"] == coh], [r for r in rows1 if r["arch"] == arch and r["source"] == fs]
            if not a_ or not b_:
                continue
            sub = {}
            for key, s in (("e", coh), ("f", fs)):
                d = Da[Da.source == s].groupby(["patient", "slice"]).agg(hit=("hit", "mean"), has_t=("tumor_px", lambda x: (x > 0).all())).reset_index()
                d = d[d.has_t]; c_, u_ = pd.factorize(d.patient); sub[key] = (d.hit.to_numpy(), c_, len(u_))
            be = boot_ratio(sub["e"][0], np.ones(len(sub["e"][0])), sub["e"][1], sub["e"][2], rng)
            bf = boot_ratio(sub["f"][0], np.ones(len(sub["f"][0])), sub["f"][1], sub["f"][2], rng)
            dif = be[3] - bf[3]
            rows3.append({"arch": arch, "cohort": coh, "pointing_external": be[0], "pointing_figshare_same_class": bf[0], "difference": be[0] - bf[0],
                          "lo": np.percentile(dif, 2.5), "hi": np.percentile(dif, 97.5)})
    t1, t2, t3 = pd.DataFrame(rows1), pd.DataFrame(rows2), pd.DataFrame(rows3)
    t1.to_csv(f"{out}/a1_pointing_game.csv", index=False); t2.to_csv(f"{out}/a2_deletion_test.csv", index=False); t3.to_csv(f"{out}/a3_pointing_external_vs_figshare.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    for nm_, t in (("a1_pointing_game", t1), ("a2_deletion_test", t2), ("a3_pointing_external_vs_figshare", t3)):
        print(f"\n===== {nm_} ====="); print(t.round(4).to_string(index=False))
    return t1, t2, t3


def run_explain(expected_lock_sha256, root="/kaggle/input", work="/kaggle/working", strict=True, workers=4, seed=18, bs=8, check=True):
    t0 = time.time(); out = f"{work}/explain"; os.makedirs(out, exist_ok=True); rng = np.random.default_rng(seed)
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

    # ---- data: Figshare (every slice is a held-out test slice of exactly one fold) and Setting 1 external tumor slices
    Xf, Bf, Tf, kf = prepare([(int(i), "fig", f) for i, f in zip(sm.index, sm.file)], workers, label="Figshare")
    fpos = {int(k): j for j, k in enumerate(kf)}
    r1 = ext.rows[(ext.rows.setting == 1) & (ext.rows["class"] >= 0)]
    Xe, Be, Te, ke = prepare([(int(i), "ext", r) for i, r in zip(r1.index, r1.to_dict("records"))], workers, label="external Setting 1")
    epos = {int(k): j for j, k in enumerate(ke)}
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
        # Figshare held-out slices of this fold
        rows_f = itl.fold[fold]["rows"]; idx_f = np.array([fpos[int(r)] for r in rows_f])
        df_f, lg_f = explain_slices(model, arch, Xf, Bf, Tf, idx_f, dev, f"{nm} Figshare", bs)
        if check:
            d = np.abs(lg_f - itl.logits(nm)[:len(lg_f)]).max()
            assert d < 2e-3, f"{nm}: Figshare logits differ from the saved scoring by {d}. STOP and send this output."
        df_f["source"] = [GROUPS_FIG[int(c)] for c in sm.label.to_numpy()[rows_f] - 1]
        df_f["patient"] = "Figshare|" + sm.patient.to_numpy()[rows_f]; df_f["true_class"] = sm.label.to_numpy()[rows_f] - 1
        # external slices: the model of this fold
        pos_e = np.array([int(k) for k in ke]); idx_e = np.arange(len(ke))
        df_e, lg_e = explain_slices(model, arch, Xe, Be, Te, idx_e, dev, f"{nm} external", bs)
        if check:
            saved = ext.logits("main", nm)[[mainpos[int(p)] for p in pos_e]]
            d = np.abs(lg_e - saved).max()
            assert d < 2e-3, f"{nm}: external logits differ from the saved scoring by {d}. STOP and send this output."
        er = ext.rows.loc[pos_e]
        df_e["source"] = er.cohort.to_numpy(); df_e["patient"] = er.pkey.to_numpy(); df_e["true_class"] = er["class"].to_numpy()
        df_f["slice"] = df_f["slice"]; df_e["slice"] = pos_e
        d_ = pd.concat([df_f, df_e], ignore_index=True)
        d_["run"], d_["arch"], d_["fold"] = nm, arch, fold
        d_["correct"] = d_.pred == d_.true_class
        d_.to_csv(part, index=False); allp.append(d_)
        print(f"  explained {nm} | elapsed {(time.time() - t0) / 60:.1f} min", flush=True)
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()
    D = pd.concat(allp, ignore_index=True)
    D.to_csv(f"{out}/a18_slice_scores.csv", index=False)

    make_tables(D, out, rng)

    # ---- private example picture: fixed positions, not chosen by looking
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        nm = names[0]; arch, fold = nm.rsplit("_", 2)[0], int(nm.rsplit("_", 2)[1][1:])
        model = LK._load(arch, runs[nm]); model.eval()
        srcs = ["BraTS", "Gazi", "UCL", "Figshare pituitary"]
        fig, ax = plt.subplots(len(srcs), 3, figsize=(7.5, 2.4 * len(srcs)))
        for r_, s in enumerate(srcs):
            if s.startswith("Figshare"):
                cand = [j for j in itl.fold[fold]["rows"] if sm.label.iloc[j] == 3]; ids = [fpos[int(cand[q])] for q in np.linspace(0, len(cand) - 1, 3).astype(int)]; XX, BB, TT = Xf, Bf, Tf
            else:
                cand = [j for j, k in enumerate(ke) if ext.rows.cohort.iloc[int(k)] == s]; ids = [cand[q] for q in np.linspace(0, len(cand) - 1, 3).astype(int)]; XX, BB, TT = Xe, Be, Te
            for c_, i in enumerate(ids):
                x = torch.from_numpy(shared.to_input(XX[i]))[None].to(dev)
                lg, pr, cam = gradcam(model, arch, x); cm = cam[0].cpu().numpy(); cm = cm / max(cm.max(), 1e-9)
                ax[r_, c_].imshow(XX[i], cmap="gray"); ax[r_, c_].imshow(cm, cmap="jet", alpha=0.35); ax[r_, c_].contour(TT[i] > 0, levels=[0.5], colors="white", linewidths=0.8)
                ax[r_, c_].set_title(f"{s}, predicted {['men', 'gli', 'pit'][int(pr)]}", fontsize=7); ax[r_, c_].axis("off")
        plt.tight_layout(); plt.savefig(f"{out}/a4_gradcam_examples_PRIVATE.png", dpi=110); plt.close(fig)
    except Exception as e:
        print("example picture skipped:", repr(e))

    rec = {"lock_manifest_sha256": expected_lock_sha256, "external_record_sha256": ext.sha_record, "internal_record_sha256": itl.sha_record,
           "models": names, "settings": {"boot": BOOT, "steps": STEPS, "random_reference_every": RND_EVERY, "seed": seed},
           "interpretations": INTERPRETATIONS, "files_sha256": {f: LK.sha_file(f"{out}/{f}") for f in sorted(os.listdir(out)) if f.endswith(".csv") and not f.startswith("part_")},
           "finished_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    rp = f"{out}/explain_record.json"; json.dump(rec, open(rp, "w"), indent=1, sort_keys=True)
    print("\nEXPLAIN RECORD SHA-256:", LK.sha_file(rp)); print(f"explain minutes {(time.time() - t0) / 60:.1f}")
    return True


def reuse_parts(root="/kaggle/input", work="/kaggle/working"):
    """Version 2 helper for notebook 29b. Copies the ten per-model slice tables written by notebook 29 (all ten models were explained there,
    and the run stopped only in the summary step) into the working folder, where run_explain keeps them instead of explaining again."""
    import glob, shutil
    out = f"{work}/explain"; os.makedirs(out, exist_ok=True)
    names = [f"{a}_f{f}_s42" for a in ARCHS for f in range(5)]
    found = {os.path.basename(p): p for p in sorted(glob.glob(f"{root}/**/part_*_s42.csv", recursive=True))}
    missing = [n for n in names if f"part_{n}.csv" not in found]
    assert not missing, f"part files of notebook 29 not found for {missing}. Check that the output of 29_explanations is added as an input."
    for n in names:
        p = found[f"part_{n}.csv"]; d = pd.read_csv(p)
        assert len(d) > 0, f"{n}: empty part file"
        shutil.copy(p, f"{out}/part_{n}.csv"); print(f"  reused {n}: {len(d)} rows, sha {LK.sha_file(p)[:12]}", flush=True)
    return names

