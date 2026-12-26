"""figdata.py version 2 (version 1 plus the brain masks). Saves the pixel data for Figure 8 (example MRI slices and Grad-CAM examples) as one .npz file. No model is trained or scored.
Part A: the same example slices as the private picture of notebook 27 (same seed 11, same sampling rule, first 6 valid slices of each group).
Part B: Grad-CAM examples of the fold 0, seed 42 ConvNeXt-Tiny model, 3 slices per group chosen at evenly spaced positions of the group list
        (a fixed rule, not chosen by looking). Groups: BraTS, Gazi, UCL, Figshare pituitary.
Writes /kaggle/working/figdata/fig8_arrays.npz and fig8_record.json. The drawing is done afterwards from the arrays (no data is changed)."""
import os, json, time
import numpy as np, pandas as pd, torch
import shared, trainlib as TL, lock as LK, external as EX, analysis as AN, extra as XT, explain as EXP

ORDER = ["Figshare meningioma", "BraTS meningioma", "Figshare glioma", "Gazi glioma", "Figshare pituitary", "UCL pituitary"]


def part_a(ext, n=200, seed=11, shown=6):
    rng = np.random.default_rng(seed); sm = shared.load_partitions()[1]
    samples = {}
    for lab, name in ((1, "meningioma"), (2, "glioma"), (3, "pituitary")):
        files = sm[sm.label == lab].file.to_numpy()
        take = rng.choice(files, size=min(n, len(files)), replace=False)
        samples[f"Figshare {name}"] = [("fig", f) for f in take]
    r1 = ext.rows[(ext.rows.setting == 1) & (ext.rows["class"] >= 0)]
    for coh in XT.COH:
        sub = r1[r1.cohort == coh]; pick = rng.choice(sub.index.to_numpy(), size=min(n, len(sub)), replace=False)
        samples[f"{coh} {XT.CLS[XT.COH[coh]]}"] = [("ext", ext.rows.loc[i].to_dict()) for i in pick]
    out = {}
    for g, items in samples.items():
        keep = []
        for kind, it in items:
            if len(keep) >= shown:
                break
            img, tum = shared.get_figshare(it) if kind == "fig" else shared.get_raw(pd.Series(it))
            res = XT._stats(img, tum)
            if res is not None:
                keep.append(res[0])
        out[g] = keep
        print(f"  part A {g}: {len(keep)} slices", flush=True)
    return out


def part_b(ext, itl, sm, root, expected, workers=2):
    nm = "convnext_tiny_f0_s42"; arch, fold = "convnext_tiny", 0
    mp = AN.find_one(root, "lock_manifest.json")
    man, runs = EX.verify_lock(expected, root, mp, need=[nm])
    dev = TL.DEV
    model = LK._load(arch, runs[nm]); model.eval()
    for p in model.parameters():
        p.requires_grad_(True)
    r1 = ext.rows[(ext.rows.setting == 1) & (ext.rows["class"] >= 0)]
    groups = ["BraTS", "Gazi", "UCL", "Figshare pituitary"]
    items, meta = [], []
    for s in groups:
        if s.startswith("Figshare"):
            cand = [int(j) for j in itl.fold[fold]["rows"] if sm.label.iloc[int(j)] == 3]
            pick = [cand[q] for q in np.linspace(0, len(cand) - 1, 3).astype(int)]
            for j in pick:
                items.append((len(items), "fig", sm.file.iloc[j])); meta.append((s, 2))
        else:
            cand = [p for p in range(len(r1)) if r1.cohort.iloc[p] == s]
            pick = [cand[q] for q in np.linspace(0, len(cand) - 1, 3).astype(int)]
            for p in pick:
                items.append((len(items), "ext", r1.iloc[p].to_dict())); meta.append((s, int(r1["class"].iloc[p])))
    X, B, T, keys = EXP.prepare(items, workers=workers, chunk=4, label="Figure 8 examples")
    res = {"X": [], "cam": [], "T": [], "B": [], "pred": [], "prob": [], "group": [], "true_class": []}
    for k, i in enumerate(keys):
        x = torch.from_numpy(shared.to_input(X[k]))[None].to(dev)
        lg, pr, cam = EXP.gradcam(model, arch, x)
        cm = cam[0].cpu().numpy(); cm = cm / max(cm.max(), 1e-9)
        pb = torch.softmax(lg, 1)[0].cpu().numpy()
        res["X"].append(X[k]); res["cam"].append(cm.astype(np.float32)); res["T"].append(T[k]); res["B"].append(B[k]); res["pred"].append(int(pr[0]))
        res["prob"].append(float(pb[int(pr[0])])); res["group"].append(meta[int(i)][0]); res["true_class"].append(meta[int(i)][1])
    return res, nm


def run_figdata(expected_lock_sha256, root="/kaggle/input", work="/kaggle/working"):
    t0 = time.time(); out = f"{work}/figdata"; os.makedirs(out, exist_ok=True)
    mp = AN.find_one(root, "lock_manifest.json"); got = LK.sha_file(mp)
    assert got == expected_lock_sha256, f"LOCK MISMATCH: {got}"
    ext = AN.External(root); itl = AN.Internal(root); pp, sm = shared.load_partitions()
    print("lock", got[:12], "| external record", ext.sha_record[:12], "| internal record", itl.sha_record[:12], flush=True)
    A = part_a(ext)
    arrs = {}
    for gi, g in enumerate(ORDER):
        ks = A.get(g, [])
        arrs[f"a{gi}_img"] = np.stack([shared.eval_item(s["raw"], s["brain"]) for s in ks]).astype(np.float32)
        arrs[f"a{gi}_tumor"] = np.stack([s["tumor"] for s in ks]).astype(np.uint8)
        arrs[f"a{gi}_brain"] = np.stack([s["brain"] for s in ks]).astype(np.uint8)
    B, nm = part_b(ext, itl, sm, root, expected_lock_sha256)
    arrs["b_img"] = np.stack(B["X"]); arrs["b_cam"] = np.stack(B["cam"]); arrs["b_tumor"] = np.stack(B["T"]).astype(np.uint8); arrs["b_brain"] = np.stack(B["B"]).astype(np.uint8)
    arrs["b_pred"] = np.array(B["pred"]); arrs["b_prob"] = np.array(B["prob"]); arrs["b_true"] = np.array(B["true_class"])
    np.savez_compressed(f"{out}/fig8_arrays.npz", **arrs)
    rec = {"lock_manifest_sha256": expected_lock_sha256, "groups_a": ORDER, "groups_b": B["group"], "model_b": nm, "seconds": round(time.time() - t0, 1),
           "arrays_sha256": LK.sha_file(f"{out}/fig8_arrays.npz"), "note": "pixel arrays only; no model trained or scored; part B examples at evenly spaced list positions"}
    json.dump(rec, open(f"{out}/fig8_record.json", "w"), indent=1)
    print(json.dumps(rec, indent=1)); print("done in", round(time.time() - t0, 1), "s")
    return rec
