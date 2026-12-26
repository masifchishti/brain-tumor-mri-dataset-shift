"""One decision per patient: slice probabilities (temperature scaled) are averaged, then the study's
rejection rule and class-conditional split-conformal sets are applied with thresholds fixed on Figshare calibration patients."""
import math
import numpy as np
import torch
import torch.nn.functional as F
from .preprocess import prepare_slice

CLASSES = ["meningioma", "glioma", "pituitary"]
LOG3 = math.log(3)


@torch.no_grad()
def predict_patient(model, slices, thr=None, accept_r="0.8", alpha="0.1", device="cpu"):
    """slices: list of file paths or 2-D arrays that belong to ONE patient (axial T1 contrast-enhanced).
    thr: dict from deployment_thresholds.json (or None: probabilities only).
    Returns a dict with patient probabilities, the uncertainty score U, accept/reject and the conformal set."""
    xs, used = [], []
    for i, s in enumerate(slices):
        x, _ = prepare_slice(s)
        if x is not None:
            xs.append(x)
            used.append(i)
    if not xs:
        raise ValueError("no usable slice (empty or constant image)")
    batch = torch.from_numpy(np.stack(xs)).float().to(device)
    logits = model(batch).double().cpu()
    T = float(thr["T_deploy"]) if thr else 1.0
    p = F.softmax(logits / T, 1).numpy()                       # slice probabilities
    pbar = p.mean(0)                                           # patient probabilities
    h = float((-(p * np.log(np.clip(p, 1e-12, 1))).sum(1)).mean())
    D = float((-(pbar * np.log(np.clip(pbar, 1e-12, 1))).sum() - h) / LOG3)
    w = float(thr["w"]) if thr else 0.0
    U = (1 - w) * (1 - float(pbar.max())) + w * D
    out = {"classes": CLASSES, "slice_probabilities": p, "patient_probabilities": pbar,
           "predicted_class": CLASSES[int(pbar.argmax())], "n_slices_used": len(xs),
           "n_slices_skipped": len(slices) - len(xs), "U": U, "T": T}
    if thr:
        tau = float(thr["accept_tau"][accept_r])
        out["accept_threshold"] = tau
        out["accepted"] = bool(U <= tau)
        cp = thr["conformal_patient"][alpha]
        sset = []
        for c in range(3):
            q = cp[str(c)]["qhat"]
            if q is None or (1 - pbar[c]) <= q:               # no threshold (full set) or score within threshold
                sset.append(CLASSES[c])
        out["conformal_set"] = sset
    return out
